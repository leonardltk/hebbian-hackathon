"""One explicitly selected SO-101, through an authenticated Hebbian Cloud API.

No serial device, Pi shell, local API fallback, live webcam stream or LLM here.
The only release clock on a swing is the controller's waypoint crossing.
"""

import asyncio
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from hebbian_rua import RuaClient
from hebbian_rua.client.contract.server_api import (
    Job,
    JobCompiled,
    JobGripper,
    JobJointsGoal,
    JobMove,
    JobRunCompleted,
    JobStep,
    JobWaypoint,
)

from .lane import Problem, check
from .learning import THROW_LIMITS
from .physics import JOINTS, LIMITS, mix

CLI = Path(__file__).resolve().parents[1] / ".venv/bin/hebbian-rua"
MOVE_SLOW = 0.30
POSE_TOL = 0.055
MAX_SAMPLE_MS = 500


class RobotOffline(Problem):
    """The cloud answered, but the assigned controller is offline."""


def arrival_ms(sample):
    if not sample.sampled_unix_nano:
        return None
    return round((time.time_ns() - int(sample.sampled_unix_nano.root)) / 1e6, 1)


def timely(age):
    return age is not None and -70 <= age < MAX_SAMPLE_MS


@dataclass(frozen=True)
class Binding:
    robot: str
    arm: str
    cap: float = 1.0
    grip: float = 0.15
    opening: float = 0.75
    pan: float = 6.0

    def __post_init__(self):
        check(
            bool(self.robot.strip() and self.arm.strip()),
            "Choose a robot ID and arm name.",
        )
        check(
            0.35 <= self.cap <= 1.8 and 0 <= self.pan <= 12,
            "Use a speed cap of 0.35–1.8 rad/s and pan of 0–12°.",
        )
        check(
            0 <= self.grip <= 0.60 and self.grip + 0.12 <= self.opening <= 1,
            "Grip must be 0–0.6. Open by at least 0.12 more, up to 1.",
        )


def cloud_origin(api):
    # This application is for the organiser's hosted route only.
    expected = "https://api.hebbianrobotics.com"
    check(
        api.rstrip("/") == expected,
        "Sign in to the hosted Hebbian Cloud API. This app cannot use a local control server.",
    )
    return expected


async def auth(*args):
    env = {
        k: v for k, v in os.environ.items() if k not in ("RUA_ROBOT", "OPENAI_API_KEY")
    }
    env["HEBBIAN_NO_UPDATE_CHECK"] = "1"
    proc = await asyncio.create_subprocess_exec(
        str(CLI),
        "auth",
        *args,
        "--raw",
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        env=env,
    )
    try:
        data, _ = await asyncio.wait_for(proc.communicate(), 12)
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
    check(
        proc.returncode == 0,
        "RUA login unavailable. Run .venv/bin/rua auth login and check the workspace invite.",
    )
    return json.loads(data)


async def cloud_client(robot=None):
    status = await auth("status")
    api = cloud_origin(status["api_url"])
    token = (
        os.environ.get("RUA_API_TOKEN")
        or (await auth("token", "--api-url", api))["access_token"]
    )
    check(token, "Sign in to Hebbian Cloud first.")
    return RuaClient(server=api, robot=robot, bearer_token=token)


def silver_lane_desk(**options):
    """Pin the project credential to its cloud and verify both role and asset ID."""
    try:
        import silver_lane
    except ImportError as exc:
        raise Problem(
            "Expected the desk helper silver_lane.py. Use --robot and --arm for another assignment."
        ) from exc
    api = "https://api.hebbianrobotics.com"
    check(silver_lane.API == api, "Desk helper has an unexpected cloud origin.")

    async def assigned_client(robot=None):
        try:
            token = silver_lane.read_token()
        except SystemExit as exc:
            raise Problem(
                "The private Silver Lane token is missing or invalid. Check the project .env and its permissions."
            ) from exc
        return RuaClient(server=api, robot=robot, bearer_token=token)

    return Desk(
        Binding(silver_lane.ROBOT, silver_lane.ROLE, **options),
        assigned_client,
        expected_asset=silver_lane.ARM_ID,
        expected_workspace=silver_lane.WORKSPACE,
        expected_label=silver_lane.INVENTORY,
        expected_profile=silver_lane.SERIAL,
    )


async def inventory(factory=cloud_client):
    async with await factory() as client:
        return [
            {
                "id": r.id,
                "location": r.location_name,
                "readiness": r.readiness,
                "control": r.can_control,
                "arms": [
                    {
                        "name": a.name,
                        "role": a.role,
                        "id": a.id,
                        "mode": a.mode,
                        "fresh": a.feedback_fresh,
                    }
                    for a in r.arms
                ],
            }
            for r in await client.list_robots()
        ]


def near(q, target, tolerance=POSE_TOL):
    return (
        q is not None
        and target is not None
        and len(q) == len(target) == 5
        and all(abs(a - b) <= tolerance for a, b in zip(q, target))
    )


def checked_pose(q):
    check(
        len(q) == 5
        and all(math.isfinite(v) and lo <= v <= hi for v, (lo, hi) in zip(q, LIMITS)),
        "Pose outside the stock SO-101 joint range. Recheck calibration.",
    )
    return list(q)


def verify_pair(load, finish):
    checked_pose(load)
    checked_pose(finish)
    check(
        abs(load[0] - finish[0]) <= 0.10,
        "Teach a straight swing with the same base heading.",
    )
    check(
        0.12 <= max(abs(a - b) for a, b in zip(load[1:4], finish[1:4])) <= 1.3
        and abs(load[4] - finish[4]) < 0.35,
        "Teach a single smooth swing, 0.12–1.3 rad of travel and little wrist roll.",
    )


def offset(q, aim):
    return checked_pose([q[0] + math.radians(aim), *q[1:]])


def make_job(binding, poses, action, plan):
    """Compile only named operations from measured poses and a bounded plan."""
    actions = []

    def move(destination, speed=MOVE_SLOW, waypoints=None):
        return JobMove(
            goal=JobJointsGoal(joints=checked_pose(destination)),
            max_joint_speed=speed,
            waypoints=waypoints or [],
        )

    load, finish = poses["load"], poses["finish"]
    verify_pair(load, finish)
    if action in ("open", "grip", "drop"):
        actions.append(
            JobGripper(
                gripper_opening=binding.grip if action == "grip" else binding.opening
            )
        )
    elif action == "return":
        actions.append(move(load))
    else:
        check(action in ("dry", "throw"), "Unknown operation.")
        dry = action == "dry"
        aim, speed, release = (
            (0.0, MOVE_SLOW, 0.50)
            if dry
            else (plan["aim"], plan["speed"], plan["release"] / 100)
        )
        if not dry:
            check(
                plan["kind"] == "throw"
                and all(lo <= plan[k] <= hi for k, (lo, hi) in THROW_LIMITS.items())
                and abs(aim) <= binding.pan
                and speed <= binding.cap,
                "Plan exceeds this desk’s envelope.",
            )
        start, end = offset(load, aim), offset(finish, aim)
        if abs(aim) > 0.1:
            actions.append(move(start))
        # A separate open request over Wi-Fi would make release timing nondeterministic.
        crossing = JobWaypoint(
            at=JobJointsGoal(joints=checked_pose(mix(start, end, release))),
            gripper_opening=None if dry else binding.opening,
        )
        actions.append(move(end, speed, [crossing]))
    return Job(steps=[JobStep(arms={binding.arm: op}) for op in actions])


def check_result(result, arm, action, job, compilation):
    check(
        isinstance(result.phase, JobRunCompleted),
        f"RUA run {result.id} ended {result.phase.state}. Inspect the run and hardware before retrying.",
    )
    check(
        result.arms == [arm]
        and result.compilation_id == compilation
        and len(result.steps) == len(job.steps)
        and all(result.steps),
        "RUA did not confirm the compiled arm and all command records.",
    )
    release_checked = False
    for step, intended in zip(result.steps, job.steps):
        op = intended.arms[arm]
        matched = False
        for entry in step:
            record = entry.record
            check(
                entry.arm == arm
                and record.phase.kind == "finished"
                and record.phase.completion.outcome == "completed",
                "Unconfirmed arm or gripper outcome. Inspect before continuing.",
            )
            cmd = record.command
            check(
                not getattr(cmd, "path_limited", None)
                and not getattr(cmd, "pose_limited", None),
                "The controller limited this motion. Inspect the path.",
            )
            if cmd.kind == op.kind:
                matched = True
            if cmd.kind == "move" and op.kind == "move":
                check(
                    near(cmd.destination_joints, op.goal.joints),
                    "The recorded destination differed from the reviewed pose.",
                )
                if any(w.gripper_opening is not None for w in op.waypoints):
                    # RUA records a checkpoint even for the end of a plain move.
                    # Require both the actual crossing and the final checkpoint.
                    release_checked = len(record.checkpoints) == len(
                        op.waypoints
                    ) + 1 and all(
                        record.checkpoints[i].label == f"waypoint_{i}"
                        and near(record.checkpoints[i].measured_joints, w.at.joints)
                        for i, w in enumerate(op.waypoints)
                    )
            if cmd.kind == "gripper":
                gripper = record.phase.completion.gripper
                check(
                    action == "grip" or not gripper or gripper.kind == "reached",
                    "Gripper stopped short during release.",
                )
        check(matched, "The recorded step did not match the reviewed operation.")
    if action == "throw":
        check(
            release_checked,
            "No confirmed release checkpoint. Do not score this attempt.",
        )


class Desk:
    def __init__(
        self,
        binding,
        factory=cloud_client,
        expected_asset=None,
        expected_workspace=None,
        expected_label=None,
        expected_profile=None,
    ):
        self.expected_asset = expected_asset
        self.expected_workspace = expected_workspace
        self.expected_label = expected_label
        self.expected_profile = expected_profile
        self.label = None
        self.binding = binding
        self.factory = factory
        self.client = None
        self.asset = None
        self.poses = {}
        self.last = None
        self.enabled = False
        self.connected = False
        self.dry = False
        self.gripped = False
        self.ended = None
        self.halted = False
        self.epoch = 0
        self.busy = None
        self.ticket = None
        self.run_id = None
        self.last_run = None
        self.last_accepted = None
        self.enable_pose = None
        self.session = None
        self.client_name = f"Throw Again {uuid4().hex[:8]}"
        self.session_state = None
        self.observation = None
        self.watch_lock = asyncio.Lock()
        self.api_lock = asyncio.Lock()
        self.roster = ()
        self.roster_token = None
        self.agreed = None

    def status(self):
        b = self.binding
        return {
            "robot": b.robot,
            "arm": b.arm,
            "asset": self.asset,
            "label": self.label,
            "sample": self.last,
            "observation": self.observation,
            "sessionState": self.session_state,
            "others": [name for _, name, _ in self.roster],
            "roster": self.roster_token,
            "agreed": bool(self.agreed and self.roster == self.agreed),
            "poses": self.poses,
            "enabled": self.enabled,
            "connected": self.connected,
            "dry": self.dry,
            "gripped": self.gripped,
            "halted": self.halted,
            "atFinish": bool(self.ended),
            "busy": self.busy,
            "run": self.run_id,
            "lastRun": self.last_run,
            "lastAccepted": self.last_accepted,
            "cap": b.cap,
            "pan": b.pan,
            "grip": b.grip,
            "opening": b.opening,
        }

    async def api(self):
        async with self.api_lock:
            if self.client is None:
                self.client = await self.factory(self.binding.robot)
            return self.client

    async def assignment(self):
        client = await self.api()
        b = self.binding
        robots = [r for r in await client.list_robots() if r.id == b.robot]
        check(len(robots) == 1, "Robot ID not assigned. Check the Hebbian workspace.")
        r = robots[0]
        arms = [a for a in r.arms if a.role == b.arm]
        check(
            len(arms) == 1,
            "Select the controller role from discovery, which may differ from the asset name.",
        )
        a = arms[0]
        check(
            (not self.expected_workspace or r.workspace_id == self.expected_workspace)
            and (not self.expected_label or a.name == self.expected_label),
            "The workspace or inventory label changed. Recheck the desk assignment.",
        )
        check(
            self.asset in (None, a.id) and self.expected_asset in (None, a.id),
            "The arm assignment changed. Restart and teach again.",
        )
        self.asset = a.id
        self.label = a.name
        # While disconnected, RUA can still list mode=disabled, even just
        # after a powered hold. It cannot confirm torque until data resumes.
        if r.readiness == "offline":
            self.observation = self.ticket = self.agreed = None
            raise RobotOffline(
                "Hebbian Cloud reports the robot offline. Motor power is unknown. "
                "Keep the arm supervised and check the Pi’s Wi-Fi and RUA controller."
            )
        cap = a.capabilities
        check(
            cap
            and cap.has_gripper
            and cap.supports_joint_moves
            and cap.joint_names == JOINTS,
            "Expected a planned five-joint SO-101 with gripper. Check the assigned profile.",
        )
        if not a.feedback_fresh or not timely(a.feedback_age_ms):
            self.observation = self.ticket = None
            raise Problem(
                "Hebbian Cloud responded but joint feedback is stale. "
                "Motor power is unknown. Check the Pi and controller."
            )
        return r, a

    async def next_sample(self):
        if not self.expected_profile:
            return await self.client.arm(self.binding.arm).state()
        state = await self.client.state()
        check(
            state.robot == self.expected_profile
            and state.joint_names == JOINTS
            and len(state.arms) == 1
            and state.arms[0].arm == self.binding.arm
            and state.surface_guard is not None,
            "Silver Lane profile, joint layout or table guard changed. Check with the desk.",
        )
        return state.arms[0]

    def classify_session(self, session):
        # An available job reservation says nothing about other control clients.
        # RUA shares one recording and the actuators across connected clients.
        clients = (
            [c for c in session.clients if c.disconnected_unix_nano is None]
            if session and session.phase.state != "ended"
            else []
        )
        ours = [c for c in clients if self.connected and c.client == self.client_name]
        roster = tuple(
            (session.id, c.client, c.connected_unix_nano)
            for c in clients
            if c not in ours
        )
        if self.roster != roster:
            self.roster = roster
            self.roster_token = uuid4().hex if roster else None
            self.agreed = None
            self.ticket = None
        if not session or session.phase.state == "ended":
            return "lost" if self.connected else "free"
        valid = (
            session.phase.state == "active"
            and session.robot_id == self.binding.robot
            and (
                not self.expected_workspace
                or session.workspace_id == self.expected_workspace
            )
            and session.recording
        )
        if valid and (not roster or roster == self.agreed):
            if self.connected and session.id == self.session and len(ours) == 1:
                return "ours"
            if not self.connected and roster:
                return "observers"
        return "shared" if self.connected else "other"

    async def check_session(self, require_free=False):
        self.session_state = self.classify_session(await self.client.get_session())
        if require_free:
            check(
                self.session_state
                in (("ours",) if self.connected else ("free", "observers")),
                "Another RUA client is connected or the recording session changed. Coordinate with the desk first.",
            )

    async def observers(self, roster_token):
        """Record a human handover for these specific live client connections."""
        check(
            roster_token and self.roster_token == roster_token,
            "Review the current client list.",
        )
        epoch = self.epoch
        s = await self.read()
        check(
            epoch == self.epoch
            and self.roster_token == roster_token
            and self.session_state in ("other", "shared")
            and (
                (not self.connected and s.mode == "disabled")
                or (self.connected and near(s.rest_pose, self.enable_pose))
            ),
            "Client list changed or motors are already on. Arrange a handover at supported rest.",
        )
        self.agreed = self.roster
        self.ticket = None
        await self.check_session(require_free=True)

    @staticmethod
    def sample(s, a):
        age = arrival_ms(s)
        return {
            "mode": s.mode,
            "joints": s.measured_joints,
            "opening": s.gripper_opening,
            "revision": s.revision,
            "at": time.time(),
            "age": age,
            "serverAge": a.feedback_age_ms,
            "stale": not timely(age),
            "tip": [round(v * 1000, 1) for v in s.tool.position] if s.tool else None,
            "blocked": bool(
                s.active_trip
                or s.fault
                or s.recovery_issue
                or s.interlocks
                or s.active_command
            ),
        }

    async def watch(self):
        """Informational only. A snapshot is never reused for admission."""
        async with self.watch_lock:
            if self.busy or (
                self.observation and time.time() - self.observation["at"] < 1.0
            ):
                return
            r, a = await self.assignment()
            await self.check_session()
            s = await self.next_sample()
            self.observation = self.sample(s, a)
            self.observation["blocked"] |= (
                not r.can_control
                or r.reservation != "available"
                or r.readiness not in ("ready", "disabled")
            )

    async def read(self, required=None):
        r, a = await self.assignment()
        check(
            r.readiness in ("ready", "disabled") and r.reservation == "available",
            f"Robot is {r.readiness}, reservation {r.reservation}. Coordinate with the desk.",
        )
        if required:
            check(r.can_control, "RUA credentials do not allow control.")
        await self.check_session(require_free=bool(required))
        # SDK state() can return the same cached reading instantly, even when
        # upstream inventory is fresh. Check the server timestamps on arrival.
        first = None
        for i in range(16):
            if i:
                await asyncio.sleep(0.10)
            sample = await self.next_sample()
            if not timely(arrival_ms(sample)):
                first = None
                continue
            if first is not None:
                gap = int(sample.sampled_unix_nano.root) - int(
                    first.sampled_unix_nano.root
                )
                if 0 < gap <= MAX_SAMPLE_MS * 1e6:
                    break
            first = sample
        else:
            raise Problem(
                "Joint readings are delayed or not advancing. Check Wi-Fi and the laptop clock."
            )
        for s in (first, sample):
            check(
                s.controller == "ik"
                and not any(
                    (
                        s.active_trip,
                        s.fault,
                        s.recovery_issue,
                        s.interlocks,
                        s.active_command,
                    )
                ),
                "The arm is busy or has a fault or interlock. Inspect it in RUA.",
            )
            check(
                s.mode in ("disabled", "holding")
                and (not required or s.mode == required),
                f"Arm is {s.mode}. Expected {required or 'disabled or holding'}.",
            )
            # A supported, torque-off rest can lie beyond nominal URDF endpoints.
            # Show it to the operator. Never accept it as a taught target.
            check(
                len(s.measured_joints) == 5
                and all(math.isfinite(x) for x in s.measured_joints),
                "Incomplete measured joints.",
            )
            check(
                s.gripper_opening is not None and math.isfinite(s.gripper_opening),
                "Gripper reading unavailable.",
            )
        check(
            first.revision == sample.revision
            and first.mode == sample.mode
            and near(first.measured_joints, sample.measured_joints, 0.02)
            and abs(first.gripper_opening - sample.gripper_opening) < 0.04,
            "Wait for a stable pose and check again.",
        )
        if self.enabled and required == "holding":
            check(
                s.rest_pose and near(s.rest_pose, self.enable_pose),
                "The saved home pose changed. Inspect the control session in RUA.",
            )
        self.last = self.observation = self.sample(sample, a)
        return sample

    def fence(self, epoch):
        check(
            epoch == self.epoch and not self.halted,
            "Stop is latched. Inspect the arm before continuing.",
        )

    async def teach(self, label):
        epoch = self.epoch
        self.fence(epoch)
        check(
            not self.enabled and label in ("load", "finish"),
            "Teach only with torque off.",
        )
        s = await self.read("disabled")
        self.fence(epoch)
        poses = {**self.poses, label: checked_pose(s.measured_joints)}
        if len(poses) == 2:
            verify_pair(poses["load"], poses["finish"])
            for q in poses.values():
                for pan in (-self.binding.pan, self.binding.pan):
                    offset(q, pan)
        self.poses = poses
        self.ticket = None
        self.dry = False

    def guard(self, action, s):
        checked_pose(s.measured_joints)
        check(
            self.enabled and self.connected and s.mode == "holding",
            "Enable the taught arm first.",
        )
        check(
            self.poses.get("load") and self.poses.get("finish"),
            "Teach both positions first.",
        )
        if action == "return":
            check(
                self.ended and near(s.measured_joints, self.ended),
                "Return is only available at a confirmed finish.",
            )
            check(
                s.gripper_opening >= self.binding.opening - 0.09,
                "Confirm an empty, open gripper before returning.",
            )
        else:
            check(
                near(s.measured_joints, self.poses["load"]),
                "Start at the taught load pose. Check the arm.",
            )
        if action in ("throw", "drop"):
            check(
                self.gripped and s.gripper_opening < self.binding.opening - 0.08,
                "Grip and visually verify the prop first.",
            )
        if action == "dry":
            check(
                not self.gripped and s.gripper_opening >= self.binding.opening - 0.09,
                "Open the empty gripper first.",
            )
        if action == "throw":
            check(self.dry, "Complete an empty slow swing and return first.")
        if action == "grip":
            check(
                not self.gripped and s.gripper_opening >= self.binding.opening - 0.09,
                "Open the gripper at load first.",
            )

    async def preview(self, action, plan, version):
        epoch = self.epoch
        self.ticket = None
        s = await self.read("holding")
        self.guard(action, s)
        job = make_job(self.binding, self.poses, action, plan)
        self.fence(epoch)
        outcome = await self.client.compile_job(job)
        if not isinstance(outcome, JobCompiled):
            raise Problem(
                "RUA refused the plan. "
                + " ".join(d.detail for d in outcome.diagnostics)[:300]
            )
        check(
            outcome.artifact.compiled.arms == [self.binding.arm]
            and outcome.artifact.source == job,
            "Compiled job does not match the selected arm and reviewed plan.",
        )
        self.fence(epoch)
        identity = uuid4().hex
        self.ticket = (
            identity,
            version,
            time.monotonic() + 30,
            epoch,
            s.revision,
            action,
            outcome.artifact.compilation_id,
            plan,
            job,
            s.last_command.command_id if s.last_command else None,
        )
        return {
            "ticket": identity,
            "action": action,
            "job": job.model_dump(mode="json", exclude_none=True),
            "compilation": outcome.artifact.compilation_id,
            "revision": s.revision,
        }

    async def observe_run(self, run, revision, epoch, job, start):
        """Supervise an accepted job via the SDK stream, never time a release here."""
        reviewed = [start]
        for step in job.steps:
            op = step.arms[self.binding.arm]
            if op.kind == "move":
                reviewed.extend(w.at.joints for w in op.waypoints)
                reviewed.append(op.goal.joints)
        limits = [
            (min(values) - POSE_TOL, max(values) + POSE_TOL)
            for values in zip(*reviewed)
        ]
        waiter = asyncio.create_task(run.wait())
        try:
            while True:
                done, _ = await asyncio.wait([waiter], timeout=0.1)
                if done:
                    return waiter.result()
                self.fence(epoch)
                try:
                    s = await asyncio.wait_for(self.next_sample(), 0.5)
                except TimeoutError as exc:
                    raise Problem(
                        "No live feedback during the job. Inspect the arm and RUA."
                    ) from exc
                # A valid job normally reports an active command and "moving".
                # Interlock revisions can advance even if a trip already cleared.
                check(
                    s.revision == revision
                    and s.mode in ("moving", "holding")
                    and not (
                        s.interlocks or s.active_trip or s.fault or s.recovery_issue
                    )
                    and timely(arrival_ms(s))
                    and s.arm == self.binding.arm
                    and s.controller == "ik"
                    and near(s.rest_pose, self.enable_pose)
                    and len(s.measured_joints) == 5
                    and all(
                        lo <= x <= hi for x, (lo, hi) in zip(s.measured_joints, limits)
                    )
                    and all(math.isfinite(v) for v in s.measured_joint_velocities),
                    "Feedback was delayed or a safety condition changed during the job. Inspect RUA and the arm.",
                )
        finally:
            if not waiter.done():
                waiter.cancel()
            await asyncio.gather(waiter, return_exceptions=True)

    async def execute(self, identity, version, on_accept, before_send):
        saved, self.ticket = self.ticket, None
        check(
            saved and identity == saved[0] and version == saved[1],
            "Review the current plan before running.",
        )
        (
            _,
            _,
            expires,
            epoch,
            revision,
            action,
            compilation,
            plan,
            job,
            prior_command,
        ) = saved
        s = await self.read("holding")
        self.guard(action, s)
        check(
            s.revision == revision
            and time.monotonic() < expires
            and (s.last_command.command_id if s.last_command else None)
            == prior_command,
            "Preview expired or state changed. Review again.",
        )
        self.fence(epoch)
        operation_id = uuid4()
        before_send(str(operation_id), compilation)
        check(
            timely(arrival_ms(s)),
            "Job preparation took too long. Check feedback and review again.",
        )
        run = None
        finished = False
        self.last_accepted = None
        try:
            run = await self.client.start_compiled_job_execution(
                compilation,
                purpose=f"Throw Again · {action}",
                expected_revisions={self.binding.arm: revision},
                operation_id=operation_id,
            )
            self.run_id = self.last_accepted = run.id
            on_accept(run.id)
            if self.halted or self.epoch != epoch:
                self.fence(epoch)
            result = await self.observe_run(
                run, revision, epoch, job, s.measured_joints
            )
            finished = True
            self.last_run = run.id
            self.fence(epoch)
            check_result(result, self.binding.arm, action, job, compilation)
            s = await self.read("holding")
            check(
                s.revision == revision,
                "Safety state changed during the job. Inspect RUA.",
            )
            self.fence(epoch)
            if action in ("dry", "throw"):
                end = offset(
                    self.poses["finish"], 0 if action == "dry" else plan["aim"]
                )
                check(
                    near(s.measured_joints, end),
                    "Arm did not reach the expected finish.",
                )
                self.ended = end
                if action == "dry":
                    self.dry = True
            elif action == "return":
                check(
                    near(s.measured_joints, self.poses["load"]),
                    "Return did not reach load.",
                )
                self.ended = None
            if action in ("throw", "drop", "open"):
                check(
                    s.gripper_opening >= self.binding.opening - 0.09,
                    "Gripper release unconfirmed.",
                )
            self.gripped = action == "grip"
            return result.model_dump(mode="json")
        except BaseException:
            # Accepted jobs can survive disconnects. Never retry an uncertain operation.
            self.halted = True
            self.gripped = False
            if run is not None and not finished:
                try:
                    await asyncio.wait_for(run.cancel(), 3)
                except Exception:  # noqa: BLE001 -- preserve original failure, keep the latch closed
                    print(
                        "RUA cancellation unconfirmed. Inspect run", run.id, flush=True
                    )
            raise
        finally:
            self.run_id = None

    async def enable(self):
        check(
            len(self.poses) == 2 and not self.enabled,
            "Teach two poses before enabling.",
        )
        epoch = self.epoch
        s = await self.read("disabled")
        check(
            near(s.measured_joints, self.poses["load"]),
            "Place the supported arm at load before enabling.",
        )
        checked_pose(s.measured_joints)
        self.fence(epoch)
        if not self.connected:
            session = await self.client.connect_to_robot(self.client_name, record=True)
            self.session = session.id
            self.connected = True
            self.session_state = self.classify_session(session)
            if self.session_state != "ours":
                await self.client.disconnect_from_robot()
                self.connected = False
                self.session = None
                raise Problem(
                    "A different client is connected or recording is unavailable. No enable was sent."
                )
        s = await self.read("disabled")
        check(
            near(s.measured_joints, self.poses["load"]),
            "Load pose changed before enable.",
        )
        checked_pose(s.measured_joints)
        self.fence(epoch)
        self.enable_pose = list(s.measured_joints)
        res = await self.client.arm(self.binding.arm).enable(
            expected_revision=s.revision
        )
        check(res.completed, "RUA did not confirm enable. Inspect state.")
        self.enabled = True
        self.fence(epoch)
        await self.read("holding")

    async def disable(self):
        check(self.connected, "This app has no active control session.")
        self.ticket = None
        epoch = self.epoch
        s = await self.read()
        if s.mode != "disabled":
            check(
                self.session_state == "ours",
                "Session changed. Coordinate shutdown at the desk through RUA.",
            )
            check(
                self.enable_pose and near(s.rest_pose, self.enable_pose),
                "Cannot verify the saved home pose. Inspect the arm directly in RUA.",
            )
            check(epoch == self.epoch, "Stop requested. Home canceled.")
            res = await self.client.arm(self.binding.arm).disable(
                expected_revision=s.revision
            )
            check(
                res.completed, "Disable unconfirmed. The arm may be holding. Check RUA."
            )
        await self.read("disabled")
        self.enabled = self.dry = self.gripped = False
        self.ended = None
        await self.client.disconnect_from_robot()
        self.connected = False
        self.enable_pose = None
        self.session = None
        self.session_state = None
        self.agreed = None

    async def stop(self):
        check(
            self.connected or self.busy == "enable",
            "This app has no active control session. Use the supervising RUA controls.",
        )
        self.epoch += 1
        self.halted = True
        self.ticket = None
        self.gripped = False
        if not self.connected:
            # Activation has not acquired a client yet. Fence it before enable,
            # without issuing a stop against another operator's session.
            return False
        check(self.client and self.asset, "Check the arm and the physical cutoff.")
        result = await self.client.arm(self.binding.arm).stop()
        check(
            result.completed,
            "Stop unconfirmed. Use the physical cutoff and inspect RUA.",
        )
        return True

    async def unlock(self):
        epoch = self.epoch
        await self.read()
        check(epoch == self.epoch, "Stop requested again.")
        self.halted = False
        self.dry = False
        self.ticket = None

    async def close(self):
        if self.client:
            # Disabling can move the arm. Never issue a blind home on process exit.
            if self.connected:
                print(
                    "Check RUA before leaving. Disconnect does not disable torque.",
                    flush=True,
                )
            await self.client.close()
