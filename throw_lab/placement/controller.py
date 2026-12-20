"""A single-command-at-a-time RUA session shared by simulated and physical rigs."""

import asyncio

from hebbian_rua.client.contract.server_api import JobMove

from ..trials.jobs import ready, run_checked
from ..trials.vision import Unobserved
from .decisions import SimpleDecisions
from .journal import Journal
from .motion import Goals, Mount
from .sensors import Rig


class Controller:
    def __init__(self, client, arm_name: str, rig: Rig, mount: Mount, journal: Journal):
        self.client = client
        self.rig = rig
        self.mount = mount
        self.log = journal
        self.arm = client.arm(arm_name, required_cameras=rig.required_cameras)
        self.goals = Goals()
        self.last_stamp = 0
        self.revision = None
        self.last_sample_ns = 0
        self.frame = None
        self.tool = None
        self.feedback = None
        self.bench_feedback = None
        self.stage = "setup"
        self.reconcile = False

    async def state(self):
        if self.bench_feedback:
            s, _ = await self.bench_feedback.read(
                self.stage, after_ns=max(self.last_sample_ns, self.log.hold_ns)
            )
        else:
            s = await self.arm.state()
        return self.remember(s)

    def remember(self, s):
        if not ready(s):
            raise RuntimeError("No measured stationary hold")
        if self.revision is not None and self.revision != s.revision:
            raise RuntimeError("Unexpected change in arm revision")
        if self.log.last_id is not None and (
            not s.last_command or s.last_command.command_id != self.log.last_id
        ):
            raise RuntimeError("Unexpected change in last command")
        self.revision = s.revision
        stamp = int(s.sampled_unix_nano.root)
        if stamp < max(self.last_sample_ns, self.log.hold_ns):
            raise Unobserved("Feedback predates the last measured hold")
        self.last_sample_ns = stamp
        if self.log.last_id is None and s.last_command:
            self.log.last_id = s.last_command.command_id
        self.tool = self.goals.position(s.measured_joints)
        self.feedback = s
        return s

    async def observe(self, stage, *, span_ns=0):
        self.stage = stage
        with self.log.timed(stage, "capture"):
            s = await self.state()
            after = max(
                self.last_stamp + span_ns,
                self.rig.barrier(int(s.sampled_unix_nano.root)),
            )
            if self.bench_feedback:
                paired, frame = await self.bench_feedback.read(
                    stage,
                    after_ns=int(s.sampled_unix_nano.root)
                    if getattr(self.rig, "local_camera", None)
                    else after,
                    camera=True,
                    point="wrist",
                )
                measured = self.remember(paired)
            else:
                frame = await self.rig.capture(after)
                measured = await self.state()
            frame.check(self.rig.calibration, after)
            self.last_stamp = frame.stamp_ns
            self.frame = frame
        self.log.image(stage, frame)
        self.log.event(
            stage,
            "state",
            revision=measured.revision,
            feedback_ns=self.last_sample_ns,
            joints_rad=measured.measured_joints,
            tool_m=self.tool,
            jaw_normalized=measured.gripper_opening,
            command_id=measured.last_command.command_id
            if measured.last_command
            else None,
        )
        return frame

    async def act(self, stage, action):
        self.stage = stage
        if self.revision is None or self.reconcile:
            raise RuntimeError("Need a verified observation before the next job")
        if isinstance(action, JobMove) and (
            action.waypoints or action.gripper_opening is not None
        ):
            raise ValueError(
                "Stationary placement requires separate, settled arm and jaw jobs"
            )
        self.log.event(
            stage,
            "request",
            action=action.model_dump(mode="json"),
            planned_tool_m=self.goals.position(action.goal.joints)
            if isinstance(action, JobMove)
            else None,
        )
        command = await run_checked(
            self.client,
            self.arm,
            stage,
            action,
            self.log.record,
            self.log.event,
            expected_revision=self.revision,
            expected_command_id=self.log.last_id,
            min_sample_ns=self.last_sample_ns,
            required_cameras=self.rig.required_cameras,
            jaw_endpoints=self.mount.endpoints,
            purpose="Stationary placement",
            reconcile_wait=True,
            feedback=self.bench_feedback,
        )
        self.reconcile = self.log.interrupted
        self.log.interrupted = False
        # An accepted job can advance the revision. Only its matching hold is valid.
        self.revision = None
        with self.log.timed(stage, "settling"):
            await asyncio.sleep(0.08)
            if self.bench_feedback:
                held = await self.state()
            else:
                async with asyncio.timeout(2):
                    while True:
                        held = await self.state()
                        if int(held.sampled_unix_nano.root) > self.log.hold_ns:
                            break
                        await asyncio.sleep(0.02)
        achieved = tuple(held.measured_joints)
        self.log.event(
            stage,
            "settled",
            job_completion_ns=int(command.phase.completion.finished_unix_nano),
            settled_ns=held.sampled_unix_nano.root,
            joints_rad=achieved,
            tool_m=self.tool,
            jaw_normalized=held.gripper_opening,
            gripper_outcome=getattr(command.phase.completion.gripper, "kind", None),
        )
        if isinstance(action, JobMove) and not SimpleDecisions.pose(
            action.goal.joints, achieved
        ):
            raise Unobserved(
                f"Joint error after {stage} exceeds the placement tolerance"
            )
        if stage in ("open", "release") and not SimpleDecisions.jaw_opened(
            action.gripper_opening, held.gripper_opening
        ):
            raise Unobserved(f"Jaw opening did not reach the {stage} setpoint")
        return await self.observe(stage)
