"""In-memory RUA transport. No credential loading or physical device access."""

import asyncio
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS
from uuid import uuid4

from aiohttp import web
from hebbian_rua.client.contract.server_api import Job, JobCompiled, JobRun

from throwing.physics import JOINTS
from throwing.robot import Binding, Desk
from throwing.server import App

ROBOT = "test-robot"
ROLE = "test-controller-role"
ASSET = "test-arm-id"
FINISH = [0.0, -0.38, 0.21, 0.08, -1.5]
LOAD = [0.0, -0.60, 0.40, 0.20, -1.5]


def client_entry(name, when="100"):
    return NS(client=name, connected_unix_nano=when, disconnected_unix_nano=None)


def session_entry(clients):
    return NS(
        id="session",
        robot_id=ROBOT,
        clients=clients,
        phase=NS(state="active"),
        recording="test-recording",
    )


class Rig:
    def __init__(self):
        self.entry = NS(
            name="Test arm",
            role=ROLE,
            id=ASSET,
            feedback_fresh=True,
            feedback_age_ms=20,
            capabilities=NS(
                has_gripper=True, supports_joint_moves=True, joint_names=JOINTS.copy()
            ),
        )
        self.robot = NS(
            id=ROBOT,
            arms=[self.entry],
            readiness="ready",
            reservation="available",
            can_control=True,
        )
        self.q = FINISH.copy()
        self.opening = 0.16
        self.motor = "disabled"
        self.live_session = None
        self.home = None
        self.calls = []
        self.compiled = {}
        self.revision = 1
        self.clock = time.time_ns()
        self.lag_ms = 0
        self.advance = True
        self.interlocks = []
        self.last = None
        self.fault = None
        self.failure = None
        self.admitted = asyncio.Event()
        self.resume = asyncio.Event()

    def desk(self):
        return Desk(Binding(ROBOT, ROLE), self.factory, expected_asset=ASSET)

    async def factory(self, robot):
        assert robot == ROBOT
        return self

    async def close(self):
        self.calls.append("closed")

    async def list_robots(self):
        return [self.robot]

    async def get_session(self):
        return self.live_session

    async def connect_to_robot(self, name, record):
        assert record
        self.calls.append("connect")
        self.live_session = self.live_session or session_entry([])
        self.live_session.clients.append(client_entry(name, "200"))
        if self.failure == "race":
            self.live_session.clients.append(client_entry("Unplanned client", "300"))
        if self.failure == "record":
            self.live_session.recording = None
        return self.live_session

    async def disconnect_from_robot(self):
        self.calls.append("disconnect")
        self.live_session = None

    def arm(self, role):
        assert role == ROLE
        return self

    async def state(self):
        if self.advance:
            self.clock = time.time_ns() - int(self.lag_ms * 1e6)
        return NS(
            arm=ROLE,
            revision=self.revision,
            mode=self.motor,
            controller="ik",
            active_trip=None,
            fault=self.fault,
            recovery_issue=None,
            interlocks=self.interlocks,
            active_command=None,
            last_command=self.last,
            measured_joints=self.q.copy(),
            measured_joint_velocities=[0.0] * 5,
            sampled_unix_nano=NS(root=str(self.clock)),
            gripper_opening=self.opening,
            rest_pose=self.home,
            tool=NS(position=[0.22, 0.0, 0.26]),
        )

    async def enable(self, expected_revision):
        assert expected_revision == self.revision
        self.calls.append("enable")
        self.motor = "holding"
        self.home = self.q.copy()
        return NS(completed=True)

    async def disable(self, expected_revision):
        assert expected_revision == self.revision
        self.calls.append("disable")
        self.q = self.home.copy()
        self.motor = "disabled"
        self.home = None
        return NS(completed=True)

    async def stop(self):
        self.calls.append("stop")
        return NS(completed=True)

    async def compile_job(self, job):
        self.calls.append("compile")
        compilation = str(uuid4())
        # Exercise the SDK JSON path instead of echoing the input object.
        restored = Job.model_validate_json(job.model_dump_json())
        self.compiled[compilation] = restored
        return JobCompiled.model_construct(
            artifact=NS(
                compilation_id=compilation,
                source=restored,
                compiled=NS(arms=[ROLE if self.failure != "arm" else "other-arm"]),
            )
        )

    async def start_compiled_job_execution(
        self, compilation, purpose, expected_revisions, operation_id
    ):
        assert expected_revisions == {ROLE: self.revision}
        assert operation_id.version == 4
        assert purpose.startswith("Throw Again")
        job = self.compiled[compilation]
        self.calls.append("dispatch")
        self.admitted.set()
        run_id = str(uuid4())

        async def cancel():
            self.calls.append("cancel")

        async def wait():
            if self.failure == "timeout":
                raise TimeoutError
            if self.failure == "wait":
                await self.resume.wait()
            steps = []
            for step in job.steps:
                op = step.arms[ROLE]
                cp = []
                gripper = None
                if op.kind == "gripper":
                    self.opening = op.gripper_opening
                    cmd = {
                        "kind": "gripper",
                        "joint_speed": 0.50,
                        "stream_command_id": None,
                        "target_angle_radians": self.opening,
                    }
                    gripper = {
                        "kind": "reached",
                        "measured_angle_radians": self.opening,
                    }
                else:
                    for i, w in enumerate(op.waypoints):
                        if self.failure != "missing":
                            cp.append(
                                {
                                    "label": f"waypoint_{i}",
                                    "measured_joints": w.at.joints,
                                    "destination_position": None,
                                    "destination_quaternion": None,
                                }
                            )
                        if w.gripper_opening is not None and self.failure != "jaw":
                            self.opening = w.gripper_opening
                    self.q = op.goal.joints.copy()
                    cp.append(
                        {
                            "label": f"waypoint_{len(op.waypoints)}",
                            "measured_joints": self.q,
                            "destination_position": None,
                            "destination_quaternion": None,
                        }
                    )
                    cmd = {
                        "kind": "move",
                        "destination_joints": self.q,
                        "destination_position": None,
                        "destination_quaternion": None,
                        "group_id": None,
                        "joint_speed": op.max_joint_speed,
                        "path_limited": None,
                        "pose_limited": None,
                    }
                command_id = str(uuid4())
                self.last = NS(command_id=command_id)
                steps.append(
                    [
                        {
                            "arm": ROLE,
                            "record": {
                                "accepted_unix_nano": "100",
                                "checkpoints": cp,
                                "command": cmd,
                                "command_id": command_id,
                                "label": purpose,
                                "trace_context": None,
                                "phase": {
                                    "kind": "finished",
                                    "achieved": None,
                                    "completion": {
                                        "detail": None,
                                        "finished_unix_nano": "120",
                                        "gripper": gripper,
                                        "outcome": "tripped"
                                        if self.failure == "tripped"
                                        else "completed",
                                    },
                                },
                            },
                        }
                    ]
                )
            return JobRun.model_validate(
                {
                    "arms": [ROLE],
                    "compilation_id": compilation,
                    "continuation": None,
                    "id": run_id,
                    "phase": {"state": "completed"},
                    "requested_steps": job.steps,
                    "steps": steps,
                }
            )

        return NS(id=run_id, cancel=cancel, wait=wait)


if __name__ == "__main__":
    # The browser exercise uses its own loopback port and temporary database.
    # Simulate the operator positioning a torque-off arm before clicking Teach.
    rig = Rig()
    desk = rig.desk()

    class Operator(App):
        async def apply(self, request):
            data = await request.json()
            if data["action"] == "teach" and not desk.enabled:
                rig.q = (LOAD if data["pose"] == "load" else FINISH).copy()
            return await super().apply(request)

    # Only this fixture advertises a scripted coaching response.
    from throwing import coach

    async def scripted_coach(data):
        assert data["source"] == "live" and data["throws"]
        return '{"policy":"gentle","reason":"Exercise a small correction after the measured landing."}'

    coach.responses = scripted_coach
    runtime = Operator(Path(sys.argv[2]) / "mock.sqlite", desk)
    runtime.coaches = ["openai"]
    web.run_app(
        runtime.application(), host="127.0.0.1", port=int(sys.argv[1]), access_log=None
    )
