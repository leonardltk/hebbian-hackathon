"""The operator-selected upright observation pose for the physical station."""

import math
from dataclasses import dataclass

from hebbian_rua.client.contract.server_api import ArmState

from ..trials.jobs import ready
from .decisions import SimpleDecisions
from .motion import move


@dataclass(frozen=True)
class Upright:
    arm: str
    revision: int
    command_id: str
    sample_ns: str
    joints_rad: tuple[float, ...]
    jaw_normalized: float
    tool_m: tuple[float, ...]
    speed_rad_s: float

    @classmethod
    def load(cls, path, station, rehearsed):
        # Bind the reference to the measured physical start used by the
        # successful empty-arm rehearsal, never to the latest arbitrary pose.
        state = ArmState.model_validate_json(path.read_bytes())
        record = state.last_command
        if (
            not rehearsed
            or not ready(state)
            or state.arm != station.identity.arm
            or state.revision != station.identity.revision
            or not rehearsed.matches(station, state)
            or not state.tool
            or not record
            or record.phase.kind != "finished"
            or record.phase.completion.outcome != "completed"
            or record.command.kind != "move"
            or record.command.pose_limited
            or record.command.path_limited
            or not SimpleDecisions.pose(
                record.command.destination_joints, state.measured_joints
            )
            or not SimpleDecisions.jaw_opened(
                station.rest_opening, state.gripper_opening
            )
        ):
            raise ValueError(
                "The upright reference is not the station's recorded start"
            )
        return cls(
            state.arm,
            state.revision,
            record.command_id,
            str(state.sampled_unix_nano.root),
            tuple(state.measured_joints),
            state.gripper_opening,
            tuple(state.tool.position),
            record.command.joint_speed,
        )

    def action(self):
        return move(self.joints_rad, self.speed_rad_s)

    def matches(self, state):
        # The same physical configuration can be reported with torque on
        # or off. Session, power, command and return checks remain separate.
        return (
            state.arm == self.arm
            and state.revision == self.revision
            and state.sampled_unix_nano is not None
            and state.tool is not None
            and SimpleDecisions.pose(self.joints_rad, state.measured_joints)
            and SimpleDecisions.jaw_opened(self.jaw_normalized, state.gripper_opening)
            and math.dist(self.tool_m, state.tool.position) <= 0.006
        )
