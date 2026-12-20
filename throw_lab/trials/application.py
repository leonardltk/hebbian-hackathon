"""Aiming and ordinary RUA jobs. This module has no simulator or endpoint dependency."""

import math
from dataclasses import dataclass

from hebbian_rua import Job
from hebbian_rua.client.contract.server_api import (
    JobGripper,
    JobJointsGoal,
    JobMove,
    JobStep,
    JobWaypoint,
)

from .jobs import run_checked

# This wrist range describes the local aiming fit. RUA owns motion limits.
HALF_SWING = 0.8
WRIST_MIN, WRIST_MAX = 1.0, 1.6
LOAD_SPEED = 0.2


@dataclass(frozen=True)
class Swing:
    """Positive pan rotates toward -Y. Open the jaw at the middle of the swing."""

    pan: float
    wrist: float
    speed: float = 0.9
    staged: bool = True

    def __post_init__(self):
        if not all(math.isfinite(v) for v in (self.pan,self.wrist,self.speed)) or self.speed<=0:
            raise ValueError("Expected finite joint parameters and a positive speed")

    def joints(self, offset=0.0):
        return [self.pan + offset, 0.25, -0.85, self.wrist, 0.0]

    @property
    def start(self):
        return self.joints(HALF_SWING)

    @property
    def open_angle(self):
        # Complete the release without an unnecessarily long jaw return stroke.
        return 0.36 if self.staged else 1.0

    def move(self):
        return JobMove(
            max_joint_speed=self.speed,
            goal=JobJointsGoal(joints=self.joints(-HALF_SWING)),
            waypoints=[
                JobWaypoint(
                    at=JobJointsGoal(joints=self.joints()),
                    gripper_opening=self.open_angle / 1.5,
                )
            ],
        )

    def job(self, arm):
        return Job(steps=[JobStep(arms={arm: self.move()})])


def polar(point, pivot):
    x, y = point[0] - pivot[0], point[1] - pivot[1]
    return math.hypot(x, y), math.atan2(y, x)


def clip(value, low, high):
    return max(low, min(high, value))


def angular_lead(speed, wrist):
    # Local fit from the nominal MuJoCo sweep. The capsule leaves after the
    # waypoint, then continues tangentially while falling to the rim.
    return 0.01 + 0.25 * speed + 0.10 * (1.48 - wrist)


@dataclass
class Aim:
    """Estimate radial and angular bias from a calibrated rim-plane observation."""

    pivot: tuple[float, float]
    speed: float = 0.9
    radial_bias: float = 0.0
    angular_bias: float = 0.0
    staged: bool = True

    def plan(self, target):
        radius, heading = polar(target, self.pivot)
        if not math.isfinite(radius) or radius < 0.01:
            raise ValueError("Target must be a finite distance from the pan axis")
        # In the swept range, decreasing wrist flex by 0.1 rad adds about 15 mm.
        wrist = clip(
            1.48 + (0.319 + self.radial_bias - radius) / 0.15, WRIST_MIN, WRIST_MAX
        )
        pan = angular_lead(self.speed, wrist) + self.angular_bias - heading
        return Swing(pan, wrist, self.speed, self.staged)

    def observe(self, swing, measured_xy):
        if measured_xy is None:
            return False
        radius, heading = polar(measured_xy, self.pivot)
        nominal = 0.319 + (1.48 - swing.wrist) * 0.15
        angle = math.remainder(
            heading + swing.pan - angular_lead(swing.speed, swing.wrist), 2 * math.pi
        )
        # Reject implausible detections instead of teaching the next throw from them.
        if (
            not math.isfinite(radius)
            or abs(radius - nominal) > 0.08
            or abs(angle) > 0.4
        ):
            return False
        self.radial_bias += 0.4 * clip(
            radius - nominal - self.radial_bias, -0.025, 0.025
        )
        self.angular_bias += 0.4 * clip(angle - self.angular_bias, -0.16, 0.16)
        return True


async def execute_throw(
    client, arm_name, swing, *, load, confirm_grasp, record, event, approach_speed=1.5
):
    """Require an enabled arm and independent grasp confirmation before a swing.

    The caller supplies the loading procedure, grasp check and durable job recorder.
    The application has no power controls and never retries an interrupted job.
    """

    arm = client.arm(arm_name)

    async def run(stage, action):
        return await run_checked(client, arm, stage, action, record, event)

    await run(
        "prepare",
        JobMove(
            goal=JobJointsGoal(joints=swing.start),
            gripper_opening=None if swing.staged else 0.10,
            max_joint_speed=approach_speed,
        ),
    )
    if swing.staged:
        # RUA increases its contact detection dwell at low jaw speeds. A separate
        # job keeps a delayed servo from being mistaken for an obstruction.
        opened = await run(
            "open", JobGripper(gripper_opening=0.10, max_joint_speed=LOAD_SPEED)
        )
        status = opened.phase.completion.gripper
        if not status or status.kind != "reached":
            return False
    await load()
    close = await run(
        "close",
        JobGripper(
            gripper_opening=0.0, max_joint_speed=LOAD_SPEED if swing.staged else 0.6
        ),
    )
    grip = close.phase.completion.gripper
    if not grip or grip.kind != "stopped_short" or not await confirm_grasp():
        return False
    await run("swing", swing.move())
    return True
