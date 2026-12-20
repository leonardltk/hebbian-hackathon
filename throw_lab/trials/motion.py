"""One moving jaw waypoint, expressed as a RUA job and a local motion estimate.

RUA uses Ruckig and a feedback-dependent clock. This offline approximation uses
the SO-101 continuous-path limits and symmetric, constant-jerk ramps. The sampled
reference is for MuJoCo only. The server must plan from its own measured state.
"""

import math
import tomllib
from dataclasses import dataclass

from hebbian_rua.simulator import SimStep

from ..physics import CONTROL, ROBOT
from .application import HALF_SWING, Swing

PROFILE = tomllib.loads((ROBOT / "profiles/so101-common.toml").read_text())
ACCEL = PROFILE["trajectory"]["acceleration_limit"]
JERK = PROFILE["trajectory"]["jerk_limit"]
JAW = PROFILE["gripper"]
# See controller/src/corner_path/continuous.rs, waypoint_velocity_limits.
ESTIMATE_SPEED_CAP = min(
    PROFILE["motion"]["max_joint_speed"],
    0.5 * math.sqrt(ACCEL * HALF_SWING),
    0.5 * math.cbrt(JERK * HALF_SWING**2),
)


@dataclass(frozen=True)
class Ramp:
    """Symmetric rest-to-rest S-curve with a constant-speed middle section."""

    distance: float
    speed: float
    acceleration: float
    jerk: float

    def __post_init__(self):
        if self.distance < self.speed * self.rise:
            raise ValueError("Move is too short for the requested cruise speed")

    @property
    def ramp(self):
        return min(self.acceleration / self.jerk, math.sqrt(self.speed / self.jerk))

    @property
    def rise(self):
        return self.ramp + self.speed / (self.jerk * self.ramp)

    @property
    def duration(self):
        return self.distance / self.speed + self.rise

    def position(self, t):
        if t <= 0:
            return 0.0
        if t >= self.duration:
            return self.distance
        # Integrate the three jerk phases and mirror them for braking.
        u = min(t, self.duration - t)
        if u >= self.rise:
            x = self.speed * (u - self.rise / 2)
        else:
            x = (
                self.jerk
                / 6
                * (
                    u**3
                    - max(0, u - self.ramp) ** 3
                    - max(0, u - (self.rise - self.ramp)) ** 3
                )
            )
        return x if t <= self.duration / 2 else self.distance - x


def reference(swing: Swing, grip):
    # RUA reserves half of each arm limit for changing the path clock.
    pan = Ramp(2 * HALF_SWING, swing.speed, ACCEL / 2, JERK / 2)
    # The gripper controller scales acceleration and jerk by three.
    jaw = Ramp(swing.open_angle - grip, swing.speed, ACCEL * 3, JERK * 3)
    crossing = math.ceil(pan.duration / (2 * CONTROL) - 1e-9) * CONTROL
    end = max(pan.duration, crossing + jaw.duration)
    steps = [
        SimStep(
            powered=True,
            seconds=CONTROL,
            positions=swing.joints(HALF_SWING - pan.position(i * CONTROL)),
            gripper_angle=grip + jaw.position(i * CONTROL - crossing),
        )
        for i in range(math.ceil(end / CONTROL) + 1)
    ]
    return crossing, steps
