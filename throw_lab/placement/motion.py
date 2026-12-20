"""Generate stationary SO-101 goals. Only RUA plans and executes trajectories."""

from dataclasses import dataclass

import mujoco as mj
import numpy as np
from hebbian_rua.client.contract.server_api import JobGripper, JobJointsGoal, JobMove

from ..physics import make_model
from ..trials.pickup import Pickup, SoftGripper
from .perception import PickupView


@dataclass(frozen=True)
class Mount:
    """Jaw endpoints, task setpoints and a clear observation pose, in radians."""

    endpoints: tuple[float, float]
    pregrasp: float
    grip: float
    release: float
    observe: tuple[float, ...]

    def __post_init__(self):
        a, b = self.endpoints
        if not (
            len(self.observe) == 5
            and np.isfinite([a, b, *self.observe]).all()
            and a <= self.grip < self.pregrasp <= self.release <= b
        ):
            raise ValueError("Expected a calibrated jaw and an observation pose")

    def jaw(self, angle):
        a, b = self.endpoints
        return JobGripper(gripper_opening=(angle - a) / (b - a), max_joint_speed=0.2)


def move(q, speed=0.25):
    return JobMove(goal=JobJointsGoal(joints=list(q)), max_joint_speed=speed)


class Goals(SoftGripper):
    def __init__(self):
        super().__init__(make_model())

    def grasp(self, view: PickupView, support_z: float) -> Pickup:
        return Pickup(
            self._solve(view.xy, view.heading_rad, support_z + 0.043),
            self._solve(view.xy, view.heading_rad, support_z + self.PINCH_HEIGHT),
        )

    def above(self, xy, rim_z):
        """Solve a stationary point above the opening with a consistent wrist angle."""
        q = np.array([-0.24, 0.25, -0.85, 1.23, 0.0])
        goal = np.array([*xy, rim_z + 0.105])
        jac = np.empty((3, self.model.nv))
        free = [0, 1, 3]
        for _ in range(12):
            error = goal - self.position(q)
            if np.linalg.norm(error) < 1e-6:
                return tuple(map(float, q))
            mj.mj_jacSite(self.model, self.data, jac, None, self.tool.id)
            delta = np.linalg.solve(jac[:, free], error)
            q[free] += delta
        raise ValueError("Could not solve a stationary placement above the cup")
