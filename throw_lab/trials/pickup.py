"""Convert an observed tabletop capsule into SO-101 joint goals for RUA."""

import math
from dataclasses import dataclass

import mujoco as mj
import numpy as np


@dataclass(frozen=True)
class Pickup:
    hover: tuple[float, ...]
    pinch: tuple[float, ...]


class SoftGripper:
    """Use a private copy of the calibrated arm geometry, with no plant state."""

    # The SO-101 tool origin is offset from the midline of the soft fingers.
    # The long capsule axis should run across the pads, along local +Y.
    PAD_OFFSET = 0.0045
    ROLL_OFFSET = 0.04868
    LIFT_HEIGHT = 0.055
    PINCH_HEIGHT = 0.0038
    OPEN_ANGLE = 0.20

    def __init__(self, model):
        self.model = model
        self.data = mj.MjData(model)
        self.pivot = tuple(map(float, model.body("shoulder_link").pos[:2]))
        self.tool = self.data.site("gripper_frame")
        self.body = model.site("gripper_frame").bodyid[0]
        self.data.qpos[5] = self.OPEN_ANGLE

    def position(self, measured_joints):
        """Estimate the finger location from encoders, independently of the camera."""
        self.data.qpos[:5] = measured_joints
        mj.mj_forward(self.model, self.data)
        return tuple(map(float, self.tool.xpos))

    def pickup(self, xy, heading):
        return Pickup(
            self._solve(xy, heading, self.LIFT_HEIGHT),
            self._solve(xy, heading, self.PINCH_HEIGHT),
        )

    def _solve(self, xy, heading, height):
        """Solve a downward tool pose. RUA plans each approach and lift."""
        model, data = self.model, self.data
        q = data.qpos[:5]
        q[0] = -math.atan2(xy[1] - self.pivot[1], xy[0] - self.pivot[0])
        q[1:4] = [-0.15, 0.40, 1.32]
        yaw = heading + self.ROLL_OFFSET - math.pi / 2
        q[4] = math.remainder(yaw + q[0], math.pi)
        jac = np.empty((3, model.nv))
        for _ in range(12):
            mj.mj_forward(model, data)
            point = self.tool.xpos - self.PAD_OFFSET * self.tool.xmat.reshape(3, 3)[:, 0]
            residual = np.r_[
                [*xy, height] - point,
                math.pi / 2 - q[1:4].sum(),
                math.remainder(yaw + q[0] - q[4], math.pi),
            ]
            if np.linalg.norm(residual) < 1e-7:
                # Static deflection of the calibrated compliant position actuators.
                request = q + data.qfrc_bias[:5] / model.actuator_gainprm[:5, 0]
                return tuple(map(float, request))
            mj.mj_jac(model, data, jac, None, point, self.body)
            matrix = np.vstack([jac[:, :5], [0, 1, 1, 1, 0], [-1, 0, 0, 0, 1]])
            q += np.linalg.solve(matrix, residual)
        raise ValueError("No downward pickup solution for the observed capsule")
