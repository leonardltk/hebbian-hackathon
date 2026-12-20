"""Local image-based alignment for the single moving wrist camera.

Bench pixels provide only an empty-jaw survey seed. Feedback at the survey
pose establishes the displaced goal relative to the demonstrated goal.
"""

import math
from dataclasses import dataclass

import numpy as np

from ..trials.vision import Unobserved
from .decisions import XY
from .station import Pose, translate


def rotation(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


def bench_seed(reference, observed, *, radius_m=0.040):
    """Weak perspective initial estimate from the ellipse, never a release goal.

    The fixed, registered view looks across the base with the camera's right
    approximately along base X. The two ellipse diameters give different local
    image scales. The approximate cup size is used only to find the next view.
    """
    if not observed.usable or not reference.same_scale(observed):
        raise Unobserved("Need the selected rim at the demonstrated image scale")
    duv = np.subtract(observed.center_px, reference.center_px)
    angle = math.radians(reference.angle_deg)
    axes = 0.5 * np.asarray(reference.axes_px)
    # The major axis points toward image right. Image v increases downward.
    along, across = rotation(-angle) @ duv
    sign = 1 if math.cos(angle) >= 0 else -1
    return float(sign * radius_m * along / axes[0]), float(
        -sign * radius_m * across / axes[1]
    )


def image_shift(goals, joints, pixel_error, scale_m_px):
    """Small, observed correction in the current wrist image plane.

    On this SO-101 mounting, camera right is opposite tool X and the lower
    image edge faces the arm. Measure the response before trusting the result.
    """
    goals.position(joints)
    frame = goals.tool.xmat.reshape(3, 3)
    x = frame[:2, 0]
    if np.linalg.norm(x) < 0.5 or not math.isfinite(scale_m_px) or scale_m_px <= 0:
        raise Unobserved("No usable wrist-plane direction")
    right = -x / np.linalg.norm(x)
    down = np.array([right[1], -right[0]])
    # For +X forward and +Y left, image down is a clockwise quarter turn.
    du, dv = pixel_error
    return tuple(map(float, (du * right + dv * down) * scale_m_px))


def pill_shift(goals, q, reference, observed):
    # Approximate 26 mm long axis sets the initial step scale only. Closing
    # requires a measured match to the demonstrated open-jaw image.
    return image_shift(
        goals,
        q,
        np.subtract(observed.center_px, reference.center_px),
        0.026 / observed.length_px,
    )


@dataclass(frozen=True)
class CupMove:
    """Reproduce each demonstrated wrist attitude relative to the shoulder."""

    turn_rad: float
    reach_m: float

    @classmethod
    def from_offset(cls, goals, reference, offset):
        old = np.subtract(reference.held_tool_m[:2], goals.pivot)
        new = old + offset
        turn = math.atan2(old[0] * new[1] - old[1] * new[0], old @ new)
        return cls(turn, float(np.linalg.norm(new) - np.linalg.norm(old)))

    def displacement(self, goals, pose):
        p = np.subtract(pose.held_tool_m[:2], goals.pivot)
        # The commanded azimuth differs slightly between survey and release.
        # Rotate the whole wrist rather than twisting the camera about its roll.
        radial = rotation(-pose.q[0])[:, 0]
        return tuple(
            map(float, rotation(self.turn_rad) @ (p + self.reach_m * radial) - p)
        )

    def goal(self, goals, pose, *, survey=False):
        if not self.turn_rad and not self.reach_m:
            return pose
        radial = rotation(-pose.q[0])[:, 0]
        # For a farther cup, use forward tilt to share the extra reach with
        # the wrist. Keep tool height unchanged. The viewing ray turns around
        # a point approximately 55 mm below the inspection tool.
        extra = max(self.reach_m, 0.0)
        lean = math.atan2(extra, 0.46 if survey else 0.165)
        reach = self.reach_m - (0.055 * math.sin(lean) if survey else 0.0)
        along = tuple(map(float, reach * radial))
        q = translate(goals, pose, along, tilt_delta=-lean).goal.joints
        q[0] = pose.q[0] - self.turn_rad
        q[4] = pose.q[4]
        dx, dy = CupMove(self.turn_rad, reach).displacement(goals, pose)
        x, y, z = pose.held_tool_m
        return Pose(q=q, speed=pose.speed, held_tool_m=(x + dx, y + dy, z))

    @classmethod
    def from_survey(cls, goals, reference, measured_q, reference_q):
        """Use measured displacement, not the requested waypoint position."""
        origin = np.asarray(goals.pivot)
        before = np.asarray(goals.position(reference_q)[:2]) - origin
        current = np.asarray(goals.position(measured_q)[:2]) - origin
        turn = reference_q[0] - measured_q[0]
        delta = rotation(-turn) @ current - before
        radial = rotation(-reference_q[0])[:, 0]
        lean = sum(reference_q[1:4]) - sum(measured_q[1:4])
        reach = float(delta @ radial) + 0.055 * math.sin(lean)
        if abs(delta @ np.array([-radial[1], radial[0]])) > 0.004:
            raise Unobserved("Survey response did not match the wrist plane")
        return cls(turn, reach)


def pickup_view(goals, pose, offset, roll=0.0, *, contact_z=0.019):
    """Move a wrist view to a different plate while retaining the recorded image geometry.

    Lean the empty wrist forward for an extended view. Rotate about the
    nominal pinch point, so the pill stays close to the camera axis. At
    contact the tilt returns to its taught value. Arm pan rotates the view
    as a whole. The measured image axis then determines the roll.
    """
    if offset == (0, 0):
        return pose.model_copy(update={"q": (*pose.q[:4], pose.q[4] + roll)})
    point = np.asarray(pose.held_tool_m[:2]) - goals.pivot
    new = point + offset
    radius = float(np.linalg.norm(new))
    height = max(pose.held_tool_m[2] - contact_z, 0.0)
    extra_reach = max(radius - np.linalg.norm(point), 0.0)
    # Share the additional reach between the shoulder and wrist. The SO-101
    # wrist-to-tip distance is about 167 mm in this assembly.
    lean = math.atan2(extra_reach, 0.167 + height) * min(0.5, height / 0.070)
    xy = np.asarray(offset) - math.tan(lean) * height * new / radius
    solution = translate(
        goals, pose, tuple(map(float, xy)), roll, tilt_delta=-lean, fixed_roll=True
    )
    q = solution.goal.joints
    x, y, z = pose.held_tool_m
    return Pose(q=q, speed=pose.speed, held_tool_m=(x + xy[0], y + xy[1], z))


@dataclass(frozen=True)
class Fix:
    rim_px: XY
    move: CupMove
    wrist_px: XY
    radius_px: float
    q: tuple[float, ...]
