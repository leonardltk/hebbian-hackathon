"""Offline SO-101 grasp IK. Units are metres and radians.

The planar two-link solution supplies both elbow branches. A short refinement
uses the complete URDF transforms, including the camera assembly's tool offset.
Every result requires a separate path, collision and controller preview check.
"""

from math import acos, asin, atan2, cos, hypot, isfinite, pi, sin, tau

from . import geometry as geo

# isort: split
# Geometry first selects the local NumPy installation in .rua-tools.
import numpy as np

_LINKS = ("shoulder_link", "upper_arm_link", "lower_arm_link", "wrist_link", geo.FIXED)
_POSITION_TOL = 1e-5  # 0.01 mm numerical residual only, not expected hardware accuracy
_ANGLE_TOL = 1e-5


def _wrap(a):
    return (a + pi) % tau - pi


def _guesses(target, pad, pitch, yaw, roll):
    """Solve the pan plane and the two-link triangle from zero-angle landmarks."""
    zero = geo.frames(np.zeros(5))
    pivot, shoulder, elbow, wrist = [zero[k][:3, 3] for k in _LINKS[:4]]
    upper = elbow - shoulder
    lower = wrist - elbow
    a, b = hypot(upper[0], upper[2]), hypot(lower[0], lower[2])
    u, v = atan2(upper[2], upper[0]), atan2(lower[2], lower[0])
    dx, dy = target[:2] - pivot[:2]
    radius, bearing = hypot(dx, dy), atan2(dy, dx)
    if radius < 1e-8:
        return
    # Tool +X rotates about -Z with wrist roll. Invert its XY projection
    # to obtain the roll for a directed world yaw, even when pitched.
    xy = geo.frames([0, 0, 0, pitch, 0])[geo.TOOL][:2, :2]
    for reverse in (False, True):
        pan = (pi if reverse else 0) - bearing
        # The off-centre pad shifts the pan plane slightly as roll changes.
        for _ in range(4):
            if yaw is not None:
                heading = yaw + pan
                x, y = np.linalg.solve(xy, [cos(heading), sin(heading)])
                roll = atan2(-y, x)
            centre = geo.frames([0, 0, 0, pitch, roll])[geo.TOOL] @ pad
            offset = asin(np.clip((centre[1] - pivot[1]) / radius, -1, 1))
            pan = (pi - offset if reverse else offset) - bearing
        x = (
            radius * cos(bearing + pan)
            + pivot[0]
            - shoulder[0]
            - (centre[0] - wrist[0])
        )
        z = target[2] - shoulder[2] - (centre[2] - wrist[2])
        cosine = (x * x + z * z - a * a - b * b) / (2 * a * b)
        if abs(cosine) > 1.001:  # allow small deviations from planar URDF axes
            continue
        bend = acos(np.clip(cosine, -1, 1))
        for delta in (-bend, bend):
            lift = u - atan2(z, x) + atan2(b * sin(delta), a + b * cos(delta))
            flex = v - u - delta
            yield np.array([pan, lift, flex, pitch - lift - flex, roll])


def _residual(q, target, pad, pitch, yaw, roll):
    poses = geo.frames(q)
    tool = poses[geo.TOOL]
    position = (tool @ pad)[:3]
    x, y, z = tool[:3, 2]
    measured_pitch = atan2(-z, cos(q[0]) * x - sin(q[0]) * y)
    closing = tool[:3, 0]
    twist = q[4] - roll if yaw is None else _wrap(atan2(closing[1], closing[0]) - yaw)
    error = np.array([*(position - target), _wrap(measured_pitch - pitch), twist])

    # For a revolute joint, the derivative of a point is axis × (point - pivot).
    axes = np.array([poses[k][:3, 2] for k in _LINKS])
    pivots = np.array([poses[k][:3, 3] for k in _LINKS])
    jac = np.eye(5)
    jac[:3] = np.cross(axes, position - pivots).T
    jac[3] = [0, 1, 1, 1, 0]  # the three parallel pitch joints
    if yaw is not None:
        dx, dy, _ = np.cross(axes, closing).T
        x, y = closing[:2]
        jac[4] = (x * dy - y * dx) / (x * x + y * y)
    return error, jac


def solve(target, seed, limits, *, contact_rad, pitch=pi / 2, jaw_yaw=None, q4=None):
    """Return five angles closest to seed among matching in-limit solutions.

    target is world XYZ at jaw_center(q, contact_rad), even during a wider
    pre-grasp. limits must be five live (lower, upper) pairs in geo.JOINTS
    order. Pitch runs from horizontal (0) to straight down (pi/2).
    jaw_yaw is the world XY heading of tool +X, directed to distinguish pads.
    At a tilt this differs from RUA's projected-reference yaw. Alternatively
    specify q4 for fixed wrist roll, which defaults to seed[4].

    Raises ValueError for invalid inputs, unreachable targets or excess error.
    No motion, jaw commands, collision checks or live-state access occur here.
    """
    target = geo._array(target, (3,))
    seed = geo._array(seed, (5,))
    low, high = geo._array(limits, (5, 2)).T
    if np.any(low >= high):
        raise ValueError("Expected strictly ordered live joint limits")
    if not 0 <= pitch <= pi / 2:
        raise ValueError("Expected downward pitch in [0, pi/2]")
    jaw = geo._model().find("joint[@name='gripper']/limit")
    if not float(jaw.get("lower")) <= contact_rad <= float(jaw.get("upper")):
        raise ValueError("Contact angle is outside the URDF gripper range")
    if jaw_yaw is not None:
        if q4 is not None or not isfinite(jaw_yaw) or pitch < 1e-4:
            raise ValueError(
                "Specify finite jaw_yaw at a downward pitch or q4, not both"
            )
        jaw_yaw = _wrap(jaw_yaw)
    else:
        q4 = seed[4] if q4 is None else q4
        if not low[4] <= q4 <= high[4]:
            raise ValueError("Requested wrist roll is outside live limits")

    # This pad reference remains attached to the tool for this contact angle.
    zero = np.zeros(5)
    pad = np.linalg.solve(
        geo.frames(zero)[geo.TOOL], [*geo.jaw_center(zero, contact_rad), 1]
    )
    args = (target, pad, pitch, jaw_yaw, q4)
    solutions = []
    for q in _guesses(*args):
        for _ in range(8):
            error, jac = _residual(q, *args)
            if np.max(np.abs(error)) < 1e-10:
                break
            correction = np.linalg.lstsq(jac, error, rcond=1e-8)[0]
            q -= np.clip(correction, -0.15, 0.15)
        # Select the nearest equivalent revolute angles inside the actual
        # limits. Never accept a clipped unreachable pose without rechecking FK.
        lower_turn = np.ceil((low - q - 1e-9) / tau)
        upper_turn = np.floor((high - q + 1e-9) / tau)
        if np.any(lower_turn > upper_turn):
            continue
        q += tau * np.clip(np.rint((seed - q) / tau), lower_turn, upper_turn)
        q = np.clip(q, low, high)
        error, _ = _residual(q, *args)
        if (
            np.linalg.norm(error[:3]) <= _POSITION_TOL
            and max(abs(error[3:])) <= _ANGLE_TOL
        ):
            solutions.append(q)
    if not solutions:
        raise ValueError("No solution meets the live limits and grasp pose tolerances")
    return min(solutions, key=lambda q: np.linalg.norm(q - seed))
