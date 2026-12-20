"""Bounded visual corrections. No hardware access in this module."""

from math import degrees, hypot, isfinite, radians

# This test is specific to the seated base, empty gripper and forward wrist pose.
REFERENCE = (-57.1, -30.0, -44.5, 54.0, -82.4)
PAN_SPAN = 8.0
TILT_SPAN = 6.0
MAX_STEP = 1.8
SPEED = 5.0
MAX_PATH = 14.0
MAX_MOVES = 9


def valid_joints(q, pan_center=REFERENCE[0]):
    if len(q) != 5 or not all(isfinite(x) for x in q):
        return False
    ranges = (PAN_SPAN + 1, 1.5, 1.5, TILT_SPAN + 1, 1.5)
    base_pose = (pan_center, *REFERENCE[1:])
    return (
        -65 <= pan_center <= -49
        and -66 <= degrees(q[0]) <= -48
        and all(abs(degrees(x) - base) <= r for x, base, r in zip(q, base_pose, ranges))
    )


def clamp(v, low, high):
    return min(high, max(low, v))


def correction(q, obj, pan_center=REFERENCE[0]):
    """Horizontal error controls pan, vertical error controls wrist flex."""
    if obj is None or not valid_joints(q, pan_center):
        return None
    dx, dy = obj.x - 0.5, obj.y - 0.45
    if not all(isfinite(a) and abs(a) <= 0.5 for a in (dx, dy)):
        return None
    # A small deadband prevents chasing compression noise and servo backlash.
    pan = 0 if abs(dx) < 0.055 else dx * 17
    tilt = 0 if abs(dy) < 0.07 else dy * 12
    norm = hypot(pan, tilt)
    if norm < 0.55:
        return None
    scale = min(1.0, MAX_STEP / norm)
    fixed = list(q)
    for i, delta, span in [(0, pan, PAN_SPAN), (3, tilt, TILT_SPAN)]:
        center = pan_center if i == 0 else REFERENCE[i]
        fixed[i] = radians(
            clamp(degrees(q[i]) + delta * scale, center - span, center + span)
        )
    step = degrees(hypot(fixed[0] - q[0], fixed[3] - q[3]))
    if step < 0.55 or step > MAX_STEP + 1e-7 or not valid_joints(fixed, pan_center):
        return None
    return fixed, step
