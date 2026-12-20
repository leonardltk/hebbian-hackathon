"""Guards for this table. An operator still has to check physical clearance."""

import time
from math import degrees, hypot, isfinite

from silver_lane import ROBOT, ROLE

from .feed import JOINTS, SERIAL, WORKSPACE, require
from .servo import valid_joints

CLIENT = "Silver Lane cup tracker"


def age_ms(sample):
    require(sample.sampled_unix_nano is not None, "Feedback missing")
    stamp = int(sample.sampled_unix_nano.root)
    bound = getattr(sample, "_feedback_bound", None)
    if bound is None:
        return (time.time_ns() - stamp) / 1e6
    original, earliest = bound
    require(stamp == original, "Feedback timestamp changed")
    return (time.monotonic_ns() - earliest) / 1e6


def sampled_after(sample, start_ns):
    """Prove the sample postdates a local monotonic boundary."""
    elapsed = round(time.monotonic() * 1e9) - start_ns
    return age_ms(sample) * 1e6 < elapsed


def session_safe(session, joined, observer=None):
    if session is None or session.phase.state == "ended":
        return not joined
    if (
        session.phase.state != "active"
        or session.robot_id != ROBOT
        or session.workspace_id != WORKSPACE
        or not session.recording
    ):
        return False
    names = [p.client for p in session.clients if p.disconnected_unix_nano is None]
    if joined:
        if CLIENT not in names:
            return False
        names.remove(CLIENT)
    return not names or (
        len(names) == 1 and observer and names[0].split("@", 1)[0] == observer
    )


def check_server(inventory, state):
    require(
        inventory.can_control
        and inventory.reservation == "available"
        and inventory.readiness == "ready",
        "Arm unavailable or already in use",
    )
    (entry,) = inventory.arms
    require(
        entry.feedback_fresh and entry.mode == "holding", "Need fresh, powered hold"
    )
    require(
        state.robot == SERIAL
        and state.joint_names == JOINTS
        and state.surface_guard is not None
        and len(state.arms) == 1,
        "Unexpected geometry",
    )


def check_arm(a, origin=None, active=False):
    require(a.arm == ROLE and a.controller == "ik", "Wrong controller")
    require(
        not (a.fault or a.active_trip or a.interlocks or a.recovery_issue),
        "Controller fault, trip or interlock",
    )
    require(
        a.mode == "holding" or (active and a.mode == "moving"), "Arm must already hold"
    )
    require(active or a.active_command is None, "Arm is busy")
    require(a.rest_pose and len(a.rest_pose) == 5, "Missing saved rest pose")
    require(
        a.gripper_opening is not None and abs(a.gripper_opening - 1 / 7) < 0.035,
        "Gripper opening changed",
    )
    center = degrees((origin or a).measured_joints[0])
    require(
        valid_joints(a.measured_joints, center),
        "Outside the commissioned pointing pose",
    )
    require(a.tool is not None, "Missing tool position")
    x, y, z = a.tool.position
    radius = hypot(x - 0.0388353, y)
    require(
        0.16 < radius < 0.21
        and 0.095 < x < 0.19
        and 0.11 < y < 0.195
        and 0.375 < z < 0.455,
        "Outside the pointing area",
    )
    if origin:
        require(
            a.revision == origin.revision and a.rest_pose == origin.rest_pose,
            "Controller revision or rest position changed",
        )
        delta = [
            abs(degrees(v - u))
            for v, u in zip(a.measured_joints, origin.measured_joints)
        ]
        require(
            max(delta[i] for i in (1, 2, 4)) < 1.1 and delta[0] <= 9 and delta[3] <= 7,
            "Unexpected motion outside pan and tilt limits",
        )
    require(all(isfinite(v) for v in a.measured_joint_velocities), "Invalid velocity")
    return a
