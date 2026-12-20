"""Read-only checks for one supervised RUA step. All angles are radians."""

import asyncio
import time

from cup_tracker.feed import JOINTS, SERIAL, WORKSPACE, assigned, require
from cup_tracker.safety import age_ms, sampled_after
from silver_lane import ROBOT, ROLE

from .geometry import TOOL, frames, np

CLIENT = "Silver Lane supervised tabletop"


def check_session(session, joined_id=None):
    if joined_id is None:
        require(
            session is None or session.phase.state == "ended", "Session already in use"
        )
        return
    require(
        session is not None
        and session.id == joined_id
        and session.robot_id == ROBOT
        and session.workspace_id == WORKSPACE
        and session.phase.state == "active"
        and session.recording
        and [p.client for p in session.clients if p.disconnected_unix_nano is None]
        == [CLIENT],
        "Recording session or command owner changed",
    )


def check_state(state):
    require(
        state.robot == SERIAL
        and state.joint_names == JOINTS
        and len(state.arms) == 1
        and state.surface_guard is not None
        and state.surface_guard.surface_height_meters == 0.0
        and state.surface_guard.leeway_meters <= 0.01,
        "Unexpected hardware or surface",
    )
    (a,) = state.arms
    require(
        a.arm == ROLE
        and a.controller == "ik"
        and a.tool is not None
        and not (a.fault or a.active_trip or a.interlocks or a.recovery_issue),
        "Missing tool or controller issue",
    )
    q = np.asarray(a.measured_joints, float)
    require(
        q.shape == (5,)
        and np.isfinite(q).all()
        and a.gripper_opening is not None
        and 0 <= a.gripper_opening <= 1,
        "Invalid joint feedback",
    )
    require(
        np.linalg.norm(frames(q)[TOOL][:3, 3] - a.tool.position) < 0.0003,
        "Controller and local geometry disagree",
    )
    return a


async def inventory(client):
    (robot, state), session = await asyncio.wait_for(
        asyncio.gather(assigned(client), client.get_session()), 13
    )
    check_session(session)
    a = check_state(state)
    require(
        a.mode in ("disabled", "holding")
        and robot.can_control
        and robot.readiness == ("ready" if a.mode == "holding" else "disabled")
        and robot.reservation == "available"
        and robot.arms[0].feedback_fresh
        and robot.arms[0].mode == a.mode
        and not a.active_command,
        "Arm not available",
    )
    return a


def close_to(a, q, opening, tolerance_deg=1.1):
    require(
        np.max(np.abs(np.degrees(a.measured_joints - np.asarray(q)))) <= tolerance_deg,
        "Unexpected measured joint position",
    )
    require(abs(a.gripper_opening - opening) < 0.02, "Unexpected jaw opening")


async def still(
    client,
    video,
    origin,
    q,
    mode,
    *,
    timeout=8,
    opening=None,
    tolerance_deg=1.1,
    span=0.12,
):
    """Require advancing camera and state after every network round trip."""
    start = time.monotonic()
    count = video.count
    stamps = []
    after = round(time.monotonic() * 1e9)
    require(0.12 <= span <= 5, "Invalid stability interval")
    while time.monotonic() - start < timeout:
        require(not video.error, "Video unavailable")
        a = check_state(await asyncio.wait_for(client.state(), 1.5))
        require(
            a.revision == origin.revision and a.mode == mode and not a.active_command,
            "Arm revision or mode changed",
        )
        if mode == "holding":
            require(
                a.rest_pose
                and len(a.rest_pose) == 5
                and (not origin.rest_pose or a.rest_pose == origin.rest_pose),
                "Saved rest pose changed",
            )
        if (
            video.latest
            and video.count >= count + 2
            and 0 <= video.latest.age_ms < 380
            and a.sampled_unix_nano
            and -100 < age_ms(a) < 400
            and sampled_after(a, after)
        ):
            close_to(
                a,
                q,
                origin.gripper_opening if opening is None else opening,
                tolerance_deg,
            )
            stamp = int(a.sampled_unix_nano.root)
            if stamps and not 0 <= stamp - stamps[-1] <= 550_000_000:
                stamps.clear()
            if not stamps or stamp > stamps[-1]:
                stamps.append(stamp)
            if len(stamps) >= 3 and stamps[-1] - stamps[0] >= span * 1e9:
                return a
        else:
            stamps.clear()
        await asyncio.sleep(0.055)
    raise RuntimeError("No joint and camera lock within the observation window")
