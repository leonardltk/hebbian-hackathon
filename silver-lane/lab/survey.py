"""A single high camera reposition, separate from pickup and gripper control."""

import asyncio
import time
from contextlib import nullcontext

from cup_tracker.feed import Wrist, require
from silver_lane import ROLE

from .control import ready, run_one
from .feedback import CLIENT, check_session, close_to, inventory, still
from .geometry import BOARD, FIXED, MOVING, TOOL, frames, link_heights, np
from .motion_timing import current
from .overhead import locate
from .preview import joint_preview


def high(q, *, min_height=0.19):
    """Survey only. The stationary base and near-base shoulder need local clearance."""
    require(0.16 <= min_height <= 0.3, "High views only")
    xyz = frames(q)[TOOL][:3, 3]
    require(
        np.linalg.norm(xyz[:2] - [0.0388353, 0]) <= 0.255 and xyz[2] < 0.46,
        "Outside the high view sector",
    )
    for jaw in (-0.175, 0.25, 0.7, 1.2, 1.75):
        heights = link_heights(q, jaw)
        require(
            min(heights.values()) > 0.01
            and min(
                heights[k]
                for k in (FIXED, MOVING, BOARD, "wrist_camera_mount_link", "wrist_link")
            )
            > min_height,
            "Survey clearance violated",
        )


async def survey(
    client,
    expected,
    target,
    *,
    opening,
    speed_deg=8,
    min_height=0.19,
    execute=False,
    enable=False,
    stream=None,
    overhead=None,
):
    """Input radians. Return a fresh arm reading and a frame. Default is preview only."""
    require(0 < speed_deg <= 9, "Excessive survey speed")
    origin = await inventory(client)
    close_to(origin, expected, opening, 0.8)
    start = np.asarray(origin.measured_joints)
    end = np.asarray(target, float)
    travel = float(np.max(np.abs(np.degrees(end - start))))
    require(0.3 <= travel <= 42, "Outside a single view step")
    timing = current()
    if timing is not None:
        timing.row.update(max_travel_deg=round(travel, 3), speed_deg_s=speed_deg)
    for q in np.linspace(start, end, int(np.ceil(travel)) + 1):
        high(q, min_height=min_height + 0.01)

    def guard(a):
        if overhead is not None:
            require(
                not overhead.error and 0 <= time.monotonic() - overhead.stamp < 0.5,
                "Local overhead feed stalled",
            )
        high(a.measured_joints, min_height=min_height)

    async with Wrist(client) if stream is None else nullcontext(stream) as video:
        reference = (await locate(overhead))[0] if overhead is not None else None
        artifact, seconds = await joint_preview(client, start, end, speed_deg)
        bounds = artifact.model_dump(mode="json")["targets"][ROLE]["joint_limits"]
        print(
            "Four pose previews and compilation passed", seconds, "seconds", flush=True
        )
        await video.next(timeout=26)
        origin = await still(
            client,
            video,
            origin,
            start,
            origin.mode,
            tolerance_deg=0.45,
            span=2.0,
            timeout=14,
        )
        if not execute:
            return origin, video.latest, bounds
        check_session(await client.get_session())
        async with client.session(client=CLIENT, record=True) as session:
            check_session(session, session.id)
            if overhead is not None:
                await locate(overhead, reference)
            a = await ready(client, video, session.id, origin, enable=enable)
            await run_one(
                client,
                video,
                session.id,
                a,
                artifact,
                seconds,
                "Silver Lane supervised high view of the tabletop with empty jaws",
                guard=guard,
                max_age_ms=950,
            )
            await asyncio.sleep(0.45)
            final = await still(client, video, a, end, "holding", tolerance_deg=1.65)
            guard(final)
            if timing is not None:
                timing.verified(final, end)
            frame = video.latest
        check_session(await client.get_session())
        return final, frame, bounds
