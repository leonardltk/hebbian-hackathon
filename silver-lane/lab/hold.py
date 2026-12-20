"""One supervised torque enable at a measured low rest. No pose or jaw jobs.

Only call with local support and inspection after a fault, and an operator at
the cutoff. Never call from a retry loop. A missing acknowledgement requires
a separate read-only state check even if the most recent pose looked safe.
"""

import asyncio
import time

from cup_tracker.feed import CAMERA, require
from cup_tracker.safety import age_ms
from silver_lane import ROLE

from .feedback import CLIENT, check_session, close_to, inventory, still
from .geometry import np


def check_rest(a, expected, opening):
    close_to(a, expected, opening, 0.4)
    require(
        a.mode == "disabled"
        and a.rest_pose is None
        and not a.active_command
        and not (a.active_trip or a.fault or a.recovery_issue or a.interlocks)
        and 0 < a.tool.position[2] <= 0.03,
        "Expected a supported low disabled pose",
    )


def check_views(video, overhead):
    require(
        not video.error
        and video.latest
        and 0 <= video.latest.age_ms < 380
        and not overhead.error
        and overhead.image is not None
        and 0 <= time.monotonic() - overhead.stamp < 0.35,
        "Camera feedback expired",
    )


async def establish_hold(client, video, overhead, expected, opening, *, enable=False):
    original = await inventory(client)
    check_rest(original, expected, opening)
    await asyncio.gather(video.next(timeout=16), overhead.next(timeout=6))
    a = await still(
        client,
        video,
        original,
        expected,
        "disabled",
        timeout=9,
        span=2.0,
        opening=opening,
        tolerance_deg=0.4,
    )
    check_views(video, overhead)
    check_rest(a, expected, opening)
    print(
        "Verified stationary disabled pose",
        np.round(np.degrees(a.measured_joints), 3),
        "jaw",
        a.gripper_opening,
        "age ms",
        round(age_ms(a)),
        flush=True,
    )
    if not enable:
        return a
    check_session(await asyncio.wait_for(client.get_session(), 2))
    async with client.session(client=CLIENT, record=True) as session:
        check_session(session, session.id)
        current = await still(
            client,
            video,
            a,
            expected,
            "disabled",
            span=0.35,
            timeout=4,
            opening=opening,
            tolerance_deg=0.4,
        )
        check_session(await asyncio.wait_for(client.get_session(), 1.5), session.id)
        check_rest(current, expected, opening)
        check_views(video, overhead)
        require(-100 < age_ms(current) < 400, "Observation expired before enable")
        arm = client.arm(ROLE, required_cameras=(CAMERA,))
        print(
            "Requesting a single stationary hold. Verify motor state if interrupted.",
            flush=True,
        )
        ack = await asyncio.wait_for(arm.enable(expected_revision=current.revision), 5)
        require(ack.completed, "Enable did not complete. Check current state.")
        print("Enable acknowledged", ack.record.command_id, flush=True)
        await asyncio.sleep(0.25)
        held = await still(
            client,
            video,
            current,
            expected,
            "holding",
            timeout=5,
            opening=opening,
            tolerance_deg=0.65,
            span=0.5,
        )
        require(
            np.max(np.abs(np.degrees(np.array(held.rest_pose) - expected))) <= 0.45,
            "Unexpected saved rest pose",
        )
        check_views(video, overhead)
        print(
            "Measured hold",
            np.round(np.degrees(held.measured_joints), 3),
            held.gripper_opening,
            flush=True,
        )
    check_session(await asyncio.wait_for(client.get_session(), 2))
    return await still(
        client,
        video,
        held,
        expected,
        "holding",
        timeout=4,
        opening=opening,
        tolerance_deg=0.65,
    )
