"""Run one previewed, supervised RUA segment. No automatic retries or shutdown."""

import asyncio
import time
import uuid

from cup_tracker.feed import CAMERA, require
from cup_tracker.safety import age_ms
from silver_lane import ROLE

from .feedback import check_session, check_state, close_to, still
from .geometry import np
from .motion_timing import current
from .preview import same_request


def track(a, origin, goal, tolerance_deg):
    require(
        a.mode in ("holding", "moving")
        and a.rest_pose == origin.rest_pose
        and a.revision == origin.revision,
        "Control state changed",
    )
    q = np.array(a.measured_joints)
    start = np.array(origin.measured_joints)
    delta = np.asarray(goal) - start
    phase = np.clip((q - start) @ delta / max(1e-12, delta @ delta), 0, 1)
    require(
        np.max(np.abs(np.degrees(q - start - phase * delta))) < tolerance_deg,
        "Measured motion outside expected segment",
    )
    return float(phase * np.max(np.abs(np.degrees(delta))))


def completed(result, artifact):
    require(
        result.phase.state == "completed"
        and result.arms == [ROLE]
        and result.compilation_id == artifact.compilation_id,
        "Job did not complete as submitted",
    )
    (items,) = result.steps
    (item,) = items
    rec = item.record.model_dump(mode="json")
    require(
        rec["phase"]["kind"] == "finished"
        and rec["phase"]["completion"]["outcome"] == "completed"
        and rec["command"].get("path_limited") is None
        and rec["command"].get("pose_limited") is None,
        "Movement limited or incomplete",
    )
    op = artifact.source.steps[0].arms[ROLE]
    if op.kind == "move":
        require(
            rec["command"]["kind"] == "move"
            and same_request(rec["command"].get("destination_joints"), op.goal.joints),
            "Unexpected destination in completed command",
        )
    return rec


async def run_one(
    client,
    video,
    session_id,
    origin,
    artifact,
    seconds,
    purpose,
    *,
    guard,
    max_age_ms=800,
    tolerance_deg=2.5,
):
    """Only accept a single compiled action. The caller supplies a scene-specific guard."""
    arm = client.arm(ROLE, required_cameras=(CAMERA,))
    (step,) = artifact.source.steps
    require(list(step.arms) == [ROLE], "Command must target one arm")
    op = step.arms[ROLE]
    require(
        op.kind in ("move", "gripper")
        and 0 < seconds <= 12
        and 0 < max_age_ms <= 1000
        and 0 < tolerance_deg <= 3,
        "Outside single-step bounds",
    )
    is_move = op.kind == "move"
    goal = op.goal.joints if is_move else origin.measured_joints
    require(
        origin.mode == "holding" and origin.rest_pose and not origin.active_command,
        "Powered hold required",
    )
    guard(origin)
    check_session(await asyncio.wait_for(client.get_session(), 2), session_id)
    recent = check_state(await asyncio.wait_for(client.state(), 0.6))
    require(
        recent.revision == origin.revision
        and recent.mode == "holding"
        and recent.rest_pose == origin.rest_pose
        and not recent.active_command,
        "Arm changed before submission",
    )
    close_to(recent, origin.measured_joints, origin.gripper_opening, 0.55)
    guard(recent)
    require(
        -100 < age_ms(recent) < 400
        and -100 < age_ms(origin) < 950
        and video.latest
        and 0 <= video.latest.age_ms < 400
        and not video.error,
        "Feedback expired before submission",
    )
    task = None
    job_id = None
    operation = uuid.uuid4()
    timing = current()
    print("Submitting once", operation, purpose, flush=True)

    async def monitor():
        last = time.monotonic()
        best = 0.0
        prior = int(recent.sampled_unix_nano.root)
        while True:
            a = check_state(await asyncio.wait_for(client.state(), 0.65))
            require(
                -100 < age_ms(a) < max_age_ms
                and video.latest
                and 0 <= video.latest.age_ms < max_age_ms
                and not video.error,
                "Feedback stalled",
            )
            stamp = int(a.sampled_unix_nano.root)
            require(stamp >= prior, "Joint timestamps reversed")
            prior = stamp
            progress = track(a, origin, goal, tolerance_deg)
            if timing is not None:
                timing.observe(progress, time.monotonic_ns() - round(age_ms(a) * 1e6))
            require(progress >= best - min(1.25, tolerance_deg), "Unexpected reversal")
            best = max(best, progress)
            if is_move:
                require(
                    abs(a.gripper_opening - origin.gripper_opening) < 0.02,
                    "Jaw changed",
                )
            guard(a)
            if time.monotonic() - last > 1:
                print(
                    "Measured xyz mm",
                    np.round(np.array(a.tool.position) * 1000, 1),
                    "age ms",
                    round(age_ms(a)),
                    round(video.latest.age_ms),
                    flush=True,
                )
                last = time.monotonic()
            await asyncio.sleep(0.045)

    async def owner():
        while True:
            await asyncio.sleep(1)
            check_session(await asyncio.wait_for(client.get_session(), 2), session_id)

    async def submit():
        nonlocal job_id
        if timing is not None and not timing.deferred_dispatch:
            timing.dispatch()
        job = await asyncio.wait_for(
            client.start_compiled_job_execution(
                artifact.compilation_id,
                expected_revisions={ROLE: origin.revision},
                operation_id=operation,
                required_cameras=(CAMERA,),
                purpose=purpose,
            ),
            3,
        )
        job_id = job.id
        if timing is not None:
            timing.mark("ack")
        print("Job", job_id, flush=True)
        result = await asyncio.wait_for(job.wait(), seconds + 4)
        check_session(await asyncio.wait_for(client.get_session(), 2), session_id)
        return result

    watchers = [asyncio.create_task(monitor()), asyncio.create_task(owner())]
    try:
        task = asyncio.create_task(submit())
        done, _ = await asyncio.wait(
            [task, *watchers], return_when=asyncio.FIRST_COMPLETED
        )
        for watch in watchers:
            if watch in done:
                watch.result()
                raise RuntimeError("Monitor exited")
        rec = completed(task.result(), artifact)
        if timing is not None:
            timing.complete(rec)
        print("Completed", job_id, rec["phase"]["completion"], flush=True)
        return rec
    except BaseException:
        print(
            "Stop requested. Inspect the measured pose before any further command.",
            flush=True,
        )
        stopped = await asyncio.wait_for(asyncio.shield(arm.stop()), 4)
        print("Stop acknowledged", stopped.completed, flush=True)
        require(stopped.completed, "STOP UNCONFIRMED. Check the arm locally.")
        raise
    finally:
        work = [*watchers, *([task] if task else [])]
        for w in work:
            if not w.done():
                w.cancel()
        await asyncio.gather(*work, return_exceptions=True)


async def ready(client, video, session_id, origin, *, enable=False):
    arm = client.arm(ROLE, required_cameras=(CAMERA,))
    check_session(await asyncio.wait_for(client.get_session(), 3), session_id)
    q = origin.measured_joints
    if origin.mode == "disabled":
        require(enable, "Require supervised enable at the current pose")
        a = await still(client, video, origin, q, "disabled", tolerance_deg=0.35)
        check_session(await asyncio.wait_for(client.get_session(), 2), session_id)
        require(
            -100 < age_ms(a) < 400
            and video.latest
            and 0 <= video.latest.age_ms < 400
            and not video.error,
            "Stale before enable",
        )
        print("Enabling hold at the verified starting pose", flush=True)
        answer = await asyncio.wait_for(arm.enable(expected_revision=a.revision), 6)
        require(answer.completed, "Enable refused")
        print(
            "Hold enabled. Automatic shutdown must not be used from an elevated rest.",
            flush=True,
        )
        check_session(await asyncio.wait_for(client.get_session(), 3), session_id)
    a = await still(client, video, origin, q, "holding", tolerance_deg=0.65)
    if origin.mode == "disabled":
        require(
            np.max(np.abs(np.degrees(np.array(a.rest_pose) - q))) < 0.65,
            "Saved pose mismatch",
        )
    return a
