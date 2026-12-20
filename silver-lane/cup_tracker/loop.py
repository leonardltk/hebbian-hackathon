"""A latest-frame camera loop and one short, supervised follow test."""

import asyncio
import time
from dataclasses import dataclass
from math import degrees, radians
from statistics import median

from hebbian_rua.client.contract.server_api import JobJointsGoal, JobMove

from silver_lane import ROLE

from .feed import CAMERA, assigned, require
from .safety import CLIENT, age_ms, check_arm, check_server, session_safe
from .servo import MAX_MOVES, MAX_PATH, SPEED, correction
from .vision import Lock, detect


@dataclass
class Seen:
    timestamp: int
    hit: object
    candidates: int
    seq: int


class CameraLoop:
    def __init__(self, stream):
        self.stream = stream
        self.seen = None
        self.n = 0
        self.hits = 0
        self.locks = 0
        self.ms = []
        self.lock = Lock()
        self.since = None
        self.last = None
        self.task = None
        self.error = None
        self.reference = None

    async def __aenter__(self):
        self.task = asyncio.create_task(self.analyze())
        return self

    async def __aexit__(self, *_):
        self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)

    async def analyze(self):
        i = 0
        try:
            while True:
                f = await self.stream.next(i, 40 if i == 0 else 2)
                i = f.seq
                start = time.perf_counter()
                candidates = detect(f.image)
                self.ms.append((time.perf_counter() - start) * 1000)
                self.n += 1
                now = time.time_ns()
                self.since = self.since or now
                self.last = now
                self.hits += bool(candidates)
                hit = self.lock.push(candidates, f.timestamp, now)
                if hit is not None:
                    self.locks += 1
                self.seen = Seen(f.timestamp, hit, len(candidates), i)
        except Exception as exc:  # noqa: BLE001 - invalidate lock on any image or transport failure
            self.error = type(exc).__name__
            self.seen = None

    def target(self):
        s = self.seen
        if not s or not s.hit or self.error:
            return None
        if not 0 <= time.time_ns() - s.timestamp < 240_000_000:
            return None
        if self.reference and (
            abs(s.hit.hue - self.reference.hue) > 9
            or not 0.28 < s.hit.fraction / self.reference.fraction < 3.6
        ):
            return None
        return s.hit

    def summary(self):
        span = ((self.last or 0) - (self.since or 0)) / 1e9
        return {
            "frames": self.n,
            "detected": self.hits,
            "locked": self.locks,
            "processed_fps": round((self.n - 1) / span, 1) if span > 0 else 0,
            "detection_ms": round(median(self.ms), 2) if self.ms else None,
        }


def center(t):
    return None if t is None else (round(t.x, 3), round(t.y, 3))


async def observe(client, video, seconds):
    arm = client.arm(ROLE)
    await video.stream.next(timeout=42)
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        require(not video.error, "Video unavailable")
        a = await asyncio.wait_for(arm.state(), 2)
        print(
            "view",
            video.n,
            "cup",
            center(video.target()),
            "mode",
            a.mode,
            "joint_age_ms",
            round(age_ms(a)),
            flush=True,
        )
        await asyncio.sleep(0.75)


async def ready(arm, video, timeout):
    end = time.monotonic() + timeout
    samples = []
    while time.monotonic() < end:
        require(not video.error, "Wrist video unavailable")
        a = await asyncio.wait_for(arm.state(), 1.5)
        check_arm(a)
        target = video.target()
        if (
            target
            and video.lock.count >= 5
            and -60 < age_ms(a) < 390
            and 0.09 < target.x < 0.91
            and 0.1 < target.y < 0.83
        ):
            stamp = int(a.sampled_unix_nano.root)
            if not samples or stamp > samples[-1]:
                samples.append(stamp)
            if len(samples) >= 3 and samples[-1] - samples[0] >= 170_000_000:
                return a, target
        else:
            samples.clear()
        await asyncio.sleep(0.045)
    raise RuntimeError("No stable cup lock with fresh joints. Held position.")


async def move_once(arm, video, origin, a, goal, deadline):
    action = JobMove(
        goal=JobJointsGoal(joints=goal),
        max_joint_speed=radians(SPEED),
        max_joint_acceleration=radians(20),
        max_joint_jerk=radians(80),
    )
    require(video.target() and -60 < age_ms(a) < 400, "Observation expired")
    run = None
    waiting = None
    try:
        run = await asyncio.wait_for(
            arm.start_job(
                [action],
                expected_revision=a.revision,
                purpose="Silver Lane supervised purple cup pointing adjustment",
            ),
            2,
        )
        waiting = asyncio.create_task(run.wait())
        until = min(deadline, time.monotonic() + 3.5)
        while not waiting.done():
            await asyncio.wait({waiting}, timeout=0.035)
            if waiting.done():
                break
            current = check_arm(
                await asyncio.wait_for(arm.state(), 0.6), origin, active=True
            )
            require(-60 < age_ms(current) < 750, "Joint stream stalled")
            require(video.target() is not None, "Cup lock lost")
            require(time.monotonic() < until, "Move deadline")
            for i in (0, 3):
                diff = abs(degrees(current.measured_joints[i] - a.measured_joints[i]))
                require(diff < 3, "Unexpected step")
        result = waiting.result()
        require(result.phase.state == "completed", "Motion interrupted")
        for step in result.steps:
            for item in step:
                rec = item.record.model_dump(mode="json")
                require(
                    not rec["command"].get("path_limited")
                    and not rec["command"].get("pose_limited"),
                    "Controller limited movement",
                )
        return run.id
    except BaseException:
        # A stop holds torque. Never release an unsupported arm on an error.
        try:
            await asyncio.wait_for(asyncio.shield(arm.stop()), 3)
        finally:
            if waiting and not waiting.done():
                waiting.cancel()
            if waiting:
                await asyncio.gather(waiting, return_exceptions=True)
        raise


async def settle(arm, origin, goal, prior, deadline):
    while time.monotonic() < deadline:
        a = await asyncio.wait_for(arm.state(), 0.75)
        check_arm(a, origin, active=True)
        if (
            a.mode == "holding"
            and not a.active_command
            and -60 < age_ms(a) < 425
            and int(a.sampled_unix_nano.root) > prior
        ):
            require(
                max(abs(degrees(u - v)) for u, v in zip(a.measured_joints, goal)) < 1.2,
                "Measured position differs from the last command",
            )
            return a
        await asyncio.sleep(0.045)
    raise RuntimeError("Could not confirm the settled pose")


async def follow(client, video, seconds=15, observer=None):
    """No enable, homing, scanning, jaw commands or unattended restarts."""
    require(1 <= seconds <= 15, "Select a short supervised test")
    arm = client.arm(ROLE, required_cameras=(CAMERA,))
    await video.stream.next(timeout=40)
    robot, state = await assigned(client)
    check_server(robot, state)
    require(
        session_safe(await client.get_session(), False, observer),
        "Unexpected control client",
    )
    origin = check_arm(await arm.state())
    pan0 = degrees(origin.measured_joints[0])
    async with client.session(client=CLIENT, record=True) as session:
        require(
            session_safe(session, True, observer), "Other operator or session mismatch"
        )
        # Establish a new lock on frames captured after connection. A moving
        # cup can cross the image while the session handshake is in flight.
        video.lock.reset()
        video.seen = None
        a, target = await ready(arm, video, 10)
        check_arm(a, origin)
        video.reference = target
        print(
            "Locked",
            center(target),
            "pan",
            round(pan0, 2),
            "tilt",
            round(degrees(origin.measured_joints[3]), 2),
            flush=True,
        )
        started = time.monotonic()
        deadline = started + seconds
        last_report = 0
        last_target = started
        last_checked = started
        previous_target = target
        path = 0
        moves = 0
        samples = 0
        prior_stamp = 0
        print("Following for up to", seconds, "seconds", flush=True)
        while (
            time.monotonic() < deadline - 1.45 and path < MAX_PATH and moves < MAX_MOVES
        ):
            if time.monotonic() - last_checked > 1.8:
                seen_session = await asyncio.wait_for(client.get_session(), 1.5)
                require(
                    session_safe(seen_session, True, observer)
                    and seen_session.id == session.id,
                    "Client list changed",
                )
                last_checked = time.monotonic()
            now = time.monotonic()
            if now >= deadline - 1.45:
                break
            require(not video.error, "Camera disconnected")
            a = check_arm(await asyncio.wait_for(arm.state(), 0.7), origin)
            obj = video.target()
            if now - last_report > 0.9:
                print(
                    "t",
                    round(now - started, 2),
                    "cup",
                    center(obj),
                    "pan/tilt",
                    [round(degrees(a.measured_joints[i]), 2) for i in (0, 3)],
                    "joint_age_ms",
                    round(age_ms(a)),
                    flush=True,
                )
                last_report = now
            if obj is None:
                if now - last_target > 0.7:
                    print("Target missing, holding position", flush=True)
                    break
            else:
                require(obj.delta(previous_target) < 0.24, "Target jumped")
                previous_target = obj
                last_target = now
            if (
                not obj
                or not -60 < age_ms(a) < 390
                or int(a.sampled_unix_nano.root) <= prior_stamp
            ):
                await asyncio.sleep(0.045)
                continue
            samples += 1
            prior_stamp = int(a.sampled_unix_nano.root)
            command = correction(a.measured_joints, obj, pan0)
            if not command:
                await asyncio.sleep(0.045)
                continue
            goal, step = command
            if path + step > MAX_PATH:
                break
            require(time.monotonic() < deadline - 1.2, "End of test")
            job = await move_once(arm, video, origin, a, goal, deadline)
            path += step
            moves += 1
            a = await settle(
                arm,
                origin,
                goal,
                prior_stamp,
                min(deadline + 0.6, time.monotonic() + 1.6),
            )
            prior_stamp = int(a.sampled_unix_nano.root)
            print(
                "Completed",
                job,
                "actual pan/tilt",
                [round(degrees(a.measured_joints[i]), 2) for i in (0, 3)],
                flush=True,
            )
            # Discard in-flight frames before making another decision.
            video.lock.reset()
            await asyncio.sleep(0.16)
        print(
            "Trial",
            {
                "seconds": round(time.monotonic() - started, 2),
                "moves": moves,
                "joint_samples": samples,
                "commanded_path_deg": round(path, 2),
            },
            flush=True,
        )
