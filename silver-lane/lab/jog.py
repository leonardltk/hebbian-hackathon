"""Supervised high-camera adjustments for Silver Lane. No power or jaw commands."""

import asyncio
import time
from builtins import ExceptionGroup
from contextlib import AsyncExitStack, nullcontext
from dataclasses import dataclass

from cup_tracker.feed import require
from cup_tracker.safety import age_ms, sampled_after

from .control import ready, run_one
from .feedback import CLIENT, check_session, check_state, close_to, inventory, still
from .geometry import TOOL, frames, np
from .motion_timing import current, measure
from .preview import joint_preview
from .resume import (
    UNVERIFIED,
    Blocked,
    Pose,
    begin_attempt,
    finish_attempt,
    pending_path,
    reconnect,
)
from .survey import high

# Shoulder pan and wrist flex in the desk arm's joint convention.
DIRECTIONS = {"left": (0, -1), "right": (0, 1), "up": (3, -1), "down": (3, 1)}
MAX_DEGREES = 5
MAX_OFFSET = np.array([12, 1.5, 1.5, 6, 1.5])
MIN_HEIGHT = 0.20
MAX_WAIT = 2.5
WINDOW = 120
DEMO_DEG = [-57.08, -29.95, -44.35, 53.89, -82.42]


@dataclass(frozen=True)
class Jog:
    direction: str
    degrees: int

    @classmethod
    def parse(cls, line):
        words = (
            line.lower().split()
            if line.isascii() and len(line.splitlines()) == 1
            else []
        )
        if (
            len(words) != 2
            or words[0] not in DIRECTIONS
            or words[1] not in [str(i) for i in range(1, MAX_DEGREES + 1)]
        ):
            raise ValueError("Use left, right, up or down followed by 1–5 degrees")
        return cls(words[0], int(words[1]))

    def target(self, start, anchor):
        axis, sign = DIRECTIONS[self.direction]
        require(
            type(self.degrees) is int and 1 <= self.degrees <= MAX_DEGREES,
            "Step outside limits",
        )
        end = np.array(start, dtype=float)
        end[axis] += np.radians(sign * self.degrees)
        for q in np.linspace(start, end, self.degrees + 1):
            envelope(q, anchor)
            high(q, min_height=MIN_HEIGHT + 0.01)
        if axis == 3:
            dz = frames(end)[TOOL][2, 3] - frames(start)[TOOL][2, 3]
            require(dz * sign < 0, "Wrist tilt would reverse height direction here")
        return end


def envelope(q, anchor):
    error = np.abs(np.degrees(np.asarray(q) - np.asarray(anchor)))
    require(
        error.shape == (5,) and np.all(error <= MAX_OFFSET + 1e-7),
        "Outside the approved range from the starting pose",
    )


def pose(q):
    pan, _, _, tilt, _ = np.degrees(q)
    z = 1000 * frames(q)[TOOL][2, 3]
    return f"pan {pan:+.2f}° tilt {tilt:+.2f}° model height {z:.0f} mm"


def check_hold(a, video):
    require(
        a.mode == "holding"
        and a.rest_pose
        and len(a.rest_pose) == 5
        and not a.active_command,
        "Need an idle, already powered hold",
    )
    require(-100 < age_ms(a) < 400, "Stale joints")
    require(
        not video.error and video.latest and 0 <= video.latest.age_ms < 380,
        "No fresh wrist video",
    )


class Submission:
    """Time dispatch, acknowledgement and the first measured change independently."""

    def __init__(self, live, issued, deadline, timer, jog, start):
        client = live.client
        self.arm = client.arm
        self.get_session = client.get_session
        self.state = client.state
        self.live = live
        self.issued = issued
        self.deadline = deadline
        self.timer = timer
        self.axis, self.sign = DIRECTIONS[jog.direction]
        self.start = start
        self.sent = self.accepted = self.first = None

    def observe(self, a):
        self.live.guard(a)
        if self.sent is None:
            self.live.same_hold(a)
            close_to(
                a, self.start, self.live.anchor.gripper_opening, tolerance_deg=0.45
            )
            self.initial = a.measured_joints[self.axis]
        elif self.first is None and self.displacement(a) >= 0.25:
            if sampled_after(a, self.sent_ns):
                self.first = time.monotonic() - self.issued
                if (timing := current()) is not None:
                    timing.row["first_change_ms"] = round(self.first * 1000, 1)
                print(f"First measured change ≥0.25° at {self.first:.3f}s", flush=True)

    def displacement(self, a):
        return self.sign * np.degrees(a.measured_joints[self.axis] - self.initial)

    async def start_compiled_job_execution(self, *args, **kwargs):
        require(self.sent is None, "Duplicate submission")
        self.live.valid()
        now = time.monotonic()
        require(now < self.deadline, "Expired before submission")
        self.timer.reschedule(None)
        self.live.stage = "running"
        self.sent = now - self.issued
        self.sent_ns = time.monotonic_ns()
        if (timing := current()) is not None:
            timing.dispatch()
        job = await self.live.client.start_compiled_job_execution(*args, **kwargs)
        self.accepted = time.monotonic() - self.issued
        print(
            f"SDK call {self.sent:.3f}s · RUA acknowledgement {self.accepted:.3f}s",
            flush=True,
        )
        return job


class Live:
    """One local operator confirms a short, fixed region. Each move uses fresh feedback."""

    def __init__(
        self, client, video, overhead=None, *, timing_path=None, checkpoint=None
    ):
        self.client = client
        self.video = video
        self.overhead = overhead
        self.timing_path = timing_path
        self.checkpoint = checkpoint
        self.anchor = None
        self.last = None
        self.expires = 0.0
        self.stream = None
        self.stage = "idle"

    def disarm(self):
        # Software permission only. Never change torque.
        self.anchor = self.last = self.stream = None
        self.expires = 0.0

    def warning(self):
        return (
            UNVERIFIED
            if self.checkpoint and pending_path(self.checkpoint).exists()
            else ""
        )

    async def resume(self):
        """Wait for read-only feedback on the existing client. Do not restore permission."""
        self.disarm()
        require(self.checkpoint is not None, "No checkpoint configured")
        try:
            pose = await reconnect(lambda: nullcontext(self.client), self.checkpoint)
        except Blocked as exc:
            raise RuntimeError(str(exc)) from None
        return f"LOCKED · {pose.line()} · {self.warning() or 'no motion requested'}"

    async def look(self):
        """Observation only. Never turn detector pixels into motion targets."""
        if self.overhead is None:
            return "UNAVAILABLE · overhead input was not selected at startup"
        from .overhead import detect

        seq, stamp, image = await self.overhead.next(timeout=0.5)
        prop, cup = await asyncio.to_thread(detect, image)
        age = time.monotonic() - stamp
        require(not self.overhead.error and 0 <= age <= 0.35, "Stale overhead view")

        def location(item, reason):
            if item is None:
                return reason
            x, y = item.center_px
            return f"({x:.0f}, {y:.0f}) px"

        return (
            f"OVERHEAD #{seq} · local age {age * 1000:.0f} ms · "
            f"prop {location(prop.prop, prop.reason)} · cup rim {location(cup.rim, cup.reason)} · "
            f"dark strips across lid {prop.dark_crossings} · image only"
        )

    async def status(self):
        async with asyncio.timeout(1.5):
            state, session = await asyncio.gather(
                self.client.state(), self.client.get_session()
            )
        a = check_state(state)
        frame = self.video.latest
        view = (
            "unavailable"
            if self.video.error or not frame
            else f"{frame.age_ms:.0f} ms local"
        )
        owner = session.phase.state if session else "none"
        remaining = max(0, self.expires - time.monotonic())
        warning = self.warning()
        return (
            f"LIVE {a.mode} · {pose(a.measured_joints)} · jaw {a.gripper_opening:.1%} · "
            f"joints {age_ms(a):.0f} ms · video {view} · session {owner} · permission {remaining:.0f}s"
            + (f" · {warning}" if warning else "")
        )

    async def confirm(self):
        self.disarm()
        async with self.video.pin() as stream, asyncio.timeout(5):
            a = await inventory(self.client)
            check_hold(a, stream)
            high(a.measured_joints, min_height=MIN_HEIGHT + 0.01)
            a = await still(
                self.client,
                stream,
                a,
                a.measured_joints,
                "holding",
                tolerance_deg=0.45,
                span=2.0,
            )
            check_session(await self.client.get_session())
            check_hold(a, stream)
            if self.checkpoint:
                # Only an explicit local ready can retire an earlier unresolved
                # marker after a new measurement. Resume alone keeps it.
                finish_attempt(self.checkpoint, Pose.capture(a))
            self.anchor = self.last = a
            self.stream = stream
            self.expires = time.monotonic() + WINDOW
        return f"READY {WINDOW}s · {pose(a.measured_joints)} · pan ±12° and tilt ±6° from here"

    def valid(self):
        require(
            self.anchor is not None and time.monotonic() < self.expires,
            "No current permission. Check the setup and type ready at the console",
        )
        require(self.video.stream is self.stream, "Wrist connection changed")

    def same_hold(self, a):
        self.valid()
        check_hold(a, self.stream)
        require(
            a.revision == self.anchor.revision and a.rest_pose == self.anchor.rest_pose,
            "Controller revision or saved pose changed",
        )
        close_to(
            a,
            self.last.measured_joints,
            self.anchor.gripper_opening,
            tolerance_deg=0.45,
        )

    def guard(self, a):
        envelope(a.measured_joints, self.anchor.measured_joints)
        high(a.measured_joints, min_height=MIN_HEIGHT)
        require(
            abs(a.gripper_opening - self.anchor.gripper_opening) < 0.02, "Jaw changed"
        )

    async def move(self, jog, issued):
        with measure("jog", issued, path=self.timing_path) as timing:
            timing.row.update(
                axis="pan" if DIRECTIONS[jog.direction][0] == 0 else "tilt",
                max_travel_deg=jog.degrees,
                speed_deg_s=5,
            )
            timing.deferred_dispatch = True
            self.valid()
            if self.checkpoint:
                begin_attempt(self.checkpoint)
            try:
                result = await self._move(jog, issued, timing)
            except BaseException:
                if self.checkpoint and timing.sent_ns is None:
                    finish_attempt(self.checkpoint)
                raise
            if self.checkpoint:
                finish_attempt(self.checkpoint, Pose.capture(self.last))
            return result

    async def _move(self, jog, issued, timing):
        """Expiry covers preparation only. An admitted job must still be monitored."""
        self.valid()
        deadline = min(self.expires, issued + MAX_WAIT)
        require(time.monotonic() < deadline, "Expired input")
        self.stage = "checking"
        async with self.video.pin() as stream, AsyncExitStack() as stack:
            async with asyncio.timeout(deadline - time.monotonic()) as timer:
                a = await inventory(self.client)
                self.same_hold(a)
                start = np.array(a.measured_joints)
                goal = jog.target(start, self.anchor.measured_joints)
                # Both checks are read-only. Join them before opening a recorded
                # session, then revalidate pose and ownership after joining.
                try:
                    async with asyncio.TaskGroup() as group:
                        plan = group.create_task(
                            joint_preview(self.client, start, goal, 5)
                        )
                        readings = group.create_task(
                            still(
                                self.client,
                                stream,
                                a,
                                start,
                                "holding",
                                tolerance_deg=0.45,
                            )
                        )
                except ExceptionGroup as errors:
                    raise errors.exceptions[0] from None
                artifact, seconds = plan.result()
                a = readings.result()
                self.same_hold(a)
                check_session(await self.client.get_session())
                session = await stack.enter_async_context(
                    self.client.session(client=CLIENT, record=True)
                )
                check_session(session, session.id)
                a = await ready(self.client, stream, session.id, a, enable=False)
                self.same_hold(a)
                close_to(a, start, self.anchor.gripper_opening, tolerance_deg=0.45)
                dispatch = Submission(self, issued, deadline, timer, jog, start)
                await run_one(
                    dispatch,
                    stream,
                    session.id,
                    a,
                    artifact,
                    seconds,
                    f"Silver Lane supervised empty high view {jog.direction} {jog.degrees} degrees",
                    guard=dispatch.observe,
                    tolerance_deg=1.5,
                )
            self.stage = "verifying"
            await asyncio.sleep(0.45)
            final = await still(
                self.client, stream, a, goal, "holding", tolerance_deg=1.0, timeout=3
            )
            dispatch.observe(final)
            actual = dispatch.displacement(final)
            require(
                actual > 0.15,
                "Completion without measured movement in the requested direction",
            )
            timing.verified(final, goal)
        check_session(await asyncio.wait_for(self.client.get_session(), 1.5))
        self.last = final
        first = f"{dispatch.first:.3f}s" if dispatch.first is not None else "unresolved"
        return (
            f"DONE {jog.direction} {actual:.2f}° measured / {jog.degrees}° requested · "
            f"{pose(final.measured_joints)} · SDK {dispatch.sent:.3f}s · ack {dispatch.accepted:.3f}s · "
            f"first change {first} · verified {timing.row['verified_ms'] / 1000:.3f}s · holding"
        )


class Demo:
    """Local geometry only. Does not load credentials or open an SDK connection."""

    stage = "idle"

    def __init__(self):
        self.q = np.radians(DEMO_DEG)
        self.anchor = self.q.copy()

    async def status(self):
        return "DEMO · " + pose(self.q)

    async def confirm(self):
        self.anchor = self.q.copy()
        return await self.status()

    def disarm(self):
        self.anchor = None

    async def move(self, jog, issued):
        require(self.anchor is not None, "Type ready to resume the demo")
        self.q = jog.target(self.q, self.anchor)
        return f"DEMO {jog.direction} {jog.degrees}° · {pose(self.q)} · geometry {(time.monotonic() - issued) * 1000:.1f} ms"
