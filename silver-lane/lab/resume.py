"""Reconnect observation only. No session, camera, actuator or command queue.

./resume             show the last checkpoint offline
./resume --history   review saved pickup evidence offline
./resume --wait      wait for fresh, stationary readings and exit
"""

import argparse
import asyncio
import json
import math
import os
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from silver_lane import INVENTORY, ARM_ID, ROBOT, ROLE

HOME = Path(__file__).resolve().parents[1] / ".rua-tools" / "jog"
CHECKPOINT = HOME / "last-observation.json"
UNVERIFIED = "Previous jog unverified · inspect the arm and job history before ready · never replay"


class Blocked(RuntimeError):
    """Human intervention required. Never retry an identity or ownership problem."""


class Lost(ConnectionError):
    """Local description of a read-only failure. Contains no SDK payloads."""


@dataclass(frozen=True)
class Pose:
    sample_ns: int
    mode: str
    revision: int
    joints_deg: tuple[float, ...]
    jaw: float
    height_mm: float

    @classmethod
    def capture(cls, arm):
        return cls(
            int(arm.sampled_unix_nano.root),
            arm.mode,
            arm.revision,
            tuple(math.degrees(q) for q in arm.measured_joints),
            float(arm.gripper_opening),
            float(arm.tool.position[2]) * 1000,
        )

    def delta(self, prior):
        return max(
            abs(a - b) for a, b in zip(self.joints_deg, prior.joints_deg, strict=True)
        )

    def line(self, prior=None):
        stamp = time.strftime("%d %b %H:%M:%S", time.localtime(self.sample_ns / 1e9))
        text = f"{stamp} · {self.mode} · tool {self.height_mm:.1f} mm · jaw {self.jaw:.1%} · revision {self.revision}"
        if prior:
            height_change = round(self.height_mm - prior.height_mm, 1) or 0.0
            text += (
                f" · was {prior.mode} · max joint change {self.delta(prior):.2f}°"
                f" · height change {height_change:+.1f} mm"
            )
        return text


def load_pose(path=CHECKPOINT):
    try:
        row = json.loads(path.read_text())
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        raise Blocked("Cannot read the saved observation") from None
    try:
        if row["robot"] != ROBOT or row["arm"] != ARM_ID or row["role"] != ROLE:
            raise Blocked("Saved observation belongs to a different assignment")
        pose = Pose(**row["pose"])
        if (
            pose.mode not in ("disabled", "holding")
            or type(pose.revision) is not int
            or type(pose.sample_ns) is not int
            or not 0 < pose.sample_ns < 10**19
            or len(pose.joints_deg) != 5
            or not 0 <= pose.jaw <= 1
            or not all(math.isfinite(x) for x in (*pose.joints_deg, pose.height_mm))
        ):
            raise ValueError
        return pose
    except (KeyError, TypeError, ValueError, OverflowError):
        raise Blocked("Invalid saved observation") from None


def atomic_json(data, path):
    fd, temp = tempfile.mkstemp(prefix=".observation-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as out:
            json.dump(data, out, allow_nan=False)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def save_pose(pose, path=CHECKPOINT):
    # A checkpoint is evidence only. No goals, commands, permissions or credentials.
    atomic_json(
        {"robot": ROBOT, "arm": ARM_ID, "role": ROLE, "pose": asdict(pose)}, path
    )


def pending_path(path):
    return path.with_name("unverified-jog.json")


def begin_attempt(path):
    # Write before the preflight so slow storage cannot stale the last pose check.
    marker = pending_path(path)
    if marker.exists():
        raise Blocked(UNVERIFIED)
    atomic_json({"entered_unix_ms": time.time_ns() // 1_000_000}, marker)


def finish_attempt(path, pose=None):
    if pose is not None:
        save_pose(pose, path)
    pending_path(path).unlink(missing_ok=True)


async def _entry(client):
    from cup_tracker.feed import WORKSPACE

    robots = await asyncio.wait_for(client.list_robots(), 4)
    rows = [r for r in robots if r.id == ROBOT and r.workspace_id == WORKSPACE]
    if len(rows) != 1 or len(rows[0].arms) != 1:
        raise Blocked("Check the robot assignment")
    robot = rows[0]
    entry = robot.arms[0]
    if (entry.id, entry.role, entry.name) != (ARM_ID, ROLE, INVENTORY):
        raise Blocked("Arm assignment changed")
    if robot.reservation != "available" or robot.readiness == "busy":
        raise Blocked("Arm is already in use")
    if robot.readiness == "blocked":
        raise Blocked("Controller blocked. Check the fault and interlocks locally")
    if robot.readiness not in ("ready", "disabled") or not entry.feedback_fresh:
        raise Lost("Controller offline or no fresh feedback")
    if entry.mode == "moving":
        raise Blocked("Active movement detected. Check the command owner")
    if entry.mode == "faulted":
        raise Blocked("Controller fault. Check locally")
    if entry.mode not in ("holding", "disabled"):
        raise Lost("No stationary motor mode")
    return entry


async def identity(client):
    entry = await _entry(client)
    session = await asyncio.wait_for(client.get_session(), 3)
    if session is not None and session.phase.state != "ended":
        raise Blocked("Another session is active")
    return entry.mode


def read_pose(state):
    from cup_tracker.feed import JOINTS, SERIAL
    from lab.feedback import check_state

    if (
        state.robot != SERIAL
        or state.joint_names != JOINTS
        or len(state.arms) != 1
        or state.arms[0].arm != ROLE
    ):
        raise Blocked("Arm identity changed")
    arm = state.arms[0]
    if arm.active_trip or arm.interlocks or arm.recovery_issue:
        raise Blocked("Arm interlock or recovery issue. Check locally")
    if arm.active_command or arm.mode == "moving":
        raise Blocked("Active movement detected. Check the command owner")
    if arm.fault or arm.mode == "faulted":
        if str(arm.fault).startswith("No feedback from the arm yet"):
            return None
        raise Blocked("Controller fault. Check locally")
    if arm.mode not in ("disabled", "holding") or not arm.sampled_unix_nano:
        return None
    try:
        return Pose.capture(check_state(state))
    except (ValueError, RuntimeError, TypeError, AttributeError):
        raise Blocked("Unexpected arm configuration or readings") from None


class Stable:
    """Track the current uninterrupted interval, never the best earlier interval."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.first = self.last = None
        self.samples = 0

    def accept(self, pose, now_ns):
        return self.accept_age(pose, now_ns - pose.sample_ns if pose else None)

    def accept_age(self, pose, age_ns):
        if pose is None or age_ns is None or not -100_000_000 < age_ns < 400_000_000:
            self.reset()
            return False
        if self.last and (
            not 0 <= pose.sample_ns - self.last.sample_ns <= 550_000_000
            or pose.mode != self.first.mode
            or pose.revision != self.first.revision
            or pose.delta(self.first) > 0.45
            or abs(pose.jaw - self.first.jaw) >= 0.02
        ):
            self.reset()
        if self.last and pose.sample_ns == self.last.sample_ns:
            return False
        self.first = self.first or pose
        self.last = pose
        self.samples += 1
        return (
            self.samples >= 3 and pose.sample_ns - self.first.sample_ns >= 2_000_000_000
        )


async def _read_timed(client, mode, now):
    """Read-only. Budget both round trips against the server's feedback age.

    The Mac and Pi clocks can differ. Query inventory first, then request a new
    observation. Keep the original sample clock for progression and stability.
    Older clients without an inventory age still require a valid local age.
    """
    start = time.monotonic_ns()
    entry = await _entry(client)
    if entry.mode != mode:
        raise Lost("Inventory changed")
    read = getattr(client, "uncached_state", client.state)
    pose = read_pose(await asyncio.wait_for(read(), 2))
    if not pose or pose.mode != mode:
        raise Lost("Feedback missing or mode changed")
    local_ns = now() - pose.sample_ns
    server_ms = getattr(entry, "feedback_age_ms", None)
    if server_ms is None:
        return pose, local_ns
    if type(server_ms) is not int or server_ms < 0:
        raise Lost("Invalid feedback age")
    bound = server_ms * 1_000_000 + (time.monotonic_ns() - start)
    return pose, max(local_ns, bound)


async def wait_stable(client, *, notify=print, sleep=asyncio.sleep, now=time.time_ns):
    """Borrow the current observer. Always recheck the assignment and final sample."""
    stable = Stable()
    mode = await identity(client)
    notify("Reading joints · waiting for two stable seconds")
    failures = 0
    while True:
        pose, age_ns = await _read_timed(client, mode, now)
        age_ms = age_ns / 1e6
        problem = None
        if age_ms <= -100:
            problem = "Sample timestamp ahead of Mac clock"
        elif age_ms >= 400:
            problem = "Old joint sample"
        elif stable.last and pose.sample_ns <= stable.last.sample_ns:
            problem = "Joint timestamp not advancing"
        if problem:
            failures += 1
            if failures == 1:
                notify(f"{problem} · age {age_ms:+.0f} ms")
            if failures >= 4:
                raise Lost(problem)
        else:
            failures = 0
        if stable.accept_age(pose, age_ns):
            if await identity(client) != mode:
                raise Lost("Inventory changed")
            # The shared client can return the same observation for 100 ms.
            await sleep(0.12)
            final, final_age = await _read_timed(client, mode, now)
            if stable.accept_age(final, final_age):
                return final
        await sleep(0.16)


async def reconnect(
    factory, path=CHECKPOINT, *, notify=print, pause=asyncio.sleep, now=time.time_ns
):
    """Only observation may be retried. Close each client before opening the next."""
    prior = load_pose(path)
    delay = 0.5
    previous = None

    def change(line):
        nonlocal previous
        if line != previous:
            notify(line)
            previous = line

    while True:
        try:
            async with factory() as client:
                pose = await wait_stable(client, notify=change, sleep=pause, now=now)
        except Blocked:
            raise
        except (OSError, RuntimeError) as exc:
            if str(exc) == "Observation identity mismatch":
                raise Blocked("Arm identity changed") from None
            detail = str(exc) if isinstance(exc, Lost) else type(exc).__name__
            change(f"Waiting · {detail} · reconnecting read-only")
            await pause(delay)
            delay = min(4.0, 2 * delay)
            continue
        save_pose(pose, path)
        action = (
            "motors off, operator handoff needed"
            if pose.mode == "disabled"
            else "check hold and clearance locally"
        )
        change(f"OBSERVED · {pose.line(prior)} · {action} · no command sent")
        return pose


def main():
    from .pickup_log import EVIDENCE, GOALS, handoff

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--wait", action="store_true", help="Wait read-only for stationary feedback"
    )
    action.add_argument(
        "--goal", choices=(*GOALS, "clear"), help="Start a new offline goal or clear it"
    )
    action.add_argument(
        "--observed", choices=EVIDENCE, help="Record a visual outcome offline"
    )
    action.add_argument(
        "--history", action="store_true", help="Show all saved pickup results offline"
    )
    action.add_argument(
        "--review",
        nargs="?",
        const="latest",
        metavar="seekN",
        help="Compare saved joint and camera samples offline",
    )
    parser.add_argument(
        "--trials", type=Path, help="Folder of saved seek records for a new goal"
    )
    args = parser.parse_args()
    if args.trials and args.goal not in GOALS:
        parser.error("--trials requires --goal pickup or --goal placement")
    try:
        if pending_path(CHECKPOINT).exists():
            print(UNVERIFIED)
        if not args.wait:
            try:
                for line in handoff(
                    HOME / "pickup.json",
                    goal=args.goal,
                    trials=args.trials,
                    observed=args.observed,
                    history=args.history,
                    review=args.review,
                ):
                    print(line)
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                OverflowError,
                IndexError,
            ):
                raise SystemExit(
                    "Cannot read or update the offline pickup record. Check the goal and folder."
                ) from None
        prior = load_pose()
        if prior:
            print(
                f"Pose checkpoint · {prior.line()} · current torque unknown"
                if not args.wait
                else f"SAVED · {prior.line()} · current torque unknown"
            )
        elif not args.wait:
            print("No saved observation. No connection opened.")
        if not args.wait:
            return
        from silver_lane import API, read_token

        from .jog_console import owner
        from .telemetry import BenchClient

        with owner(True):
            token = read_token()
            asyncio.run(
                reconnect(lambda: BenchClient(API, robot=ROBOT, bearer_token=token))
            )
    except KeyboardInterrupt:
        raise SystemExit("Observation closed. No commands issued.") from None
    except (Blocked, RuntimeError) as exc:
        raise SystemExit(f"BLOCKED · {exc}") from None
    except Exception as exc:  # noqa: BLE001 - do not echo SDK or credential payloads
        raise SystemExit(f"BLOCKED · {type(exc).__name__}") from None


if __name__ == "__main__":
    main()
