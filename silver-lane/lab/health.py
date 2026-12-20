"""Passive bench diagnostics. Report what is observed without operating hardware."""

import time
from dataclasses import dataclass

from cup_tracker.safety import age_ms


@dataclass(frozen=True)
class Reading:
    arrived: float
    state: str
    joint_ms: float | None
    frames: int
    wrist_ms: float | None
    usb_ms: float | None
    tool_mm: float | None
    sample_ns: int | None

    @classmethod
    def capture(cls, a, wrist, overhead=None):
        # Joint timestamps are server wall time. Both videos report local delivery.
        now = time.monotonic()
        frame = wrist.latest
        video_age = frame.age_ms if frame and not wrist.error else None
        top_age = (
            1000 * (now - overhead.stamp)
            if overhead and not overhead.error and overhead.image is not None
            else None
        )
        age = age_ms(a) if a is not None and a.sampled_unix_nano else None
        if a is None:
            label = "unavailable"
        elif (
            a.fault
            or a.active_trip
            or a.recovery_issue
            or a.interlocks
            or a.mode == "faulted"
        ):
            label = "faulted"
        elif age is None:
            label = "no feedback"
        elif not -100 < age < 400:
            label = "stale"
        else:
            label = a.mode
        valid = label in ("disabled", "holding", "moving") and a.tool is not None
        return cls(
            now,
            label,
            age,
            wrist.count,
            video_age,
            top_age,
            1000 * a.tool.position[2] if valid else None,
            int(a.sampled_unix_nano.root) if age is not None else None,
        )


def continuous(readings):
    """Longest span of advancing, fresh feedback in one stationary mode, in seconds."""
    first = last = mode = None
    best = 0.0
    for row in readings:
        stamp = row.sample_ns
        if row.state not in ("holding", "disabled") or stamp is None:
            first = last = mode = None
            continue
        if mode != row.state or not 0 <= stamp - last <= 550_000_000:
            first = stamp
        mode, last = row.state, stamp
        best = max(best, (last - first) / 1e9)
    return best


class Changes:
    """Compare fresh observations across a gap, retaining the last known good pose."""

    def __init__(self):
        self.last = None
        self.previous_state = None
        self.uncertain = False

    def observe(self, row):
        events = []
        if row.state in ("faulted", "unavailable", "no feedback", "stale"):
            if not self.uncertain or (
                row.state == "faulted" and self.previous_state != "faulted"
            ):
                events.append(f"{row.state} · torque unknown")
            self.uncertain = True
        else:
            if self.last is None or row.state != self.last.state or self.uncertain:
                msg = f"observed {row.state}"
                if (
                    self.last
                    and self.last.tool_mm is not None
                    and row.tool_mm is not None
                ):
                    msg += f" · tool Δz {row.tool_mm - self.last.tool_mm:+.1f} mm"
                events.append(msg)
            self.uncertain = False
            self.last = row
        self.previous_state = row.state
        return events
