"""Timing only. No transport, camera, command or controller dependencies.

Durations are monotonic milliseconds measured on the Mac. Never subtract a
controller wall clock from a Mac time to infer a network delay.
"""

import json
import math
import os
import stat
import time
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

LOG = Path(__file__).resolve().parents[1] / ".rua-tools" / "jog" / "timing.jsonl"
_current = ContextVar("motion_timing", default=None)


class Timing:
    def __init__(self, kind, entered):
        self.entered = entered
        self.row = {
            "kind": kind,
            "entered_unix_ms": round(
                (time.time() - (time.monotonic() - entered)) * 1000
            ),
        }
        self.sent_ns = None
        self.deferred_dispatch = False

    def mark(self, name):
        self.row.setdefault(
            name + "_ms", round((time.monotonic() - self.entered) * 1000, 1)
        )

    def dispatch(self):
        self.sent_ns = time.monotonic_ns()
        self.mark("sdk")

    def observe(self, displacement, stamp):
        # Jog checks its signed axis against the last pre-dispatch reading.
        # Only survey uses the generic projected progress along the path.
        if (
            not self.deferred_dispatch
            and self.sent_ns
            and stamp > self.sent_ns
            and displacement >= 0.25
        ):
            self.mark("first_change")

    def complete(self, record):
        self.mark("job_complete")
        try:
            start = int(record["accepted_unix_nano"])
            end = int(record["phase"]["completion"]["finished_unix_nano"])
            if 0 < start <= end:
                self.row["controller_accepted_unix_ns"] = str(start)
                self.row["controller_duration_ms"] = round((end - start) / 1e6, 1)
        except (KeyError, TypeError, ValueError, OverflowError):
            pass

    def verified(self, arm, goal):
        self.mark("verified")
        try:
            error = max(
                abs(math.degrees(x - y))
                for x, y in zip(arm.measured_joints, goal, strict=True)
            )
            self.row["max_error_deg"] = round(error, 3)
            self.row["final_sample_unix_ns"] = str(int(arm.sampled_unix_nano.root))
        except (ValueError, AttributeError, TypeError, OverflowError):
            pass

    def finish(self, failed):
        self.mark("returned")
        if not failed and "verified_ms" in self.row:
            outcome = "verified"
        elif "sdk_ms" not in self.row:
            outcome = "blocked_before_submit"
        elif "ack_ms" not in self.row:
            outcome = "ack_unknown"
        else:
            outcome = "incomplete"
        self.row["outcome"] = outcome


def current():
    return _current.get()


def _append(path, row):
    # Only after the operation. Avoid identifiers, raw commands, images and exceptions.
    data = (json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode()
    fd = os.open(
        path,
        os.O_APPEND | os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK,
        0o600,
    )
    try:
        meta = os.fstat(fd)
        if (
            not stat.S_ISREG(meta.st_mode)
            or meta.st_uid != os.getuid()
            or meta.st_nlink != 1
            or meta.st_mode & 0o077
        ):
            raise OSError("Unsafe timing file")
        if os.write(fd, data) != len(data):
            raise OSError("Incomplete timing record")
    finally:
        os.close(fd)


@contextmanager
def measure(kind, entered, *, path=None):
    """Capture one command and its child tasks. Never swallow a motion error."""
    trace = Timing(kind, entered)
    token = _current.set(trace)
    failed = True
    try:
        yield trace
        failed = False
    finally:
        _current.reset(token)
        trace.finish(failed)
        if path is not None:
            try:
                _append(path, trace.row)
                print("Motion timing", json.dumps(trace.row), flush=True)
            except (OSError, ValueError, TypeError):
                try:
                    print("Motion timing unavailable", flush=True)
                except (OSError, ValueError):
                    pass
