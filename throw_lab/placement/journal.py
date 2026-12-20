"""One append-only directory per placement. No telemetry leaves the workstation."""

import json
import os
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np


def save(path: Path, value):
    with path.open("x") as stream:
        print(json.dumps(value, indent=2, allow_nan=False), file=stream)


class Journal:
    def __init__(self, path: Path, *, progress=None):
        path.mkdir(parents=True, exist_ok=False, mode=0o700)
        self.progress = progress
        self.path = path
        self.start = time.monotonic()
        self.counts = Counter()
        self.seconds = Counter(
            dict.fromkeys(
                (
                    "capture",
                    "inference",
                    "execution",
                    "settling",
                    "verification",
                    "planning",
                    "compilation",
                ),
                0.0,
            )
        )
        self.models = []
        self.hold_ns = 0
        self.last_id = None
        self.last_job_id = None
        self.interrupted = False

    def append(self, file, fields, *, sync=False):
        record = {
            "unix_ns": time.time_ns(),
            "elapsed_s": time.monotonic() - self.start,
            **fields,
        }
        with (self.path / file).open("a") as stream:
            print(json.dumps(record, allow_nan=False), file=stream)
            if sync:
                stream.flush()
                os.fsync(stream.fileno())

    def event(self, stage, kind, **fields):
        self.counts[kind] += 1
        if kind == "accepted":
            self.last_job_id = fields["job_id"]
        if kind == "verified":
            self.seconds["execution"] += fields["execution_s"]
            self.seconds["settling"] += fields["verification_s"]
            self.hold_ns = int(fields["held_ns"])
            self.last_id = fields["command_id"]
        if kind == "wait_interrupted":
            self.interrupted = True
        if kind == "compilation":
            self.seconds["compilation"] += fields["elapsed_s"]
        if kind == "advice" and fields["actual_model"]:
            self.models.append(fields["actual_model"])
        if "elapsed_s" in fields:
            fields["duration_s"] = fields.pop("elapsed_s")
        self.append(
            "events.jsonl",
            dict(stage=stage, event=kind, **fields),
            sync=kind
            in (
                "submission",
                "accepted",
                "verified",
                "result",
                "power_request",
                "power_outcome",
                "feedback_gap",
                "feedback_reconciled",
                "feedback_unresolved",
                "wait_interrupted",
                "session_refused",
            ),
        )
        if self.progress:
            self.progress(stage, kind, fields)

    def record(self, stage, run):
        self.append(
            "jobs.jsonl",
            {"stage": stage, "job": run.model_dump(mode="json")},
            sync=True,
        )
        if not run.steps or not run.steps[0]:
            return
        record = run.steps[0][0].record
        phase = record.phase
        achieved = getattr(phase, "achieved", None)
        self.event(
            stage,
            "controller",
            job_id=run.id,
            command_id=record.command_id,
            admitted=record.command.model_dump(mode="json"),
            achieved=achieved.model_dump(mode="json") if achieved else None,
            status=phase.kind,
        )

    def image(self, stage, frame):
        filename = f"{self.counts['capture']:03d}-{stage}.npz"
        with (self.path / filename).open("xb") as stream:
            np.savez_compressed(stream, **frame.images)
        self.event(stage, "capture", stamp_ns=frame.stamp_ns, file=filename)
        return filename

    @contextmanager
    def timed(self, stage, category):
        start = time.monotonic()
        try:
            yield
        finally:
            dt = time.monotonic() - start
            self.seconds[category] += dt
            self.event(stage, "timing", category=category, duration_s=dt)

    def finish(self, **fields):
        result = {
            **fields,
            "jobs": self.counts["accepted"],
            "verified_jobs": self.counts["verified"],
            "retries": 0,
            "feedback_interruptions": self.counts["feedback_gap"]
            + self.counts["wait_interrupted"]
            - self.counts["wait_reconciled"],
            "feedback_recoveries": self.counts["feedback_reconciled"],
            "interrupted_job_waits": self.counts["wait_interrupted"],
            "session_refusals": self.counts["session_refused"],
            "plate_waits": self.counts["waiting_for_pill"],
            "captures": self.counts["capture"],
            "reviews": self.counts["advice"],
            "runtime_models": self.models,
            "timing_s": {**self.seconds, "overall": time.monotonic() - self.start},
        }
        self.event("finish", "result", **result)
        save(self.path / "result.json", result)
        return result
