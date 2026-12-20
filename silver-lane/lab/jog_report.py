"""Offline local analysis of completed command traces. Never import the robot SDK."""

import json
import math
from collections import Counter, defaultdict
from statistics import median, quantiles

OUTCOMES = ("verified", "blocked_before_submit", "ack_unknown", "incomplete")
STAGES = (
    ("Entry → SDK", "sdk_ms", None),
    ("Entry → acknowledgement", "ack_ms", None),
    ("Entry → first change", "first_change_ms", None),
    ("Entry → job confirmed", "job_complete_ms", None),
    ("Entry → verified target", "verified_ms", None),
    ("Entry → result", "returned_ms", None),
    ("SDK → acknowledgement", "ack_ms", "sdk_ms"),
    ("Ack → job confirmed", "job_complete_ms", "ack_ms"),
    ("Job confirmed → target", "verified_ms", "job_complete_ms"),
    ("Target → result", "returned_ms", "verified_ms"),
    ("Controller duration", "controller_duration_ms", None),
)


def numeric(value):
    return type(value) in (int, float) and 0 <= value < math.inf


def group(row):
    if not isinstance(row, dict) or row.get("outcome") not in OUTCOMES:
        raise ValueError
    kind, axis = row.get("kind"), row.get("axis", "")
    if kind not in ("jog", "survey", "enable-view") or axis not in ("", "pan", "tilt"):
        raise ValueError
    label = f"{kind} {axis}".strip()
    distance, speed = row.get("max_travel_deg"), row.get("speed_deg_s")
    if numeric(distance) and numeric(speed):
        label += f" · max {distance:g}° at {speed:g}°/s"
    if row["outcome"] == "verified":
        previous = 0
        for name in (
            "sdk_ms",
            "ack_ms",
            "job_complete_ms",
            "verified_ms",
            "returned_ms",
        ):
            if not numeric(row.get(name)) or row[name] < previous:
                raise ValueError
            previous = row[name]
    return label


def report(path):
    """Compute per-run differences before taking percentiles. Never fill missing data."""
    groups = defaultdict(list)
    skipped = 0
    try:
        with path.open("rb") as source:
            for line in source:
                try:
                    row = json.loads(line)
                    groups[group(row)].append(row)
                except (ValueError, OverflowError):
                    skipped += 1
    except FileNotFoundError:
        return "No recorded timings yet."
    except OSError:
        return "Cannot read the local timing log."

    lines = []
    if skipped:
        lines.append(f"Skipped {skipped} invalid or unfinished records.")
    for key, rows in groups.items():
        counts = Counter(row["outcome"] for row in rows)
        lines.append(key)
        lines.append(" · ".join(f"{name} {counts[name]}" for name in OUTCOMES))
        verified = [r for r in rows if r["outcome"] == "verified"]
        if not verified:
            continue
        lines.append(
            f"{'Verified runs (seconds)':<27} {'n':>4} {'median':>8} {'p95':>8}"
        )
        for label, end, start in STAGES:
            values = [
                (r[end] - (r[start] if start else 0)) / 1000
                for r in verified
                if numeric(r.get(end))
            ]
            if not values:
                continue
            # A single sample is a measurement, not a distribution.
            p95 = "–"
            if len(values) > 1:
                p95 = f"{quantiles(values, n=100, method='inclusive')[94]:.3f}"
            lines.append(
                f"{label:<27} {len(values):>4} {median(values):>8.3f} {p95:>8}"
            )
    return "\n".join(lines) or "No recorded timings yet."
