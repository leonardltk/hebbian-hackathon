"""Offline handoff for the pill experiment. Never imports an SDK or issues commands."""

import json
import math
import os
import re
import time
from pathlib import Path

from silver_lane import ARM_ID, ROBOT, ROLE

GOALS = {
    "pickup": "Pick up the pill · see it lift clear of the lid and stay in the jaws",
    "placement": "Place the pill · see it inside the burgundy cup and the jaws empty",
}
EVIDENCE = {
    "missed": "Grasp missed",
    "lifted": "Pill visibly lifted and retained",
    "lost": "Pill slipped from the jaws",
    "placed": "Pill inside burgundy cup and jaws empty",
}
ASSIGNMENT = [ROBOT, ARM_ID, ROLE]
TRIAL_NAME = re.compile(r"seek([0-9]{1,6})(fresh)?\.(once|json)")


def _stamp(ns):
    return time.strftime("%d %b %H:%M:%S", time.localtime(ns / 1e9))


def _directory(path):
    folder = Path(path).resolve(strict=True)
    if not folder.is_dir() or folder.stat().st_uid != os.getuid():
        raise ValueError("Choose your own folder of saved observations")
    return folder


def _endpoint(path):
    """Read one saved holding sample following a completed move."""
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 131072:
        raise ValueError
    a = json.loads(path.read_bytes())
    record = a["last_command"]
    phase = record["phase"]
    command = record["command"]
    sample = int(a["sampled_unix_nano"])
    finish = int(phase["completion"]["finished_unix_nano"])
    if not (
        a["arm"] == ROLE
        and a["mode"] == "holding"
        and not a["active_command"]
        and not any(
            a[k] for k in ("active_trip", "fault", "interlocks", "recovery_issue")
        )
        and command["kind"] == "move"
        and phase["kind"] == "finished"
        and phase["completion"]["outcome"] == "completed"
        and 0 < int(record["accepted_unix_nano"]) <= finish <= sample < 10**19
    ):
        raise ValueError
    xyz = a["tool"]["position"]
    measured, target = a["measured_joints"], command["destination_joints"]
    if not (
        len(xyz) == 3
        and len(measured) == len(target) == 5
        and all(
            type(v) in (int, float) and math.isfinite(v)
            for v in (*xyz, *measured, *target)
        )
    ):
        raise ValueError
    error = max(abs(math.degrees(x - y)) for x, y in zip(measured, target, strict=True))
    return sample, tuple(1000 * v for v in xyz), error


def _trials(folder, history):
    # A .once marker can precede submission. It says nothing about the outcome.
    names = {}
    for path in _directory(folder).iterdir():
        match = TRIAL_NAME.fullmatch(path.name)
        if match:
            names[path.stem] = int(match[1]), bool(match[2])
    if not names:
        return ["No saved seek records in the selected folder."]
    rows = []
    missing = []
    previous = None
    for name in sorted(names, key=names.get):
        index, suffix = names[name]
        try:
            stamp, pos, error = _endpoint(Path(folder) / (name + ".json"))
        except (OSError, TypeError, ValueError, KeyError, OverflowError):
            missing.append(name)
            rows.append(f"{name} · no completed move sample on file")
            previous = None
            continue
        summary = f"Sample {name} · {_stamp(stamp)} · tool height {pos[2]:.1f} mm · max joint error {error:.2f}°"
        if previous and not suffix:
            last, then, prior = previous
            if index == last + 1 and stamp > then:
                delta = [v - p for v, p in zip(pos, prior, strict=True)]
                summary += (
                    f" · change from seek{last} (forward, left, up) "
                    + ", ".join(f"{v:+.1f}" for v in delta)
                    + " mm"
                )
        rows.append(summary)
        previous = None if suffix else (index, stamp, pos)
    if history:
        return rows
    if missing:
        return rows[-1:] + [
            "Missing move samples · "
            + ", ".join(missing)
            + " · markers alone do not prove submission"
        ]
    return rows[-1:]


def handoff(path, *, goal=None, trials=None, observed=None, history=False, review=None):
    """Only explicit user observations can record an outcome. Pose files never do."""
    from .resume import atomic_json

    if goal == "clear":
        path.unlink(missing_ok=True)
        return ["Cleared the offline goal. Pose and job records unchanged."]
    if path.exists():
        data = json.loads(path.read_bytes())
    elif goal:
        data = {"assignment": ASSIGNMENT, "goal": goal, "observations": []}
    elif history or observed or review:
        raise ValueError("No goal saved. Select pickup or placement first.")
    else:
        return []
    if data["assignment"] != ASSIGNMENT or data["goal"] not in GOALS:
        raise ValueError("Check saved goal and assignment")
    if trials:
        folder = str(_directory(trials))
        if data.get("trials", folder) != folder:
            raise ValueError("Clear the previous goal before changing experiments")
        data["trials"] = folder
    if goal:
        data["goal"] = goal
    events = data["observations"]
    if observed:
        events.append([time.time_ns(), observed])
    if goal or observed:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        atomic_json(data, path)
    result = events[-1][1] if events else None
    achieved = result == {"pickup": "lifted", "placement": "placed"}[data["goal"]]
    state = "SUCCESS RECORDED" if achieved else "OPEN"
    lines = [f"{state} · {GOALS[data['goal']]}"]
    for stamp, key in events if history else events[-1:]:
        lines.append(f"Reported · {_stamp(stamp)} · {EVIDENCE[key]}")
    if data.get("trials"):
        try:
            lines.extend(_trials(data["trials"], history))
        except (OSError, ValueError):
            lines.append("Saved trial folder unavailable. Goal retained.")
    if review:
        from .pickup_review import review_trial

        if not data.get("trials"):
            raise ValueError(
                "Select the saved experiment with --goal and --trials first"
            )
        lines.extend(review_trial(_directory(data["trials"]), review))
    lines.append(
        "History only · verify the current scene and any uncertain submission · never replay"
    )
    return lines
