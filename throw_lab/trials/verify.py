"""Independently match SDK plans, command records, plant samples and RUA traces."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from itertools import pairwise
from pathlib import Path
from statistics import median

import numpy as np
from hebbian_rua.client.contract.server_api import JobCompiled, JobRun

from .application import Swing
from .experiment import POLICIES, draws
from .jobs import check_plan, check_result, close, same_joints
from .plant import MIN_DWELL, OBSERVE_AFTER_SEPARATION
from .report import summarize


def require(condition, message):
    if not condition:
        raise ValueError(message)


def lines(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def raw_cycles(folder):
    stats = [
        json.loads(line)
        for line in (folder / "server.log").read_text().splitlines()
        if line.startswith('{"arm":')
    ]
    require(
        len(stats) == 1 and stats[0]["arm"] == "arm",
        "Missing controller shutdown statistics",
    )
    stats = stats[0]
    info = stats["trace"]
    require(
        not stats["tripped"] and not info["dropped"] and not info["error"],
        "Controller trip or trace loss",
    )
    cycles = []
    for segment in info["segments"]:
        with gzip.open(folder / (Path(segment).name + ".gz"), "rt") as stream:
            for line in stream:
                r = json.loads(line)
                require(not r["feedbackFault"], "Controller feedback fault")
                cycles.append(
                    (
                        r["cycle"],
                        int(r["capturedUnixNano"]),
                        r["command"],
                        r["positions"],
                    )
                )
    require(len(cycles) == info["written"] > 0, "Incomplete controller trace")
    require(
        all(b[0] == a[0] + 1 and b[1] > a[1] for a, b in pairwise(cycles)),
        "Nonconsecutive controller cycles",
    )
    return cycles, stats


def samples_by_shot(folder):
    groups = defaultdict(list)
    with gzip.open(folder / "plant.csv.gz", "rt", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        require(
            len(header) == 18 and header[2] == "t_s" and header[9] == "measured_0_rad",
            "Unknown plant schema",
        )
        for mode, attempt, *values in reader:
            groups[mode, int(attempt)].append(list(map(float, values)))
    return groups


def execution_evidence(samples, command, score, cycles, lookup):
    data = np.asarray(samples)
    require(
        len(samples) == score["controller_samples"]
        and data.shape == (len(samples), 16),
        "Incorrect plant sample count",
    )
    require(
        np.isfinite(data).all()
        and np.allclose(np.diff(data[:, 0]), 0.02, rtol=0, atol=1e-9),
        "Invalid plant values or period",
    )
    require(
        command.label == "continuous_move"
        and [c.label for c in command.checkpoints] == ["waypoint_0", "waypoint_1"],
        "Missing continuous waypoint or terminal checkpoint",
    )
    matches = []
    for point in command.checkpoints:
        error = np.abs(data[:, 7:12] - point.measured_joints).max(axis=1)
        require(error.min() < 1e-9, "Controller checkpoint missing from plant feedback")
        matches.append(int(error.argmin()))
    release, finish = matches
    require(
        release < finish and close(data[release, 0], score["open_waypoint_s"]),
        "Waypoint ordering mismatch",
    )
    # Use all five moving joints as the key, then check every command and measurement.
    anchor = lookup.get(tuple(data[release, 7:12]))
    require(anchor is not None and anchor >= release, "No matching controller cycle")
    start = anchor - release
    segment = cycles[start : start + len(samples)]
    require(len(segment) == len(samples), "Truncated RUA trace")
    require(
        int(command.accepted_unix_nano)
        <= segment[release][1]
        < segment[finish][1]
        <= int(command.phase.completion.finished_unix_nano),
        "Checkpoint lies outside the admitted command",
    )
    rua = np.array([r[2] + r[3] for r in segment])
    require(
        np.allclose(
            rua, np.column_stack((data[:, 1:6], data[:, 7:12])), atol=1e-9, rtol=0
        ),
        "Plant commands or positions differ from the RUA trace",
    )
    rising = np.flatnonzero(np.diff(data[:, 6]) > 1e-7)
    require(
        len(rising) > 0 and rising[0] + 1 == release + 1,
        "Jaw did not start on the cycle after the checkpoint",
    )
    require(
        close(data[rising[0] + 1, 0], score["open_command_s"]), "Opening time mismatch"
    )
    if score["separation_s"] is not None:
        require(
            score["open_command_s"] < score["separation_s"],
            "Capsule separated before the opening command",
        )
    return segment[release][0], segment[finish][0]


def validate_outcome(row, config):
    require(bool(row["hit"]) == (row["outcome"] == "hit"), "Hit and outcome disagree")
    if row["outcome"] in ("hit", "wall_miss", "miss"):
        require(
            bool(row["hit"]) == (row["dwell_s"] >= MIN_DWELL),
            "Dwell and containment score disagree",
        )
        require(
            row["separation_s"] is not None and row["rim_x_m"] is not None,
            "Missing measured flight",
        )
    if row["hit"]:
        offset = np.hypot(
            row["final_x_m"] - row["target_x_m"], row["final_y_m"] - row["target_y_m"]
        )
        require(
            offset + config["capsule_radius_m"] <= config["cup_inner_radius_m"] + 0.001
            and row["final_z_m"] + config["capsule_radius_m"] < config["cup_height_m"],
            "Credited capsule outside cup",
        )


def verify_seed(folder, config):
    rows = json.loads((folder / "trials.json").read_text())
    expected = [
        (mode, i)
        for mode in ("practice", *POLICIES)
        for i in range(1, config["attempts"] + 1)
    ]
    require(
        [(r["mode"], r["attempt"]) for r in rows] == expected,
        "Missing or reordered paired attempts",
    )
    seed = int(folder.name.removeprefix("seed-"))
    settings, practice, moved = draws(seed, config["scenario"], config["attempts"])
    cycles, stats = raw_cycles(folder)
    lookup = {tuple(r[3]): i for i, r in enumerate(cycles)}
    plant = samples_by_shot(folder)
    events = {}
    timings = defaultdict(list)
    for entry in lines(folder / "events.jsonl"):
        key = entry["mode"], entry["attempt"], entry["stage"], entry["event"]
        require(
            key not in events
            and entry["event"] not in ("interrupted", "inspection_failed"),
            "Interrupted or duplicate event",
        )
        events[key] = entry
        for metric in (
            "execution_s",
            "verification_s",
            "capture_s",
            "post_job_wait_s",
            "elapsed_s",
        ):
            if metric in entry:
                timings[f"{entry['stage']}_{entry['event']}_{metric}"].append(
                    entry[metric]
                )
    jobs = {}
    ids = set()
    for obj in lines(folder / "jobs.jsonl"):
        key = obj["mode"], obj["attempt"], obj["stage"]
        run = JobRun.model_validate(obj["job"])
        require(key not in jobs and run.id not in ids, "Duplicated job")
        ids.add(run.id)
        plan = JobCompiled.model_validate(events[*key, "compilation"]["plan"]).artifact
        submitted = events[*key, "submission"]
        accepted = events[*key, "accepted"]
        verified = events[*key, "verified"]
        require(
            accepted["job_id"] == verified["job_id"] == run.id
            and submitted["compilation_id"] == plan.compilation_id,
            "Mismatched job identity",
        )
        action = run.requested_steps[0].arms["arm"]
        check_plan(plan, "arm", action)
        rec = check_result(run, "arm", action, plan.compilation_id)
        require(
            verified["command_id"] == rec.command_id
            and int(verified["held_ns"]) > int(rec.phase.completion.finished_unix_nano),
            "Hold does not identify a fresh post-command sample",
        )
        jobs[key] = run
    scores = list(lines(folder / "scores.jsonl"))
    require(len(scores) == len(rows), "Incomplete score log")
    audit = []
    for row, score in zip(rows, scores, strict=True):
        mode, n = row["mode"], row["attempt"]
        key = mode, n
        require(
            (score["mode"], score["attempt"]) == key
            and score["outcome"] == row["outcome"],
            "Invalid score identity",
        )
        require(
            row["seed"] == seed
            and close(settings.mass, row["mass_kg"])
            and close(settings.friction, row["friction"])
            and close(settings.wrist_bias, row["wrist_bias_rad"])
            and close(settings.pan_bias, row["pan_bias_rad"])
            and close(settings.jaw_delay, row["jaw_delay_offset_s"]),
            "Setup changed within paired block",
        )
        variation = (practice if mode == "practice" else moved)[n - 1]
        require(
            close(row["grip_x_delta_m"], variation.grip_x)
            and close(row["grip_z_delta_m"], variation.grip_z)
            and close(row["jaw_jitter_s"], variation.lag),
            "Unpaired disturbances",
        )
        validate_outcome(row, config)
        for stage in ("prepare", "open", "close", "swing"):
            job = jobs.get((*key, stage))
            require(
                row[f"{stage}_job_id"] == (job.id if job else None),
                "Row and job record disagree",
            )
        require((*key, "prepare") in jobs, "Missing approach")
        if not row["grasp_confirmed"]:
            require(
                not row["swing_job_id"]
                and row["outcome"] == "failed_grasp"
                and key not in plant,
                "Swing issued without a verified grasp",
            )
            continue
        require(
            events[*key, "grasp", "observed"]["both_fingers"],
            "Absent independent grasp check",
        )
        swing = Swing(
            row["pan_rad"],
            row["wrist_rad"],
            row["speed_rad_s"],
            config["loading"] == "staged",
        )
        run = jobs[*key, "swing"]
        cmd = run.steps[0][0].record
        require(
            cmd.command_id == row["command_id"]
            and run.compilation_id == row["compilation_id"],
            "Wrong command identifier",
        )
        move = run.requested_steps[0].arms["arm"]
        require(
            same_joints(move.waypoints[0].at.joints, swing.joints())
            and close(move.waypoints[0].gripper_opening, swing.open_angle / 1.5),
            "Logged action differs from the release job",
        )
        start, end = execution_evidence(plant[key], cmd, row, cycles, lookup)
        if config.get("observe_after_separation_s") and row["separation_s"] is not None:
            require(
                plant[key][-1][0] + 0.0200001
                >= row["separation_s"] + OBSERVE_AFTER_SEPARATION,
                "Incomplete settling window",
            )
        audit.append(
            {
                "mode": mode,
                "attempt": n,
                "job": run.id,
                "checkpoint_cycle": start,
                "end_cycle": end,
                "samples": len(plant[key]),
            }
        )
    return rows, {
        "jobs": len(ids),
        "trace_cycles": len(cycles),
        "overruns": stats["overruns"],
        "swings": len(audit),
        "matched_samples": sum(a["samples"] for a in audit),
        "checkpoint_cycles": audit,
        "timings": timings,
    }


def verify_experiment(directory):
    config = json.loads((directory / "config.json").read_text())
    summary = json.loads((directory / "summary.json").read_text())
    require(
        config["engine"] == "rua"
        and config == summary["config"]
        and summary["simulation_only"],
        "Expected RUA simulation evidence",
    )
    require(
        config.get("observe_after_separation_s") == OBSERVE_AFTER_SEPARATION
        and config["minimum_dwell_s"] == MIN_DWELL,
        "Diagnostic or incompatible scoring protocol",
    )
    require(not (directory / "INVALID.md").exists(), "Excluded experiment")
    with (directory / "trials.csv").open(newline="") as stream:
        reported = list(csv.DictReader(stream))
    result = {
        "setups": 0,
        "jobs": 0,
        "trace_cycles": 0,
        "overruns": 0,
        "swings": 0,
        "matched_samples": 0,
    }
    timings = defaultdict(list)
    ids = set()
    index = 0
    for case in summary["cases"]:
        x, y = case["target_mm"]
        speed = case["speed_rad_s"]
        rows = []
        for seed in range(config["start_seed"], config["start_seed"] + config["seeds"]):
            folder = directory / "controller" / f"{x}-{y}-{speed}" / f"seed-{seed}"
            try:
                batch, proof = verify_seed(folder, config)
            except (ValueError, RuntimeError, OSError, KeyError, IndexError) as exc:
                raise ValueError(f"{folder}: {exc}") from exc
            for item in batch:
                require(
                    item["case_x_mm"] == x
                    and item["case_y_mm"] == y
                    and item["speed_rad_s"] == speed,
                    "Wrong case",
                )
                require(
                    index < len(reported)
                    and reported[index]
                    == {k: "" if v is None else str(v) for k, v in item.items()},
                    "CSV row differs from evidence",
                )
                index += 1
            rows.extend(batch)
            result["setups"] += 1
            for k in ("jobs", "trace_cycles", "overruns", "swings", "matched_samples"):
                result[k] += proof[k]
            for k, v in proof["timings"].items():
                timings[k].extend(v)
            for item in proof["checkpoint_cycles"]:
                require(
                    item["job"] not in ids, "Swing job reused between paired setups"
                )
                ids.add(item["job"])
        for key, values in summarize(rows).items():
            require(
                case[key] == values,
                "Reported results differ from the complete paired rows",
            )
    require(
        index
        == len(reported)
        == config["seeds"]
        * len(config["targets_mm"])
        * len(config["speeds_rad_s"])
        * config["attempts"]
        * 5,
        "Missing or extra attempts",
    )
    result["attempts"] = index
    result["median_seconds"] = {k: median(v) for k, v in timings.items()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        result = verify_experiment(args.directory)
        text = json.dumps(result, indent=2, allow_nan=False)
        if args.output:
            with args.output.open("x") as stream:
                print(text, file=stream)
        print(text)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
