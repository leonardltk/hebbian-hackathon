"""Verify the private RUA first-throw evidence and export paired metrics."""

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter
from itertools import pairwise
from pathlib import Path
from statistics import mean, median

import mujoco as mj
import numpy as np
from hebbian_rua.client.contract.server_api import JobRun

from ..physics import make_model
from .application import Aim
from .ballistic import BallisticAim
from .first_throw import ROOT
from .plant import Conditions, Plant
from .verify import execution_evidence, lines, raw_cycles, require


def settled(position, velocity, bottom, target):
    axis = np.empty(3)
    mj.mju_rotVecQuat(axis, np.array([0.0, -0.005, 0.0]), position[3:7])
    rel = position[:2] - target
    return bool(
        bottom
        and np.linalg.norm(velocity) < 0.025
        and max(np.linalg.norm(rel + axis[:2]), np.linalg.norm(rel - axis[:2])) + 0.008
        <= 0.046
        and position[2] + abs(axis[2]) + 0.008 < 0.080
    )


def stationary(template, case, pose):
    """Counterfactual free drop from the same pose, no jaw impulse or arm collision."""
    plant = Plant(template, Conditions(**case["settings"]))
    m = plant.model
    arm = (m.geom_bodyid > 0) & (m.geom_bodyid < plant.cup)
    m.geom_contype[arm] = m.geom_conaffinity[arm] = 0
    d = mj.MjData(m)
    target = np.array(case["target_m"])
    d.mocap_pos[0] = [*target, 0.0]
    d.qpos[6:] = pose[:7]
    mj.mj_step(m, d, nstep=1350)
    for _ in range(150):
        p = d.qpos[6:].copy()
        mj.mj_step(m, d)
        bottom = any({a, b} == {plant.base, plant.pill} for a, b in d.contact.geom)
        if not settled(p, d.qvel[6:9], bottom, target):
            return False
    return True


def stopped_trace(folder, job):
    """Validate an execution stop against its recorded fault and retained cycles."""
    (stats,) = [
        json.loads(line)
        for line in (folder / "server.log").read_text().splitlines()
        if line.startswith('{"arm":')
    ]
    trace = stats["trace"]
    reason = stats["tripped"]
    require(
        stats["arm"] == "arm"
        and reason
        and reason in job["phase"]["failure"]["detail"],
        "Unmatched controller stop",
    )
    require(
        not trace["dropped"] and not trace["error"],
        "Stopped controller lost trace data",
    )
    cycles = []
    for segment in trace["segments"]:
        with gzip.open(folder / (Path(segment).name + ".gz"), "rt") as stream:
            cycles.extend(json.loads(line) for line in stream)
    require(len(cycles) == trace["written"] > 0, "Missing stopped controller trace")
    require(
        all(
            b["cycle"] == a["cycle"] + 1
            and int(b["capturedUnixNano"]) > int(a["capturedUnixNano"])
            for a, b in pairwise(cycles)
        ),
        "Incomplete stopped trace",
    )
    return cycles, stats


def audit(folder, case, model, speed, smoke):
    r = json.loads((folder / "result.json").read_text())
    require(
        (r["loading"], r["id"], r["mode"]) == tuple(folder.parts[-3:]),
        "Misfiled result",
    )
    policy = Aim if r["mode"] == "aim" else BallisticAim
    plan = policy(tuple(model.body("shoulder_link").pos[:2]), speed).plan(
        case["observed_m"]
    )
    if not smoke:
        require(json.loads(json.dumps(vars(plan))) == r["swing"], "Plan mismatch")
    jobs = list(lines(folder / "jobs.jsonl"))
    events = list(lines(folder / "events.jsonl"))
    verified = {e["job_id"] for e in events if e["event"] == "verified"}
    completed = {
        j["job"]["id"] for j in jobs if j["job"]["phase"]["state"] == "completed"
    }
    stopped = jobs and jobs[-1]["job"]["phase"]["state"] == "stopped"
    if stopped:
        require(
            r["outcome"] == "refused" and not r["hit"] and verified == completed,
            "Stop scored as completion",
        )
        cycles, stats = stopped_trace(folder / "controller", jobs[-1]["job"])
    else:
        cycles, stats = raw_cycles(folder / "controller")
    row = {
        k: r[k]
        for k in (
            "id",
            "loading",
            "mode",
            "outcome",
            "stage",
            "hit",
            "genuine",
            "genuine_hit",
        )
    }
    row.update(
        band=case["band"],
        scenario=case["scenario"],
        jobs=len(jobs),
        cycles=len(cycles),
        overruns=stats["overruns"],
        target_x=case["target_m"][0],
        target_y=case["target_m"][1],
    )
    if r["outcome"] in ("error", "refused"):
        require(not r["hit"], "Failed command scored")
        if stopped:
            row["outcome"] = "controller_stop"
        return row
    require(
        verified == completed and len(verified) == len(jobs),
        "Incomplete command verification",
    )
    if not (folder / "flight.npz").exists():
        require(
            not r["hit"]
            and r["outcome"]
            in ("failed_grasp", "failed_lift", "lost_in_transfer", "open_failed"),
            "Missing flight",
        )
        return row
    with np.load(folder / "flight.npz") as f:
        samples = f["commands"]
        data = f["capsule"]
    require(jobs[-1]["stage"] == "swing", "No swing")
    action = JobRun.model_validate(jobs[-1]["job"]).steps[0][0].record
    waypoint = (
        np.abs(samples[:, 7:12] - action.checkpoints[0].measured_joints)
        .max(axis=1)
        .argmin()
    )
    rising = np.flatnonzero(np.diff(samples[:, 6]) > 1e-7)[0] + 1
    score = {
        "controller_samples": len(samples),
        "open_waypoint_s": samples[waypoint, 0],
        "open_command_s": samples[rising, 0],
        "separation_s": r["separation_s"],
    }
    execution_evidence(
        samples, action, score, cycles, {tuple(c[3]): i for i, c in enumerate(cycles)}
    )
    row["matched_samples"] = len(samples)
    if r["separation_s"] is None:
        require(not r["hit"], "Hit without separation")
        return row
    sep = round(1000 * r["separation_s"]) - 1
    end = sep + 1500
    require(
        end < len(data) and np.flatnonzero(data[: end + 1, 10])[-1] == sep,
        "Separation or window mismatch",
    )
    release = data[sep, :3]
    target = np.array(case["target_m"])
    i = sep + int(np.flatnonzero(data[sep:, 2] <= 0.093)[0])
    a, b = data[i - 1 : i + 1, :3]
    crossing = a + (b - a) * (0.093 - a[2]) / (b[2] - a[2])
    require(
        np.allclose(r["crossing"], crossing[:2], rtol=0, atol=1e-9), "Wrong crossing"
    )
    gap = math.dist(release[:2], target)
    error = math.dist(crossing[:2], target)
    genuine = gap > 0.058 and gap - error >= 0.010
    hit = all(
        settled(data[k - 1], data[k, 7:10], data[k, 11], target)
        for k in range(end - 149, end + 1)
    )
    require(
        (hit, genuine, hit and genuine) == (r["hit"], r["genuine"], r["genuine_hit"]),
        "Scoring mismatch",
    )
    row.update(
        release_mm=1000 * gap,
        rim_mm=1000 * error,
        travel_mm=1000 * math.dist(crossing[:2], release[:2]),
        lag_ms=1000 * (r["separation_s"] - samples[rising, 0]),
        drop_hit=stationary(model, case, data[sep]),
    )
    return row


def summary(rows):
    result = {}
    for mode in ("aim", "physics"):
        group = [r for r in rows if r["mode"] == mode]
        errors = [r["rim_mm"] for r in group if "rim_mm" in r]
        result[mode] = {
            "attempts": len(group),
            "outcomes": dict(Counter(r["outcome"] for r in group)),
            "crossings": len(errors),
            "median_mm": median(errors) if errors else None,
            "mean_mm": mean(errors) if errors else None,
            **{
                key: sum(int(r.get(key, False)) for r in group)
                for key in (
                    "hit",
                    "genuine",
                    "genuine_hit",
                    "drop_hit",
                    "matched_samples",
                    "jobs",
                    "cycles",
                    "overruns",
                )
            },
        }
    for key in ("hit", "genuine_hit"):
        by_id = {r["id"]: r[key] for r in rows if r["mode"] == "aim"}
        diff = [
            int(r[key]) - int(by_id[r["id"]]) for r in rows if r["mode"] == "physics"
        ]
        wins, losses = diff.count(1), diff.count(-1)
        n = wins + losses
        p = min(
            1, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n
        )
        result[key] = {
            "change_pp": 100 * mean(diff),
            "wins": wins,
            "losses": losses,
            "paired_exact_p": p,
        }
    return result


def review(directory):
    config = json.loads((directory / "run.json").read_text())
    data = (ROOT / "cases.json").read_bytes()
    require(
        hashlib.sha256(data).hexdigest() == config["cases_sha256"], "Changed casebook"
    )
    book = json.loads(data)
    cases = book["cases"]
    if config["smoke"]:
        cases = [
            {
                "id": "dev",
                "band": "dev",
                "scenario": "nominal",
                "observed_m": [0.36, -0.04],
                "target_m": [0.36, -0.04],
                "pickup_check": True,
                "settings": {},
            }
        ]
    model = make_model()
    rows = []
    results = {}
    for loading in ("staged", "table"):
        group = []
        for c in cases:
            if loading == "table" and not c["pickup_check"]:
                continue
            for mode in ("aim", "physics"):
                folder = directory / loading / c["id"] / mode
                try:
                    group.append(
                        audit(
                            folder,
                            c,
                            model,
                            book["requested_speed_rad_s"],
                            config["smoke"],
                        )
                    )
                except Exception as exc:
                    raise ValueError(f"Failed audit of {folder}") from exc
        rows.extend(group)
        results[loading] = summary(group)
        results[loading]["bands"] = {
            b: summary([r for r in group if r["band"] == b])
            for b in sorted({r["band"] for r in group})
        }
        print(loading, {k: v for k, v in results[loading].items() if k != "bands"})
    require(len(rows) == config["pairs"] * 2, "Incomplete pairs")
    with (directory / "attempts.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        writer.writeheader()
        writer.writerows(rows)
    (directory / "summary.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    review(parser.parse_args().directory)
