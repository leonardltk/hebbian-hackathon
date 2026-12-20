"""Portable trial records and paired summaries. Distances in the CSV are SI."""

import math
from collections import Counter, defaultdict
from statistics import median

import numpy as np


def xy(point, index):
    return None if point is None else point[index]


def row(seed, conditions, shot):
    trial = shot.result
    noise = shot.variation
    return {
        "seed": seed,
        "mode": shot.mode,
        "attempt": shot.attempt,
        "target_x_m": shot.target[0],
        "target_y_m": shot.target[1],
        "speed_rad_s": shot.swing.speed,
        "pan_rad": shot.swing.pan,
        "wrist_rad": shot.swing.wrist,
        "mass_kg": conditions.mass,
        "friction": conditions.friction,
        "pan_bias_rad": conditions.pan_bias,
        "wrist_bias_rad": conditions.wrist_bias,
        "jaw_delay_offset_s": conditions.jaw_delay,
        "jaw_jitter_s": noise.lag,
        "grip_x_delta_m": noise.grip_x,
        "grip_z_delta_m": noise.grip_z,
        "open_waypoint_s": trial.waypoint_s,
        "separation_s": trial.separation_s,
        "launch_m_s": trial.velocity_m_s,
        "rim_x_m": xy(trial.crossing, 0),
        "rim_y_m": xy(trial.crossing, 1),
        "rim_error_m": math.dist(trial.crossing, shot.target)
        if trial.crossing
        else None,
        "observed_x_m": xy(shot.observed, 0),
        "observed_y_m": xy(shot.observed, 1),
        "updated": int(shot.updated),
        "final_x_m": trial.final[0],
        "final_y_m": trial.final[1],
        "final_z_m": trial.final[2],
        "wall_contact": int(trial.touched_wall),
        "dwell_s": trial.dwell_s,
        "max_lead_rad": trial.peak_lead_rad,
        "max_load_estimate_pct": trial.peak_estimated_load_pct,
        "outcome": trial.outcome,
        "hit": int(trial.hit),
    }


def metrics(rows):
    rounds = defaultdict(list)
    for r in rows:
        rounds[r["seed"]].append(r)
    first = [
        next((r["attempt"] for r in group if r["hit"]), None)
        for group in rounds.values()
    ]
    successful = [i for i in first if i is not None]
    offsets = [1000 * r["rim_error_m"] for r in rows if r["rim_error_m"] is not None]
    return {
        "hits": sum(r["hit"] for r in rows),
        "attempts": len(rows),
        "outcomes": dict(Counter(r["outcome"] for r in rows)),
        "rounds": len(rounds),
        "rounds_with_hit": len(successful),
        "first_attempt_hits": first.count(1),
        "median_first_hit_if_successful": median(successful) if successful else None,
        "median_error_mm": median(offsets) if offsets else None,
        "p90_error_mm": float(np.percentile(offsets, 90)) if offsets else None,
        "observations": sum(r["observed_x_m"] is not None for r in rows),
        "max_load_estimate_pct": max(r["max_load_estimate_pct"] for r in rows),
    }


def paired(rows, baseline):
    """Bootstrap whole paired rounds. Attempts within a round are dependent."""
    differences = defaultdict(list)
    lookup = {(r["seed"], r["attempt"]): r["hit"] for r in baseline}
    for r in rows:
        differences[r["seed"]].append(r["hit"] - lookup[r["seed"], r["attempt"]])
    effects = np.array([np.mean(group) * 100 for group in differences.values()])
    interval = None
    if len(effects) >= 5:
        rng = np.random.default_rng(2026)
        estimates = rng.choice(effects, (2000, len(effects))).mean(axis=1)
        interval = np.percentile(estimates, [2.5, 97.5]).tolist()
    return {
        "difference_pp": float(effects.mean()),
        "bootstrap_95_pp": interval,
        "better_rounds": int((effects > 0).sum()),
        "worse_rounds": int((effects < 0).sum()),
        "tied_rounds": int((effects == 0).sum()),
    }


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["mode"]].append(r)
    return {
        "modes": {key: metrics(group) for key, group in groups.items()},
        "transfer_minus_geometry": paired(groups["transfer"], groups["geometry"]),
        "feedback_minus_fixed": paired(groups["feedback"], groups["fixed"]),
    }


def markdown(summary):
    config = summary["config"]
    real = config.get("engine") == "rua"
    lines = [
        "# SO-101 throw trials",
        "",
        (
            f"**RUA controller** · {config['server_version']} · Local simulator only."
            if real
            else "**Offline estimate** · The RUA controller did not run."
        ),
        f"MuJoCo simulation with the **{config['scenario']}** scenario and a {config['step_ms']:g} ms physics step.",
        f"Each comparison uses {config['seeds']} paired setups and {config['attempts']} throws per round.",
        "Each setup starts with practice at (360, -40) mm.",
        "A hit requires 150 ms at rest inside the cup with bottom contact.",
        "",
        "Fixed repeats the practice settings.",
        "Geometry aims at the new position without observations.",
        "Feedback starts with the fixed throw and corrects after a usable observation.",
        "Transfer uses practice calibration to aim the first throw and keeps adapting.",
        "",
    ]
    for case in summary["cases"]:
        x, y = case["target_mm"]
        lines += [
            f"## Cup at ({x}, {y}) mm and speed cap of {case['speed_rad_s']:g} rad/s",
            "",
            "| Mode | Hits | First throw hits | Rounds with a hit | Median first hit¹ | Median / p90 rim error |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for mode, values in case["modes"].items():
            n = values["rounds"]
            error = (
                "n/a"
                if values["median_error_mm"] is None
                else (
                    f"{values['median_error_mm']:.1f} / {values['p90_error_mm']:.1f} mm"
                )
            )
            lines.append(
                f"| {mode} | {values['hits']}/{values['attempts']} | "
                f"{values['first_attempt_hits']}/{n} | {values['rounds_with_hit']}/{n} | "
                f"{values['median_first_hit_if_successful'] or 'n/a'} | {error} |"
            )
        effect = case["transfer_minus_geometry"]
        interval = effect["bootstrap_95_pp"]
        lines += [
            "",
            f"Transfer changed the hit rate by {effect['difference_pp']:+.1f} percentage points compared with geometry.",
        ]
        if interval:
            lines.append(
                f"The 95% paired bootstrap interval was {interval[0]:+.1f} to {interval[1]:+.1f} percentage points."
            )
        lines += [
            "",
            "¹ Median among rounds with a hit. Rim errors include only measured simulation crossings.",
            "",
        ]
    lines += [
        "## How to interpret the results",
        "",
        (
            "RUA commands the approach, grip and swing. The simulator inserts a free capsule during jaw closure."
            if real
            else "The simulator starts with a preloaded capsule."
        ),
        "The target is known in the arm base frame.",
        "The policy sees only simulated observations, which can contain errors or be missing.",
        "The score uses MuJoCo contacts and containment, independent of the observations.",
        "An invalid grasp, a limit violation, or a missing crossing counts as an unsuccessful attempt.",
        (
            "[Controller evidence](controller/) includes SDK job records, sampled commands and feedback, and RUA traces."
            if real
            else "The offline motion estimate approximates the RUA planner and gripper response."
        ),
        "These results do not verify physical clearance, pickup, camera calibration, or hardware motion.",
        "",
        "[All attempts](trials.csv) · [Parameters and paired statistics](summary.json)",
        "",
    ]
    return "\n".join(lines)
