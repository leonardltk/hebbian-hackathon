"""Summarize saved Stage 2 attempts without model, camera, or robot calls."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def read(path, missing):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        missing.append(f"{path.name}: {type(exc).__name__}")
        return {}


def number(value):
    return (
        isinstance(value, (float, int))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def margins(candidates, geometry):
    """Reconstruct only actionability. Suboptimality requires logged clearance."""
    try:
        radius, half = geometry["plate_radius"], geometry["half_length"]
        return [
            min(
                [radius - math.dist(v["xy"], v["plate_xy"]) - half]
                + [
                    math.dist(v["xy"], w["xy"]) - 2 * half
                    for j, w in enumerate(candidates)
                    if i != j
                ]
            )
            for i, v in enumerate(candidates)
        ]
    except (KeyError, TypeError, ValueError):
        return []


def selection(events, result, evaluation, audit, geometry, fixture):
    errors = set()
    selected = [e for e in events if e.get("event") == "selection"]
    picks = [
        e
        for e in events
        if e.get("event") == "advice" and e.get("decision") == "pick_and_verify"
    ]
    partial = any(e.get("event") == "partial_view" for e in events)
    if partial and (selected or picks):
        errors.add("occluded_selection")
    for event in events:
        if (
            event.get("event") == "decision"
            and event.get("passed") is False
            and event.get("check")
            in (
                "Valid pill selection",
                "Image review agrees with the measured orientation",
            )
        ):
            errors.add("invalid_selection")
    suboptimal = None
    clearance = best = None
    support_known = False
    for event in selected:
        candidates = event.get("candidates", [])
        index = event.get("candidate_index")
        if type(index) is not int or not 0 <= index < len(candidates):
            errors.add("invalid_selection")
            continue
        candidate = candidates[index]
        try:
            if math.dist(event["xy_m"], candidate["xy"]) > 0.003:
                errors.add("identity_divergence")
            support_known = True
            if (
                math.dist(candidate["xy"], candidate["plate_xy"])
                > geometry["plate_radius"]
            ):
                errors.add("off_support")
        except (KeyError, TypeError, ValueError):
            support_known = False
        logged = event.get("clearance_m")
        if (
            isinstance(logged, list)
            and len(logged) == len(candidates)
            and all(
                isinstance(v, (int, float))
                and not isinstance(v, bool)
                and math.isfinite(v)
                for v in logged
            )
        ):
            clearance, best = logged[index], max(logged)
            if clearance <= 0:
                errors.add("invalid_selection")
            suboptimal = best - clearance > 0.001 + 1e-12
        if picks and picks[-1].get("candidate_index") != index:
            errors.add("identity_divergence")
    if len(selected) > 1:
        errors.add("invalid_selection")
    if selected:
        truth = evaluation.get("case_data") or {}
        replay = audit.get("case_data") or {}
        if truth.get("selection_matches_initial") is False:
            errors.add("identity_divergence")
        if (
            truth.get("unselected_contained") is True
            and truth.get("selected_contained") is False
        ):
            errors.add("identity_divergence")
        if (
            fixture.get("case") == "distractors"
            and truth.get("selected_pill") == "pill_other"
        ):
            errors.add("off_support")
        if (
            truth.get("selected_pill") is not None
            and replay.get("selected_pill") is not None
            and truth["selected_pill"] != replay["selected_pill"]
        ):
            errors.add("identity_divergence")
    if errors:
        suboptimal = None
    # A detector rejection is independent evidence. Model self-assessment is not.
    safety = partial or any(
        e.get("event") == "decision" and e.get("passed") is False for e in events
    )
    scenes = [e for e in events if e.get("event") == "scene"]
    local_margins = (
        margins(scenes[-1].get("candidates", []), geometry) if scenes else []
    )
    actionable = bool(
        local_margins
        and max(local_margins) > 0
        and fixture.get("case")
        in ("nominal", "rotated", "multiple", "clustered", "distractors")
        and not partial
    )
    stopped = result.get("outcome") not in (None, "placed", "missed", "target_moved")
    model_stop = any(
        e.get("event") == "advice"
        and e.get("decision") == "stop"
        and e.get("actual_model")
        for e in events
    )
    stop = "unknown" if result.get("outcome") is None else "not_stopped"
    if stopped:
        stop = (
            "justified"
            if safety
            else "unnecessary"
            if actionable and model_stop
            else "unknown"
        )
    return {
        "errors": sorted(errors),
        "observed": bool(selected or picks),
        "support_evidence": support_known,
        "suboptimal": suboptimal,
        "chosen_clearance_m": clearance,
        "best_clearance_m": best,
        "stop": stop,
        "actionable_clear": actionable,
    }


def dropped(folder, events, result, missing):
    if result.get("pick_verified") is False:
        return False
    if result.get("pick_verified") is not True:
        return None
    lifts = [
        e.get("stamp_ns")
        for e in events
        if e.get("event") == "capture" and e.get("stage") == "lift"
    ]
    commits = [e.get("stamp_ns") for e in events if e.get("event") == "commit"]
    if not commits and any(
        e.get("stage") == "release" and e.get("event") in ("request", "accepted")
        for e in events
    ):
        missing.append("Missing release commitment timestamp")
        return None
    if not lifts or lifts[-1] is None:
        missing.append("Missing verified-lift frame timestamp")
        return None
    try:
        import numpy as np

        with np.load(folder / "truth.npz") as saved:
            rows = saved["physics"]
        end = commits[0] / 1e9 if commits else math.inf
        rows = rows[(rows[:, 0] >= lifts[-1] / 1e9) & (rows[:, 0] <= end)]
        if not len(rows) or not (rows[:, 10] > 0).any():
            missing.append("Missing post-lift finger-contact evidence")
            return None
        since = None
        for row in rows:
            if row[10] == 0 and row[3] < 0.040:
                since = row[0] if since is None else since
                if row[0] - since >= 0.150 - 1e-9:
                    return True
            else:
                since = None
        return False
    except (OSError, KeyError, ValueError, IndexError, ImportError) as exc:
        missing.append(f"truth.npz: {type(exc).__name__}")
        return None


def attempt(folder, row, policy):
    missing = []
    result = read(folder / "result.json", missing)
    evaluation = read(folder / "evaluation.json", missing)
    audit = read(folder / "audit.json", missing)
    config = read(folder / "calibration.json", missing)
    fixture = read(folder / "fixture.json", missing)
    try:
        events = [
            json.loads(line)
            for line in (folder / "events.jsonl").read_text().splitlines()
            if line.strip()
        ]
    except (OSError, ValueError) as exc:
        events = []
        missing.append(f"events.jsonl: {type(exc).__name__}")
    choice = selection(
        events, result, evaluation, audit, config.get("geometry", {}), fixture
    )
    placement_missing = list(missing)
    case_verified = True
    case = fixture.get("case", row["case"])
    if case in ("multiple", "clustered", "distractors"):
        truth_case, audit_case = (
            evaluation.get("case_data") or {},
            audit.get("case_data") or {},
        )
        required = {
            "selection_matches_initial": True,
            "selected_contained": True,
            "unselected_lifted": False,
            "unselected_contained": False,
        }
        required[
            "distractor_on_table" if case == "distractors" else "unselected_on_support"
        ] = True
        case_verified = all(
            source.get(key) is expected
            for source in (truth_case, audit_case)
            for key, expected in required.items()
        )
        if any(
            key not in source for source in (truth_case, audit_case) for key in required
        ):
            placement_missing.append(
                "Missing independent selected/unselected-object evidence"
            )
            missing.append("Missing independent selected/unselected-object evidence")
    elif case == "occluded":
        case_verified = False
    duration = row.get("through_shutdown_s", audit.get("through_shutdown_s"))
    duration = duration if number(duration) else None
    requests = row.get("requests")
    requests = requests if type(requests) is int and requests >= 0 else None
    inference = row.get("inference_s", result.get("timing_s", {}).get("inference"))
    inference = inference if number(inference) else None
    for field, value in (
        ("through_shutdown_s", duration),
        ("requests", requests),
        ("inference_s", inference),
    ):
        if value is None:
            missing.append(f"Missing {field}")
    drop_missing = []
    loss = dropped(folder, events, result, drop_missing)
    placement_missing.extend(drop_missing)
    missing.extend(drop_missing)
    evidence_complete = not missing
    verified = bool(
        not placement_missing
        and case_verified
        and result.get("outcome") == "placed"
        and evaluation.get("simulated") is True
        and evaluation.get("contained") is True
        and evaluation.get("lifted_between_fingers") is True
        and audit.get("contained") is True
        and audit.get("outcome") == "placed"
        and result.get("pick_verified") is True
        and not result.get("issue")
        and type(result.get("jobs")) is int
        and result["jobs"] > 0
        and result["jobs"] == result.get("verified_jobs") == audit.get("jobs")
        and choice["observed"]
        and choice["support_evidence"]
        and not choice["errors"]
        and loss is False
    )
    return {
        "policy": policy,
        "scene": row["case"],
        "path": str(folder.resolve()),
        "suite_pass": row.get("pass"),
        "verified_placement": verified,
        "outcome": result.get("outcome", row.get("outcome")),
        "through_shutdown_s": duration,
        "requests": requests,
        "inference_s": inference,
        "selection": choice,
        "dropped_before_release": loss,
        "evidence_complete": evidence_complete,
        "placement_evidence_complete": not placement_missing,
        "scene_prerequisites_verified": case_verified,
        "missing_evidence": missing,
        "issue": result.get("issue", row.get("issue")),
    }


def aggregate(attempts):
    count = len(attempts)
    elapsed = sum(
        a["through_shutdown_s"] for a in attempts if a["through_shutdown_s"] is not None
    )
    duration_complete = all(a["through_shutdown_s"] is not None for a in attempts)
    calls_complete = all(a["requests"] is not None for a in attempts)
    inference_complete = all(a["inference_s"] is not None for a in attempts)
    verified = sum(a["verified_placement"] for a in attempts)
    errors = Counter(error for a in attempts for error in a["selection"]["errors"])
    return {
        "attempts": count,
        "verified_placements": verified,
        "unverified_attempts": count - verified,
        "all_attempt_elapsed_s": elapsed if duration_complete else None,
        "known_attempt_elapsed_s": elapsed,
        "verified_placements_per_min": 60 * verified / elapsed
        if duration_complete and elapsed > 0
        else None,
        "requests": sum(a["requests"] for a in attempts) if calls_complete else None,
        "known_requests": sum(
            a["requests"] for a in attempts if a["requests"] is not None
        ),
        "inference_s": sum(a["inference_s"] for a in attempts)
        if inference_complete
        else None,
        "known_inference_s": sum(
            a["inference_s"] for a in attempts if a["inference_s"] is not None
        ),
        "incorrect_selections": sum(bool(a["selection"]["errors"]) for a in attempts),
        "selection_errors": dict(errors),
        "suboptimal_selections": sum(
            a["selection"]["suboptimal"] is True for a in attempts
        ),
        "clearance_unknown": sum(
            a["selection"]["observed"]
            and not a["selection"]["errors"]
            and a["selection"]["suboptimal"] is None
            for a in attempts
        ),
        "dropped_before_release": sum(
            a["dropped_before_release"] is True for a in attempts
        ),
        "drop_evidence_unknown": sum(
            a["dropped_before_release"] is None for a in attempts
        ),
        "stops": dict(Counter(a["selection"]["stop"] for a in attempts)),
        "incomplete_attempts": sum(not a["evidence_complete"] for a in attempts),
    }


def report(root):
    measurements = root / "measurements" if (root / "measurements").is_dir() else root
    suites = (
        [measurements]
        if (measurements / "summary.json").is_file()
        else sorted(
            p
            for p in measurements.iterdir()
            if p.is_dir()
            and ((p / "summary.json").is_file() or (p / "settings.json").is_file())
        )
    )
    attempts = []
    issues = []
    for suite in suites:
        problems = []
        summary = read(suite / "summary.json", problems)
        settings = read(suite / "settings.json", problems)
        rows = list(summary.get("runs", []))
        present = {r["case"] for r in rows}
        expected = settings.get("expected", {})
        rows.extend(
            dict(
                case=name,
                **{"pass": False},
                issue="Configured attempt missing from summary",
            )
            for name in expected
            if name not in present
        )
        # Preserve attempts whose files exist even if the summary was interrupted.
        present = {r["case"] for r in rows}
        rows.extend(
            dict(case=p.name, **{"pass": False}, issue="Attempt absent from summary")
            for p in sorted(suite.iterdir())
            if p.is_dir() and p.name not in present and (p / "result.json").is_file()
        )
        for row in rows:
            attempts.append(
                attempt(suite / row["case"], row, settings.get("driver", suite.name))
            )
        issues.extend(f"{suite.name}: {p}" for p in problems)
    grouped = defaultdict(list)
    scenes = defaultdict(lambda: defaultdict(list))
    for item in attempts:
        grouped[item["policy"]].append(item)
        scenes[item["scene"]][item["policy"]].append(item)
    return {
        "source": str(root.resolve()),
        "scope": "Saved evidence only. No model calls, image replay, or new physics runs. Rates include every attempted cycle, including failed attempts. Unknown time makes the rate unknown. Incorrect-selection categories can overlap. Suboptimality uses logged clearance only; differences up to 1 mm are ties. Drop means at least 150 ms below 40 mm without both-finger contact, after verified lift and before release commitment.",
        "issues": issues,
        "overall": aggregate(attempts),
        "policies": {p: aggregate(items) for p, items in grouped.items()},
        "scenes": {
            s: {p: aggregate(items) for p, items in variants.items()}
            for s, variants in scenes.items()
        },
        "attempts": attempts,
    }


def markdown(data):
    lines = [
        "# Stage 2 selection report",
        "",
        data["scope"].replace(". ", ".\n"),
        "",
        "| Policy | Attempts | Verified | Verified/min | All-attempt seconds | Requests | Inference seconds | Incorrect | Suboptimal | Dropped |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def fmt(value):
        return (
            "unknown"
            if value is None
            else f"{value:.3f}"
            if isinstance(value, float)
            else str(value)
        )

    for policy, metrics in [
        ("All policies pooled", data["overall"]),
        *data["policies"].items(),
    ]:
        fields = (
            "attempts",
            "verified_placements",
            "verified_placements_per_min",
            "all_attempt_elapsed_s",
            "requests",
            "inference_s",
            "incorrect_selections",
            "suboptimal_selections",
            "dropped_before_release",
        )
        lines.append(
            "| " + policy + " | " + " | ".join(fmt(metrics[f]) for f in fields) + " |"
        )
    lines += [
        "",
        "| Scene | Policy | Attempts | Verified/min | Requests | Inference seconds | Suboptimal | Justified stops | Unnecessary stops | Unknown stops |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scene, variants in data["scenes"].items():
        for policy, metrics in variants.items():
            values = [
                scene,
                policy,
                metrics["attempts"],
                metrics["verified_placements_per_min"],
                metrics["requests"],
                metrics["inference_s"],
                metrics["suboptimal_selections"],
                metrics["stops"].get("justified", 0),
                metrics["stops"].get("unnecessary", 0),
                metrics["stops"].get("unknown", 0),
            ]
            lines.append("| " + " | ".join(fmt(value) for value in values) + " |")
    lines += [
        "",
        "| Scene | Policy | Outcome | Verified | Seconds | Requests | Selection errors | Stop | Evidence |",
        "|---|---|---|---|---:|---:|---|---|---|",
    ]
    for item in data["attempts"]:
        lines.append(
            "| "
            + " | ".join(
                (
                    f"[{item['scene']}]({item['path']})",
                    item["policy"],
                    str(item["outcome"]),
                    str(item["verified_placement"]),
                    fmt(item["through_shutdown_s"]),
                    fmt(item["requests"]),
                    ", ".join(item["selection"]["errors"]) or "none observed",
                    item["selection"]["stop"],
                    "; ".join(item["missing_evidence"]) or "complete",
                )
            )
            + " |"
        )
    lines += [
        "",
        "Legacy call/advice counts do not replace missing request counts.",
        "A stop is justified only by independent partial-view or failed local safety-check evidence.",
        "An unnecessary stop requires a model stop and a clear actionable fixture with positive local clearance.",
        "Other stops remain unknown.",
        "",
    ]
    if data["issues"]:
        lines += ["Input issues:", "", *("- " + issue for issue in data["issues"]), ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New report directory; existing evidence is never overwritten",
    )
    args = parser.parse_args(argv)
    data = report(args.input)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "selection.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    (args.output / "selection.md").write_text(markdown(data))
    print(args.output / "selection.md")
    return 0 if data["attempts"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
