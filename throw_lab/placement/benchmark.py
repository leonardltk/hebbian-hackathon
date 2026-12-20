"""Freeze placement source, run matched checks, and compare saved evidence offline."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_DRIVERS = ("astra-grasp", "astra", "local")
DRIVERS = (*DEFAULT_DRIVERS, "astra-split", "astra-adaptive")
DEPENDENCIES = (
    "rua-build/target/debug/hebbian-rua-server",
    "robot-soft-gripper-camera.xml",
)
WORKER = """
import asyncio, json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from throw_lab.placement.checks import checks, manifest
if sys.argv[5]:
    reference = json.loads(Path(sys.argv[5]).read_text())
    if any(reference.get(k) != v for k, v in manifest().items()):
        raise SystemExit('Source, dependency or server mismatch')
options = {"cases": sys.argv[6].split(",")} if sys.argv[6] else {}
raise SystemExit(0 if asyncio.run(checks(Path(sys.argv[2]), driver=sys.argv[3], model=sys.argv[4], **options)) else 1)
"""


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def drivers(value):
    selected = value.split(",")
    if (
        not selected
        or len(set(selected)) != len(selected)
        or any(driver not in DRIVERS for driver in selected)
    ):
        raise argparse.ArgumentTypeError(
            "Select distinct drivers: " + ",".join(DRIVERS)
        )
    return selected


def snapshot(output, source, dependencies):
    """Never modify a previous run or copy credentials into the snapshot."""
    if not (source / "throw_lab/placement/checks.py").is_file():
        raise ValueError("Source root must contain throw_lab/placement/checks.py")
    if output.is_relative_to(source / "throw_lab"):
        raise ValueError("Output root must be outside the source package")
    for name in DEPENDENCIES:
        if not (dependencies / ".local" / name).is_file():
            raise FileNotFoundError(dependencies / ".local" / name)
    rua = dependencies.parent / "rua"
    if not (rua / "robots/so101").is_dir():
        raise FileNotFoundError(rua / "robots/so101")
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    project = output / "source"
    shutil.copytree(
        source / "throw_lab",
        project / "throw_lab",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"),
    )
    (output / "rua").symlink_to(rua, target_is_directory=True)
    for name in DEPENDENCIES:
        target = project / ".local" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(dependencies / ".local" / name)
    hashes = {
        str(path.relative_to(project)): digest(path)
        for path in sorted((project / "throw_lab").rglob("*"))
        if path.is_file()
    }
    save(output / "snapshot.json", {"source_root": str(source), "sha256": hashes})
    return project


def run(
    output,
    *,
    source=REPO,
    selected=DEFAULT_DRIVERS,
    model="gpt-6.3-astra",
    reference=None,
    cases=None,
):
    if os.environ.get("RUA_ROBOT"):
        raise ValueError("Unset RUA_ROBOT before an isolated simulator run")
    output, source = output.resolve(), source.resolve()
    # Validate the output before loading an optional key or starting any process.
    if output.exists():
        raise FileExistsError(output)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    if any(driver != "local" for driver in selected) and not env.get("OPENAI_API_KEY"):
        from dotenv import dotenv_values

        key = dotenv_values(REPO / ".env.local", interpolate=False).get(
            "OPENAI_API_KEY"
        )
        if not key:
            raise ValueError("Set OPENAI_API_KEY before an Astra benchmark")
        env["OPENAI_API_KEY"] = key
    project = snapshot(output, source, REPO)
    measurements = output / "measurements"
    measurements.mkdir()
    statuses = {}
    for driver in selected:
        print(f"Starting {driver}", flush=True)
        with (output / f"{driver}.log").open("x") as log:
            completed = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-c",
                    WORKER,
                    str(project),
                    str(measurements / driver),
                    driver,
                    model,
                    str(reference.resolve()) if reference else "",
                    cases or "",
                ],
                cwd=project,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        statuses[driver] = completed.returncode
        save(output / f"{driver}-exit.json", {"returncode": completed.returncode})
        print(f"Finished {driver}: exit {completed.returncode}", flush=True)
    report = compare(output)
    write_comparison(output, report)
    return all(code == 0 for code in statuses.values()) and report["passed"]


def mm(value):
    return None if value is None else 1000 * math.hypot(*value)


def case_data(folder, driver):
    """Read a run even when it stopped before its first RUA job."""
    events = [
        json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()
    ]
    result, audit, truth = (
        read(folder / name) for name in ("result.json", "audit.json", "evaluation.json")
    )
    errors = []

    def require(condition, message):
        if not condition:
            errors.append(message)

    require(truth["simulated"] is True, "Not a simulation")
    require(truth["contained"] == audit["contained"], "Containment differs")
    require(
        truth["matched_samples"] == truth["sample_count"] == audit["samples"],
        "Sample counts differ",
    )
    require(result["outcome"] == audit["outcome"], "Outcomes differ")
    advice = [event for event in events if event["event"] == "advice"]
    require(len(advice) == result["reviews"], "Review count differs")
    requests = [event["stage"] for event in events if event["event"] == "request"]
    accepted = [event["stage"] for event in events if event["event"] == "accepted"]
    verified = [event["stage"] for event in events if event["event"] == "verified"]
    require(requests == accepted == verified, "Requested jobs were not all verified")
    require(
        len(set(requests))
        == len(requests)
        == audit["jobs"]
        == result["jobs"]
        == result["verified_jobs"],
        "Job counts differ",
    )
    ids = [event.get("response_id") for event in advice if event.get("response_id")]
    require(driver != "local" or not advice, "Local run used inference")
    if driver != "local":
        require(
            all(
                event.get("actual_model")
                and event.get("response_id")
                and event.get("call_id")
                for event in advice
            ),
            "Missing model call evidence",
        )
        require(
            [event.get("actual_model") for event in advice] == result["runtime_models"],
            "Runtime models differ",
        )
    selections = []
    scene = None
    for event in events:
        if event["event"] == "scene":
            scene = event
        if event["event"] != "advice" or event.get("decision") not in (
            "pick_and_verify",
            "select_candidate",
        ):
            continue
        index = event.get("candidate_index")
        candidates = (
            event.get("context", {}).get("current_observation", {}).get("candidates")
        )
        if not candidates and scene:
            candidates = scene["candidates"]
        if candidates and type(index) is int and 0 <= index < len(candidates):
            measured = candidates[index].get("image_axis_deg")
            # Grasp-only context hides the axis. Recover it from the saved scene.
            if measured is None and scene and index < len(scene["candidates"]):
                measured = scene["candidates"][index].get("image_axis_deg")
            error = (
                None
                if measured is None or event.get("axis_deg") is None
                else abs(math.remainder(event["axis_deg"] - measured, 180))
            )
            selections.append({"candidate_index": index, "axis_error_deg": error})
        else:
            require(False, "Invalid selected candidate")
    if driver == "astra-grasp":
        require(len(advice) <= 1, "Grasp-only run made multiple reviews")
        for event in advice:
            context = json.dumps(event.get("context", {}))
            require(
                "axis_deg" not in context and "heading_rad" not in context,
                "Measured axis was sent to grasp-only model",
            )
        require(
            all(
                selection["axis_error_deg"] is not None
                and selection["axis_error_deg"] <= 12
                for selection in selections
            ),
            "Selected axis differs",
        )
    commit = next((event for event in events if event["event"] == "commit"), None)
    require(bool(commit) == ("release" in requests), "Release commitment differs")
    carry = None
    if commit:
        lift = next(
            (
                event["stamp_ns"]
                for event in events
                if event["event"] == "capture" and event["stage"] == "lift"
            ),
            None,
        )
        require(lift is not None, "Missing lift image")
        if lift is not None:
            carry = (commit["stamp_ns"] - lift) / 1e9
            import numpy as np

            with np.load(folder / "truth.npz") as saved:
                physics = saved["physics"]
            held = physics[
                (physics[:, 0] >= lift / 1e9)
                & (physics[:, 0] <= commit["stamp_ns"] / 1e9)
            ]
            require(
                bool(len(held)) and bool(held[:, 10].all()),
                "Grasp not retained through commitment",
            )
    metrics = {
        "outcome": result["outcome"],
        "contained": truth["contained"],
        "calls": len(advice),
        "jobs": audit["jobs"],
        "samples": audit["samples"],
        "overruns": truth["overruns"],
        "lifted": truth["lifted_between_fingers"],
        "replans": result["replans"],
        "interruptions": result["feedback_interruptions"],
        "inference_s": result["timing_s"]["inference"],
        "execution_s": audit["execution_s"],
        "application_s": audit["application_s"],
        "cycle_s": audit["through_shutdown_s"],
        "carry_s": carry,
        "settled_ms": truth["settled_ms"],
        "crossing_mm": mm(result["crossing_error_m"]),
        "resting_mm": mm(result["landing_error_m"]),
        "selections": selections,
        "selected_pill": truth.get("case_data", {}).get("selected_pill"),
        "case_data": truth.get("case_data", {}),
        "scene_assessment": next(
            (e["scene_assessment"] for e in advice if e.get("scene_assessment")), None
        ),
        "stages": requests,
        "errors": errors,
    }
    return metrics, ids


def compare(output, *, suites=None):
    """Inspect existing evidence only. Exclude failed or unmatched timing pairs."""
    benchmark = suites is None
    if benchmark:
        suites = {
            driver: output / "measurements" / driver
            for driver in DRIVERS
            if (output / "measurements" / driver).is_dir()
            or (output / f"{driver}-exit.json").is_file()
        }
    if not suites:
        raise ValueError("No driver measurements found")
    settings, rows, suite_info, response_ids = {}, {}, {}, []
    for driver, directory in suites.items():
        issues = []
        try:
            settings[driver] = read(directory / "settings.json")
            require_driver = settings[driver].get("driver", "local") == driver
            if not require_driver:
                issues.append("Driver setting differs")
            for name, expected in settings[driver].get("sha256", {}).items():
                source = output / "source" / name
                if (benchmark or driver != "local") and (
                    not source.is_file() or digest(source) != expected
                ):
                    issues.append(f"Source digest differs: {name}")
            summary = read(directory / "summary.json")
        except (OSError, ValueError, KeyError) as exc:
            suite_info[driver] = {
                "passed": False,
                "issues": [f"{type(exc).__name__}: {exc}"],
                "cases": [],
            }
            continue
        runs = summary["runs"]
        names = [row["case"] for row in runs]
        expected = list(settings[driver]["expected"])
        if names != expected or len(names) != len(set(names)):
            issues.append("Case list differs from settings")
        if not summary["unchanged"]:
            issues.append("Source or runtime changed during checks")
        if summary["passed"] != (
            summary["unchanged"]
            and names == expected
            and all(row["pass"] for row in runs)
        ):
            issues.append("Suite pass flag is inconsistent")
        for run_row in runs:
            name = run_row["case"]
            entry = {"passed": bool(run_row["pass"]), "issue": run_row.get("issue")}
            try:
                metrics, ids = case_data(directory / name, driver)
                response_ids.extend(ids)
                entry.update(metrics)
                entry["fixture"] = read(directory / name / "fixture.json")
                entry["calibration"] = read(directory / name / "calibration.json")
                entry["passed"] &= not metrics["errors"]
            except (OSError, ValueError, KeyError, StopIteration) as exc:
                entry.update(passed=False, errors=[f"{type(exc).__name__}: {exc}"])
            rows.setdefault(name, {})[driver] = entry
        evidence = directory / "evidence.json"
        if evidence.is_file():
            for name, expected_digest in read(evidence).items():
                if (
                    not (directory / name).is_file()
                    or digest(directory / name) != expected_digest
                ):
                    issues.append(f"Evidence digest differs: {name}")
        corrected = directory / "corrected/result.json"
        correction = directory / "miss/next.json"
        if (
            corrected.is_file()
            and correction.is_file()
            and read(correction)["offset_m"] != read(corrected)["correction_m"]
        ):
            issues.append("Miss correction was not carried forward")
        metrics = [
            row[driver]
            for row in rows.values()
            if driver in row and "cycle_s" in row[driver]
        ]
        totals = {
            field: sum(row[field] for row in metrics)
            for field in (
                "calls",
                "jobs",
                "inference_s",
                "execution_s",
                "application_s",
                "cycle_s",
                "contained",
                "overruns",
            )
        }
        suite_info[driver] = {
            "passed": bool(
                summary["passed"]
                and not issues
                and all(rows[name][driver]["passed"] for name in names)
            ),
            "issues": issues,
            "cases": names,
            "totals": totals,
            "mean_cycle_s": statistics.mean(row["cycle_s"] for row in metrics)
            if metrics
            else None,
        }
    global_issues = (
        []
        if len(response_ids) == len(set(response_ids))
        else ["Repeated model response IDs"]
    )
    pairs = {}
    for baseline, candidate in itertools.combinations(suites, 2):
        if baseline == "astra-grasp":
            baseline, candidate = candidate, baseline
        reasons = list(global_issues)
        for field in (
            "expected",
            "sha256",
            "assembly_sha256",
            "server_sha256",
            "versions",
        ):
            if settings.get(baseline, {}).get(field) != settings.get(candidate, {}).get(
                field
            ):
                reasons.append(f"Settings differ: {field}")
        matched, excluded = [], {}
        for name, variants in rows.items():
            a, b = variants.get(baseline), variants.get(candidate)
            why = list(reasons)
            if not a or not b:
                why.append("Missing case")
            elif not a["passed"] or not b["passed"]:
                why.append("Case did not pass")
            else:
                for field in (
                    "fixture",
                    "calibration",
                    "outcome",
                    "contained",
                    "stages",
                    "selected_pill",
                ):
                    if a.get(field) != b.get(field):
                        why.append(f"Case differs: {field}")
            if suite_info[baseline]["issues"] or suite_info[candidate]["issues"]:
                why.append("Suite evidence issue")
            if why:
                excluded[name] = why
            else:
                matched.append(name)
        a_total = sum(rows[name][baseline]["cycle_s"] for name in matched)
        b_total = sum(rows[name][candidate]["cycle_s"] for name in matched)
        differences = [
            rows[name][baseline]["cycle_s"] - rows[name][candidate]["cycle_s"]
            for name in matched
        ]
        pairs[f"{baseline}_vs_{candidate}"] = {
            "baseline": baseline,
            "candidate": candidate,
            "matched_cases": matched,
            "excluded_cases": excluded,
            "baseline_cycle_s": a_total,
            "candidate_cycle_s": b_total,
            "saved_cycle_s": a_total - b_total if matched else None,
            "saved_cycle_pct": 100 * (1 - b_total / a_total) if a_total else None,
            "mean_paired_s": statistics.mean(differences) if differences else None,
            "median_paired_s": statistics.median(differences) if differences else None,
        }
    return {
        "passed": not global_issues
        and all(suite["passed"] for suite in suite_info.values()),
        "issues": global_issues,
        "suites": suite_info,
        "cases": rows,
        "pairs": pairs,
    }


def write_comparison(output, report):
    index = 0
    while True:
        stem = "comparison" + (f"-{index:03d}" if index else "")
        path = output / f"{stem}.json"
        if not path.exists() and not (output / f"{stem}.csv").exists():
            break
        index += 1
    save(path, report)
    with (output / f"{stem}.csv").open("x", newline="") as stream:
        fields = [
            "case",
            "driver",
            "passed",
            "outcome",
            "calls",
            "jobs",
            "inference_s",
            "execution_s",
            "application_s",
            "cycle_s",
            "carry_s",
            "contained",
            "selected_pill",
            "errors",
        ]
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        for case, variants in report["cases"].items():
            for driver, values in variants.items():
                writer.writerow(dict(values, case=case, driver=driver))
    print(path, flush=True)
    return path


def main(argv=None, *, source_default=REPO, reference_default=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    execute = sub.add_parser("run", help="Run checks from a new source snapshot")
    execute.add_argument("--output-root", required=True, type=Path)
    execute.add_argument("--source-root", type=Path, default=source_default)
    execute.add_argument(
        "--drivers",
        type=drivers,
        default=list(DEFAULT_DRIVERS),
        help="Comma-separated drivers",
    )
    execute.add_argument("--cases", help="Comma-separated cases, in execution order")
    execute.add_argument("--model", default="gpt-6.3-astra")
    execute.add_argument("--reference-settings", type=Path, default=reference_default)
    inspect = sub.add_parser(
        "compare", help="Compare saved measurements without starting a process"
    )
    inspect.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == "compare":
        report = compare(args.output_root)
        write_comparison(args.output_root, report)
        return 0 if report["passed"] else 1
    return (
        0
        if run(
            args.output_root,
            source=args.source_root,
            selected=args.drivers,
            model=args.model,
            reference=args.reference_settings,
            cases=args.cases,
        )
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
