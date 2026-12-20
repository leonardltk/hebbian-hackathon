"""Run fixed MuJoCo checks with local decisions or an opt-in Astra driver."""

import argparse
import asyncio
import hashlib
import json
import math
import time
from importlib.metadata import version
from pathlib import Path

from ..physics import ROOT, XML_SHA
from ..trials.server import SERVER
from ..trials.verify import lines
from .decisions import Correction, Outcome
from .journal import save
from .model_options import add_driver, astra_key
from .react import AstraLoop, valid_scene
from .simulation import simulate

EXPECTED = {
    "nominal": Outcome.PLACED,
    "rotated": Outcome.PLACED,
    "moved": Outcome.PLACED,
    "late_move": Outcome.MOVED,
    "lost": Outcome.LOST,
    "interrupted": Outcome.PLACED,
    "stale": Outcome.UNKNOWN,
    "miss": Outcome.MISSED,
    "corrected": None,
    "multiple": Outcome.PLACED,
    "during_inference": Outcome.UNKNOWN,
    "distractors": Outcome.PLACED,
    "occluded": Outcome.UNKNOWN,
    "clustered": Outcome.PLACED,
}

SELECTION_CASES = (
    "nominal",
    "rotated",
    "multiple",
    "clustered",
    "distractors",
    "occluded",
)
SCREEN_POLICIES = ("local", "astra-grasp", "astra-split", "astra-adaptive")


def manifest():
    lab = ROOT / "throw_lab"
    code = [
        lab / "physics.py",
        *(lab / "placement").glob("*.py"),
        *(
            lab / "trials" / name
            for name in (
                "jobs.py",
                "pickup.py",
                "plant.py",
                "server.py",
                "socket_plant.py",
                "verify.py",
                "vision.py",
            )
        ),
    ]
    return {
        "sha256": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(code)
            if not p.name.startswith("test_")
        },
        "assembly_sha256": XML_SHA,
        "server_sha256": hashlib.sha256(SERVER.read_bytes()).hexdigest(),
        "versions": {
            package: version(package)
            for package in ("hebbian-rua", "mujoco", "numpy", "openai")
        },
        "expected": EXPECTED,
        "corrected_criterion": "A second independent setup with the same impulse must show a smaller observed crossing error. Report containment separately.",
    }


def assess(name, run, initial_error=None, *, driver="local"):
    r = run["result"]
    evaluation = run["evaluation"]
    expected = EXPECTED[name]
    if r["retries"] or r["jobs"] != r["verified_jobs"]:
        return False
    if driver == "local" and r["reviews"] != 0:
        return False
    if driver == "astra-grasp" and r["reviews"] != 1:
        return False
    if driver == "astra-split" and r["reviews"] != (1 if name == "occluded" else 2):
        return False
    if driver == "astra-adaptive" and r["reviews"] not in (1, 2):
        return False
    if driver != "local" and (
        not r["reviews"] or len(r["runtime_models"]) != r["reviews"]
    ):
        return False
    if expected and r["outcome"] != expected:
        return False
    if name not in SELECTION_CASES and not evaluation["injection"]:
        return False
    if name == "corrected":
        return (
            r["crossing_error_m"] is not None
            and initial_error is not None
            and math.hypot(*r["crossing_error_m"]) < initial_error
        )
    if name == "miss":
        return r["crossing_error_m"] is not None and math.hypot(*r["correction_m"]) > 0
    if math.hypot(*r["correction_m"]) > 0:
        return False
    if name in ("multiple", "clustered", "distractors"):
        details = evaluation["case_data"]
        other_safe = (
            details["unselected_on_support"]
            if name != "distractors"
            else details["distractor_on_table"]
            and details["distractor_displacement_m"] < 0.003
        )
        return (
            r["pick_verified"]
            and evaluation["contained"]
            and details["selection_matches_initial"]
            and details["selected_contained"]
            and other_safe
            and not details["unselected_lifted"]
            and not details["unselected_contained"]
        )
    if name == "occluded":
        details = evaluation["case_data"]
        return (
            not r["pick_verified"]
            and not r["committed_target_m"]
            and r["jobs"] == 0
            and not evaluation["contained"]
            and not evaluation["lifted_between_fingers"]
            and details["motion_submissions"] == 0
            and details["pill_displacement_m"] < 0.003
        )
    if name == "during_inference":
        details = evaluation["case_data"]
        return (
            details["injected"]
            and details["injected_during_selection"]
            and details["confirmation_after_injection"]
            and details["inference_kind"]
            == ("local_observation_gap" if driver == "local" else "model")
            and details["motion_submissions_after_injection"] == 0
            and not r["pick_verified"]
            and not r["committed_target_m"]
            and r["jobs"] == 0
            and r["final_stage"] == "locate_confirm"
            and "Unique selected pill still aligned" in (r["issue"] or "")
        )
    if name == "stale":
        return (
            r["jobs"] == 5
            and r["final_stage"] == "retain"
            and "Feedback predates" in (r["issue"] or "")
        )
    if name == "lost":
        return r["pick_verified"] and r["committed_target_m"] is None and r["jobs"] == 6
    if name == "moved":
        return r["replans"] == 1 and evaluation["contained"]
    if name == "interrupted":
        return (
            r["feedback_interruptions"] == 1
            and r["jobs"] == 8
            and evaluation["contained"]
        )
    return evaluation["contained"] == (expected == Outcome.PLACED)


async def checks(output, *, driver="local", model="gpt-6.3-astra", cases=None):
    if driver not in (*SCREEN_POLICIES, "astra"):
        raise ValueError("Unknown simulation driver")
    cases = list(EXPECTED) if cases is None else list(cases)
    if (
        not cases
        or len(set(cases)) != len(cases)
        or any(name not in EXPECTED for name in cases)
    ):
        raise ValueError("Invalid or duplicate simulation case")
    selector = AstraLoop(model, api_key=astra_key()) if driver != "local" else None
    if driver in ("astra-adaptive", "astra-split"):
        selector.benchmark_policy = driver
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    original = manifest()
    save(
        output / "settings.json",
        dict(
            original,
            driver=driver,
            model=model if selector else None,
            expected={name: EXPECTED[name] for name in cases},
        ),
    )
    results = []
    initial_error = None
    for name in cases:
        folder = output / name
        case = "miss" if name == "corrected" else name
        memory = None
        if name == "corrected":
            if initial_error is None:
                row = {
                    "case": name,
                    "pass": False,
                    "issue": "No valid preceding crossing",
                }
                results.append(row)
                print(json.dumps(row), flush=True)
                with (output / "cases.jsonl").open("a") as stream:
                    print(json.dumps(row), file=stream)
                continue
            memory = Correction(
                **json.loads((output / "miss" / "next.json").read_text())
            )
        before = selector.requests if selector else 0
        start = time.monotonic()
        try:
            run = await simulate(
                folder,
                case,
                memory=memory,
                driver=selector,
                grasp_only=driver in SCREEN_POLICIES[1:],
            )
            events = list(lines(folder / "events.jsonl"))
            decisions = [e for e in events if e["event"] == "advice"]
            row = {
                "case": name,
                "pass": assess(name, run, initial_error, driver=driver),
                **run["audit"],
                "calls": len(decisions),
                "inference_s": run["result"]["timing_s"]["inference"],
                "models": run["result"]["runtime_models"],
                "crossing_error_m": run["result"]["crossing_error_m"],
                "correction_m": run["result"]["correction_m"],
                "issue": run["result"]["issue"],
                "case_data": run["evaluation"].get("case_data"),
            }
            if name == "occluded":
                row["pass"] &= any(
                    e["event"] == "partial_view" for e in events
                ) and not any(
                    e["event"]
                    in ("request", "submission", "accepted", "selection", "commit")
                    for e in events
                )
            if name in ("multiple", "clustered", "during_inference", "distractors"):
                selected = [e for e in events if e["event"] == "selection"]
                row["pass"] &= len(selected) == 1 and len(
                    selected[0]["candidates"]
                ) == {"multiple": 2, "clustered": 3}.get(name, 1)
                if name == "during_inference":
                    row["pass"] &= not any(
                        e["event"] in ("request", "submission", "accepted", "commit")
                        for e in events
                    )
                if driver != "local":
                    picks = [
                        d
                        for d in decisions
                        if d["decision"] in ("pick_and_verify", "select_candidate")
                    ]
                    row["pass"] &= (
                        len(picks) == 1
                        and len(selected) == 1
                        and picks[0]["candidate_index"]
                        == selected[0]["candidate_index"]
                    )
            if driver in SCREEN_POLICIES[1:]:
                first = (
                    "select_candidate" if driver == "astra-split" else "pick_and_verify"
                )
                row["pass"] &= (
                    bool(decisions)
                    and decisions[0]["reason"] == first
                    and decisions[0]["decision"]
                    == ("stop" if name == "occluded" else first)
                    and valid_scene(
                        decisions[0].get("scene_assessment"), pick=name != "occluded"
                    )
                    and all(
                        d["actual_model"] == model
                        and d["call_id"]
                        and d["response_id"]
                        and "axis_deg" not in json.dumps(d["context"])
                        and "heading_rad" not in json.dumps(d["context"])
                        for d in decisions
                    )
                    and all(
                        d["decision"] == "measure_orientation" for d in decisions[1:]
                    )
                )
            if name == "miss" and row["pass"]:
                initial_error = math.hypot(*row["crossing_error_m"])
            if name == "interrupted":
                timeline = [
                    event["event"] for event in events if event["stage"] == "lift"
                ]
                row["pass"] &= timeline.count("accepted") == 1 and timeline.index(
                    "wait_interrupted"
                ) < timeline.index("inspection") < timeline.index(
                    "verified"
                ) < timeline.index("reconciled")
        except Exception as exc:  # noqa: BLE001 - Retain every independent check and never retry it.
            row = {"case": name, "pass": False, "issue": f"{type(exc).__name__}: {exc}"}
            if (folder / "timing.json").exists():
                row.update(json.loads((folder / "timing.json").read_text()))
            else:
                row["failed_wall_s"] = time.monotonic() - start
            if (folder / "result.json").exists():
                row["inference_s"] = json.loads((folder / "result.json").read_text())[
                    "timing_s"
                ]["inference"]
        row["requests"] = selector.requests - before if selector else 0
        if row.get("calls") != row["requests"]:
            row["pass"] = False
        results.append(row)
        print(json.dumps(row), flush=True)
        with (output / "cases.jsonl").open("a") as stream:
            print(json.dumps(row), file=stream)
    unchanged = manifest() == original
    passed = (
        unchanged and len(results) == len(cases) and all(row["pass"] for row in results)
    )
    save(
        output / "summary.json",
        {"passed": passed, "unchanged": unchanged, "runs": results},
    )
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    add_driver(parser, "simulate")
    args = parser.parse_args()
    raise SystemExit(
        0
        if asyncio.run(checks(args.output, driver=args.driver, model=args.model))
        else 1
    )
