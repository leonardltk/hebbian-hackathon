"""Run fixed local integration checks. No remote model, robot, or optimization."""

import argparse
import asyncio
import hashlib
import json
import math
from importlib.metadata import version
from pathlib import Path

from ..physics import ROOT, XML_SHA
from ..trials.server import SERVER
from ..trials.verify import lines
from .decisions import Correction, Outcome
from .journal import save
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
}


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


def assess(name, run, initial_error=None):
    r = run["result"]
    evaluation = run["evaluation"]
    expected = EXPECTED[name]
    if r["retries"] or r["reviews"] or r["jobs"] != r["verified_jobs"]:
        return False
    if expected and r["outcome"] != expected:
        return False
    if name not in ("nominal", "rotated") and not evaluation["injection"]:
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


async def checks(output):
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    original = manifest()
    save(output / "settings.json", original)
    results = []
    initial_error = None
    for name in EXPECTED:
        folder = output / name
        case = "miss" if name == "corrected" else name
        memory = None
        if name == "corrected":
            if initial_error is None:
                results.append(
                    {
                        "case": name,
                        "pass": False,
                        "issue": "No valid preceding crossing",
                    }
                )
                break
            memory = Correction(
                **json.loads((output / "miss" / "next.json").read_text())
            )
        try:
            run = await simulate(folder, case, memory=memory)
            row = {
                "case": name,
                "pass": assess(name, run, initial_error),
                **run["audit"],
                "crossing_error_m": run["result"]["crossing_error_m"],
                "correction_m": run["result"]["correction_m"],
                "issue": run["result"]["issue"],
            }
            if name == "miss" and row["pass"]:
                initial_error = math.hypot(*row["crossing_error_m"])
            if name == "interrupted":
                timeline = [
                    event["event"]
                    for event in lines(folder / "events.jsonl")
                    if event["stage"] == "lift"
                ]
                row["pass"] &= timeline.count("accepted") == 1 and timeline.index(
                    "wait_interrupted"
                ) < timeline.index("inspection") < timeline.index(
                    "verified"
                ) < timeline.index("reconciled")
        except Exception as exc:  # noqa: BLE001 - Retain every independent check and never retry it.
            row = {"case": name, "pass": False, "issue": f"{type(exc).__name__}: {exc}"}
        results.append(row)
        print(json.dumps(row), flush=True)
        with (output / "cases.jsonl").open("a") as stream:
            print(json.dumps(row), file=stream)
    unchanged = manifest() == original
    passed = (
        unchanged
        and len(results) == len(EXPECTED)
        and all(row["pass"] for row in results)
    )
    save(
        output / "summary.json",
        {"passed": passed, "unchanged": unchanged, "runs": results},
    )
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    raise SystemExit(0 if asyncio.run(checks(parser.parse_args().output)) else 1)
