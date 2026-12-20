"""Replay the local evidence without initializing cameras, RUA or a simulation."""

import argparse
import json
from pathlib import Path

import numpy as np
from hebbian_rua.client.contract.server_api import JobCompiled, JobRun

from ..trials.jobs import check_plan, check_result
from ..trials.verify import lines, raw_cycles, require
from ..trials.vision import Camera
from .decisions import Correction, Outcome, Sample, SimpleDecisions
from .perception import Perception
from .sensors import Frame, TaskGeometry


def check_cycles(samples, cycles):
    """Match complete, consecutive command/feedback pairs, including stationary holds."""
    trace = np.asarray([row[2] + row[3] for row in cycles])
    require(len(samples) > 0 and len(trace) >= len(samples), "No complete samples")
    require(
        np.allclose(np.diff(samples[:, 0]), 0.020, atol=1e-9, rtol=0),
        "Missing plant tick",
    )
    for i in range(len(trace) - len(samples) + 1):
        if np.allclose(trace[i : i + len(samples)], samples[:, 1:], atol=1e-9, rtol=0):
            return cycles[i][0]
    raise ValueError("The plant does not match the ordered RUA controller trace")


def check_jobs(folder, events, cycles):
    jobs = (
        list(lines(folder / "jobs.jsonl")) if (folder / "jobs.jsonl").is_file() else []
    )
    stages = {}
    identifiers = set()
    lookup = {r[1]: r[3] for r in cycles}
    kinds = (
        "request",
        "compilation",
        "submission",
        "accepted",
        "controller",
        "verified",
        "settled",
        "capture",
        "state",
    )
    for obj in jobs:
        stage = obj["stage"]
        rows = [e for e in events if e["stage"] == stage and e["event"] in kinds]
        require(
            tuple(e["event"] for e in rows) == kinds,
            f"Incomplete job evidence for {stage}",
        )
        request, comp, submitted, accepted, admission, held, settled, capture, state = (
            rows
        )
        job = JobRun.model_validate(obj["job"])
        artifact = JobCompiled.model_validate(comp["plan"]).artifact
        require(
            job.id == accepted["job_id"] == held["job_id"] == admission["job_id"]
            and submitted["compilation_id"] == artifact.compilation_id,
            "Mismatched request or job",
        )
        action = job.requested_steps[0].arms["arm"]
        # The SDK and server can differ in the final decimal place after JSON.
        # Check both versions against the compiled artifact at the SDK tolerance.
        requested = type(action).model_validate(request["action"])
        check_plan(artifact, "arm", requested)
        check_plan(artifact, "arm", action)
        rec = check_result(job, "arm", action, artifact.compilation_id)
        require(
            rec.command.model_dump(mode="json") == admission["admitted"]
            and rec.phase.achieved.model_dump(mode="json") == admission["achieved"],
            "Inconsistent goal or feedback log",
        )
        require(
            rec.command_id
            == held["command_id"]
            == state["command_id"]
            == admission["command_id"],
            "Hold mismatch",
        )
        keys = {job.id, submitted["operation_id"], rec.command_id}
        require(
            not (keys & identifiers) and stage not in stages, "Repeated job or command"
        )
        identifiers.update(keys)
        start = int(rec.accepted_unix_nano)
        finish = int(rec.phase.completion.finished_unix_nano)
        require(
            start
            < finish
            < int(held["held_ns"])
            < int(settled["settled_ns"])
            <= state["feedback_ns"],
            "Unordered completion, settling or post-motion feedback",
        )
        require(
            finish in lookup
            and np.allclose(
                lookup[finish], rec.phase.achieved.joints, atol=1e-9, rtol=0
            ),
            "Achieved joints not present at controller completion",
        )
        require(
            capture["unix_ns"] > settled["unix_ns"]
            and (folder / capture["file"]).is_file(),
            "Missing post-motion image",
        )
        if stages:
            require(start > list(stages.values())[-1][1], "Overlapping commands")
        stages[stage] = (start, finish)
    require(
        len(stages) == sum(e["event"] == "accepted" for e in events),
        "Missing accepted job",
    )
    return stages


def check_images(folder, events, config, result):
    geom = TaskGeometry(**config["geometry"])
    cameras = {k: Camera(**v) for k, v in config["cameras"].items()}
    see = Perception(cameras, geom)
    checks = SimpleDecisions(geom)
    captured = {}
    stamps = {}
    for e in events:
        if e["event"] != "capture":
            continue
        group = "flight" if e["stage"] == "flight" else "settled"
        path = folder / e["file"]
        stamp = e["stamp_ns"]
        require(
            stamp > stamps.get(group, 0) and stamp not in captured and path.is_file(),
            "Stale or missing frame",
        )
        stamps[group] = stamp
        captured[stamp] = path

    def frame(stamp):
        with np.load(captured[stamp]) as raw:
            f = Frame(stamp, dict(raw))
        f.check(cameras, 0)
        return f

    samples = []
    flight = []
    for e in events:
        if e["event"] != "objects":
            continue
        f = frame(e["stamp_ns"])
        xyz = see.spatial(
            f, near=e["pill_m"] if e["stage"].startswith("locate") else None
        )
        cup = see.target(f)
        require(
            np.allclose(xyz, e["pill_m"], atol=1e-8, rtol=0)
            and np.allclose(cup, e["cup_m"], atol=1e-8, rtol=0),
            "Image measurements differ from audit",
        )
        sample = Sample(f.stamp_ns, xyz, cup)
        if e["stage"] in ("withdraw", "landing_0", "landing_1"):
            samples.append(sample)
        elif e["stage"] == "flight":
            flight.append(sample)
    target = result["committed_target_m"]
    if result["outcome"] in (Outcome.PLACED, Outcome.MISSED):
        require(
            checks.landing(samples, target) == result["outcome"],
            "Visual landing did not replay",
        )
    if result["crossing_error_m"] is not None:
        require(
            checks.crossing_error(flight, target) == tuple(result["crossing_error_m"]),
            "Release track differs",
        )
    start = next(e for e in events if e["event"] == "start")
    expected = Correction(**start["memory"]).learn(
        Outcome(result["outcome"]), result["crossing_error_m"]
    )
    actual = Correction(**json.loads((folder / "next.json").read_text()))
    require(
        actual.calibration == expected.calibration == config["id"]
        and tuple(actual.offset_m)
        == tuple(expected.offset_m)
        == tuple(result["correction_m"]),
        "Invalid correction",
    )
    return len(captured)


def audit(folder):
    config = json.loads((folder / "calibration.json").read_text())
    result = json.loads((folder / "result.json").read_text())
    events = list(lines(folder / "events.jsonl"))
    cycles, _ = raw_cycles(folder / "controller")
    with np.load(folder / "truth.npz") as truth:
        samples = truth["commands"]
        rows = truth["physics"]
    first = check_cycles(samples, cycles)
    stages = check_jobs(folder, events, cycles)
    images = check_images(folder, events, config, result)
    require(
        len(stages) == result["jobs"] == result["verified_jobs"]
        and images == result["captures"],
        "Inconsistent action total",
    )
    require(
        len(rows) > 0 and np.allclose(np.diff(rows[:, 0]), 0.001, rtol=0, atol=1e-9),
        "Missing physics tick",
    )
    settled = bool(len(rows) >= 150 and rows[-150:, 11].all())
    require(result["outcome"] != Outcome.PLACED or settled, "False placement")
    require(result["outcome"] != Outcome.MISSED or not settled, "False miss")
    if result["pick_verified"]:
        require(
            ((rows[:, 3] > 0.04) & (rows[:, 10] > 0)).any(),
            "No simulated two-finger lift",
        )
    if result["outcome"] == Outcome.LOST:
        require(
            "release" not in stages and not rows[-1, 10],
            "Grasp loss did not stop release",
        )
    times = list(stages.values())
    return {
        "jobs": len(stages),
        "images": images,
        "samples": len(samples),
        "first_controller_cycle": first,
        "contained": settled,
        "job_interval_s": (times[-1][1] - times[0][0]) * 1e-9 if times else None,
        "execution_s": sum((b - a) * 1e-9 for a, b in times),
        "outcome": result["outcome"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    for directory in parser.parse_args().directories:
        print(directory, json.dumps(audit(directory)))
