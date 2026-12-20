"""Replay the local evidence without initializing cameras, RUA or a simulation."""

import argparse
import json
import math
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
    if len(samples) == 0:
        return None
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
    selected = None
    for e in events:
        if e["event"] == "selection":
            views = see.candidates(frame(e["stamp_ns"]))
            selected = views[e["candidate_index"]]
            require(
                np.allclose(selected.xy, e["xy_m"], atol=1e-8, rtol=0),
                "Replayed selection differs",
            )
            see.track_selected(views, selected)
        if e["event"] != "objects":
            continue
        f = frame(e["stamp_ns"])
        # Older recordings used the prior only for the first localization.
        near = e["pill_m"] if e["stage"].startswith("locate") else None
        if e.get("support_prior_m") is not None:
            require(
                selected is not None
                and (e["stage"].startswith("locate") or e["stage"] == "lower"),
                "Unexpected support prior",
            )
            near = e["support_prior_m"]
            require(
                math.dist(near, (*selected.xy, geom.support_z + geom.radius)) < 0.003,
                "Support prior changed identity",
            )
        xyz = see.spatial(f, near=near)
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
        pills = truth.get("pills", None)
        support = truth.get("support", None)
        rest = truth.get("distractor_rest", None)
    first = check_cycles(samples, cycles)
    stages = check_jobs(folder, events, cycles)
    require(len(samples) > 0 or not stages, "Jobs have no plant command samples")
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
    case_data = {}
    fixture = json.loads((folder / "fixture.json").read_text())
    if fixture["case"] == "clustered":
        selections = [e for e in events if e["event"] == "selection"]
        require(
            pills is not None and len(pills) == 3 and len(selections) <= 1,
            "Missing three-object evidence",
        )
        selected = 0
        selection_matches = False
        if selections:
            distances = np.linalg.norm(pills[:, 0, 1:3] - selections[0]["xy_m"], axis=1)
            selected = int(np.argmin(distances))
            selection_matches = bool(distances[selected] < 0.005)
            require(
                selection_matches and np.array_equal(rows, pills[selected]),
                "Selected object does not match physics evidence",
            )
        else:
            require(
                not stages and not result["pick_verified"],
                "Motion has no object selection evidence",
            )
        scored = []
        for i, pill in enumerate(pills):
            require(
                len(pill) == len(rows)
                and np.allclose(pill[:, 0], rows[:, 0], atol=1e-9, rtol=0),
                "Unmatched object physics ticks",
            )
            scored.append(
                {
                    "name": ("pill", "pill_other", "pill_third")[i],
                    "selected": i == selected,
                    "initial_xy_m": fixture["pills_xy_m"][i],
                    "final_m": pill[-1, 1:4].tolist(),
                    "contained": bool(len(pill) >= 150 and pill[-150:, 11].all()),
                    "on_support": bool(len(support) >= 150 and support[-150:, i].all()),
                    "lifted": bool(((pill[:, 3] > 0.04) & (pill[:, 10] > 0)).any()),
                }
            )
        others = [pill for pill in scored if not pill["selected"]]
        case_data = {
            "selected_pill": scored[selected]["name"],
            "selection_matches_initial": selection_matches,
            "selected_contained": settled,
            "unselected_on_support": all(pill["on_support"] for pill in others),
            "unselected_lifted": any(pill["lifted"] for pill in others),
            "unselected_contained": any(pill["contained"] for pill in others),
            "pills": scored,
        }
        require(
            result["outcome"] != Outcome.PLACED
            or (
                case_data["unselected_on_support"]
                and not case_data["unselected_lifted"]
                and not case_data["unselected_contained"]
            ),
            "Placement disturbed another capsule",
        )
    elif fixture["case"] in ("multiple", "distractors"):
        selections = [e for e in events if e["event"] == "selection"]
        require(
            len(selections) <= 1 and pills is not None and len(pills) == 2,
            "Missing two-object evidence",
        )
        selected = 0
        selection_matches = False
        if selections:
            selection = selections[0]
            distances = np.linalg.norm(pills[:, 0, 1:3] - selection["xy_m"], axis=1)
            selected = int(np.argmin(distances))
            selection_matches = bool(distances[selected] < 0.005)
            require(
                selection_matches and np.array_equal(rows, pills[selected]),
                "Selected object does not match physics evidence",
            )
        else:
            require(
                not stages and not result["pick_verified"],
                "Motion has no object selection evidence",
            )
        other = pills[1 - selected]
        other_support = bool(len(support) >= 150 and support[-150:, 1 - selected].all())
        other_lifted = bool(((other[:, 3] > 0.04) & (other[:, 10] > 0)).any())
        case_data = {
            "selected_pill": ("pill", "pill_other")[selected],
            "selection_matches_initial": selection_matches,
            "selected_contained": settled,
            "unselected_on_support": other_support,
            "unselected_lifted": other_lifted,
            "unselected_contained": bool(len(other) >= 150 and other[-150:, 11].all()),
        }
        if fixture["case"] == "distractors":
            require(
                selected == 0 and rest is not None, "Missing table distractor evidence"
            )
            other_support = bool(len(rest) >= 150 and rest[-150:].all())
            case_data["distractor_on_table"] = other_support
            case_data["distractor_displacement_m"] = float(
                np.linalg.norm(other[-1, 1:3] - other[0, 1:3])
            )
            require(
                case_data["distractor_displacement_m"] < 0.003, "Table distractor moved"
            )
        require(
            result["outcome"] != Outcome.PLACED
            or (
                other_support
                and not other_lifted
                and not case_data["unselected_contained"]
            ),
            "Placement disturbed the unselected pill",
        )
    elif fixture["case"] == "occluded":
        require(
            not stages
            and not result["pick_verified"]
            and not result["committed_target_m"],
            "Occluded view allowed motion",
        )
        require(
            not any(
                e["event"] in ("request", "submission", "accepted", "commit")
                for e in events
            ),
            "Submission after occlusion",
        )
    elif fixture["case"] == "during_inference":
        injections = [e for e in events if e["event"] == "disturbance"]
        starts = [
            e
            for e in events
            if e["event"] == "inference_start" and e.get("task") == "pick_and_verify"
        ]
        ends = [
            e
            for e in events
            if e["event"] == "inference_end" and e.get("task") == "pick_and_verify"
        ]
        injected = len(injections) == len(starts) == len(ends) == 1
        inside = (
            injected
            and starts[0]["unix_ns"] < injections[0]["unix_ns"] < ends[0]["unix_ns"]
        )
        after = [
            e for e in events if injected and e["unix_ns"] > injections[0]["unix_ns"]
        ]
        case_data = {
            "injected": injected,
            "injected_during_selection": bool(inside),
            "motion_submissions_after_injection": sum(
                e["event"] == "submission" for e in after
            ),
            "confirmation_after_injection": any(
                e["event"] == "capture" and e["stage"] == "locate_confirm"
                for e in after
            ),
            "inference_kind": "local_observation_gap"
            if starts and starts[0].get("local")
            else "model",
        }
        require(
            not inside
            or not any(
                e["event"] in ("request", "submission", "accepted") for e in after
            ),
            "Motion followed the stale selection",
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
        "case_data": case_data,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    for directory in parser.parse_args().directories:
        print(directory, json.dumps(audit(directory)))
