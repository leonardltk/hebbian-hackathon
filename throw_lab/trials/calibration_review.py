"""Audit a completed one-throw rehearsal from saved local files only."""

import argparse
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np
from hebbian_rua.client.contract.server_api import JobCompiled, JobRun

from ..physics import CUP_RADIUS, RADIUS, RIM, SEGMENT, make_model
from .jobs import check_plan, check_result
from .plant import MIN_DWELL, OBSERVE_AFTER_SEPARATION
from .verify import execution_evidence, lines, raw_cycles, require


def jobs(folder):
    events = {(e["stage"], e["event"]): e for e in lines(folder / "events.jsonl")}
    require(("complete", "held") in events, "Incomplete rehearsal")
    for name in ("static_grasp", "grasp"):
        require(events[name, "observed"]["both_fingers"], "Missing grasp confirmation")
    runs = {}
    entries = []
    for obj in lines(folder / "jobs.jsonl"):
        stage = obj["stage"]
        require(stage not in runs, "Duplicate calibration command")
        run = runs[stage] = JobRun.model_validate(obj["job"])
        plan = JobCompiled.model_validate(events[stage, "compilation"]["plan"]).artifact
        action = run.requested_steps[0].arms["arm"]
        check_plan(plan, "arm", action)
        command = check_result(run, "arm", action, plan.compilation_id)
        verified = events[stage, "verified"]
        require(
            events[stage, "accepted"]["job_id"] == verified["job_id"] == run.id
            and command.command_id == verified["command_id"]
            and int(verified["held_ns"])
            > int(command.phase.completion.finished_unix_nano),
            "Missing fresh matching hold",
        )
        rec = command.command
        achieved = command.phase.achieved
        entries.append(
            {
                "stage": stage,
                "job_id": run.id,
                "command_id": command.command_id,
                "compilation_id": plan.compilation_id,
                "requested_joints_rad": action.goal.joints
                if action.kind == "move"
                else None,
                "admitted_joints_rad": getattr(rec, "destination_joints", None),
                "achieved_joints_rad": achieved.joints,
                "tool_m": achieved.position,
                "max_error_rad": achieved.joint_error_radians,
                "speed_cap_rad_s": rec.joint_speed,
                "pose_limited": bool(getattr(rec, "pose_limited", None)),
                "path_limited": bool(getattr(rec, "path_limited", None)),
                "controller_result": command.phase.completion.detail,
                "execution_s": verified["execution_s"],
                "verification_s": verified["verification_s"],
            }
        )
    require(
        list(runs)
        == [
            "entry",
            "dry_prepare",
            "dry_close",
            "dry_swing",
            "dry_return",
            "static_hover",
            "static_open",
            "static_close",
            "static_release",
            "static_return",
            "prepare",
            "open",
            "close",
            "swing",
            "empty_return",
        ],
        "Unexpected job sequence",
    )
    require(
        runs["dry_swing"].requested_steps == runs["swing"].requested_steps,
        "Dry and loaded swings must have identical RUA requests",
    )
    return runs, entries


def clearance(m, states, contacts, names):
    """Sample collision geometry every 10 ms. Check contacts at every substep."""
    d = mj.MjData(m)
    d.mocap_pos[0] = [0.36, -0.04, 0]
    pill = m.geom("pill").id
    table = m.geom("table").id
    moving = np.flatnonzero(
        (m.geom_bodyid > m.body("base_link").id) & (m.geom_bodyid < m.body("target").id)
    )
    cup = np.flatnonzero(m.geom_bodyid == m.body("target").id)
    collision = contacts[(contacts[:, 1] != pill) & (contacts[:, 2] != pill)]
    all_min = np.full(3, np.inf)
    all_max = -all_min
    result = {}
    for j, label in enumerate(names):
        indices = np.flatnonzero((states[:, 1] == j) & (states[:, 2] == 1))
        if not len(indices) or label in ("settle", "complete"):
            continue
        lo, hi = indices[0], indices[-1]
        actual = collision[(collision[:, 0] >= lo) & (collision[:, 0] <= hi)]
        contact_pairs = sorted({tuple(map(int, k)) for k in actual[:, 1:]})
        if len(actual):
            require(
                label == "entry"
                and all(
                    table in pair
                    and m.geom_dataid[max(pair)] >= 0
                    and m.mesh(m.geom_dataid[max(pair)]).name == "moving_finger"
                    for pair in contact_pairs
                ),
                f"Unexpected arm contact during {label}",
            )
        ground = gap = math.inf
        for i in np.unique(np.r_[indices[::10], hi]):
            d.qpos[:] = states[i, 3:16]
            mj.mj_forward(m, d)
            rotations = d.geom_xmat[moving].reshape(-1, 3, 3)
            centres = d.geom_xpos[moving] + np.einsum(
                "ijk,ik->ij", rotations, m.geom_aabb[moving, :3]
            )
            extents = np.einsum("ijk,ik->ij", abs(rotations), m.geom_aabb[moving, 3:])
            all_min = np.minimum(all_min, (centres - extents).min(axis=0))
            all_max = np.maximum(all_max, (centres + extents).max(axis=0))
            ground = min(
                ground,
                *(mj.mj_geomDistance(m, d, int(g), table, 1.0, None) for g in moving),
            )
            bounds = (
                np.linalg.norm(d.geom_xpos[moving, None] - d.geom_xpos[cup], axis=2)
                - m.geom_rbound[moving, None]
                - m.geom_rbound[cup]
            )
            for a, b in zip(*np.where(bounds < gap), strict=True):
                gap = min(
                    gap,
                    mj.mj_geomDistance(m, d, int(moving[a]), int(cup[b]), 1.0, None),
                )
        result[str(label)] = {
            "min_moving_link_to_table_m": ground,
            "min_arm_to_cup_m": gap,
            "arm_contact_geom_ids": contact_pairs,
            "last_contact_s": float(states[actual[-1, 0], 0] - states[lo, 0])
            if len(actual)
            else None,
        }
    return {
        "sample_period_s": 0.010,
        "contact_period_s": m.opt.timestep,
        "moving_link_aabb_m": [all_min.tolist(), all_max.tolist()],
        "stages": result,
    }


def audit_flight(folder, label, m, states, contacts):
    result = json.loads((folder / f"{label}.json").read_text())
    with np.load(folder / f"{label}.npz", allow_pickle=False) as archive:
        trace = archive["samples"]
        frames = archive["frames"]
    dt = m.opt.timestep
    offset = np.max(abs(states[:, 3:9] - trace[0, 7:13]), axis=1)
    first = int(offset.argmin())
    require(offset[first] < 1e-10, "Cannot align millisecond measurements to the plant")
    ticks = first + np.rint(trace[:, 0] / dt).astype(int)
    require(
        np.allclose(states[ticks, 3:9], trace[:, 7:13], atol=1e-9, rtol=0),
        "Joint feedback mismatch",
    )
    require(
        np.allclose(states[ticks, 9:12], trace[:, 13:16], atol=1e-9, rtol=0),
        "Capsule feedback mismatch",
    )
    require(
        np.allclose(
            states[first + np.arange(len(frames)) * 10, 9:12],
            frames[:, -1, :3],
            atol=1e-6,
            rtol=0,
        ),
        "Recorded visual poses differ from physical samples",
    )
    opening = np.flatnonzero(np.diff(trace[:, 6]) > 1e-7)[0] + 1
    jaw_time = float(trace[opening, 0])
    sep = first + round(result["separation_s"] / dt)
    end = sep + round(OBSERVE_AFTER_SEPARATION / dt)
    require(
        end < len(states) and jaw_time < result["separation_s"],
        "Incomplete flight window",
    )
    pill = m.geom("pill").id
    fingers = [
        i
        for i, g in enumerate(m.geom_dataid)
        if g >= 0 and m.mesh(g).name in ("fixed_finger", "moving_finger")
    ]
    collision = contacts[
        (contacts[:, 0] > first)
        & (contacts[:, 0] <= end)
        & ((contacts[:, 1] == pill) | (contacts[:, 2] == pill))
    ]
    other = np.where(collision[:, 1] == pill, collision[:, 2], collision[:, 1])
    on_fingers = np.isin(other, fingers)
    require(
        set(other[collision[:, 0] == first + 1]) >= set(fingers)
        and int(collision[on_fingers, 0].max()) == sep,
        "No two-finger grip or wrong separation timestamp",
    )
    positions = states[:, 9:12]
    height = RIM + RADIUS + SEGMENT
    crossing = sep + int(np.flatnonzero(positions[sep:end, 2] <= height)[0])
    before, after = positions[crossing - 1 : crossing + 1]
    fraction = (before[2] - height) / (before[2] - after[2])
    xy = before[:2] + fraction * (after[:2] - before[:2])
    require(
        np.allclose(result["crossing"], xy, rtol=0, atol=1e-8),
        "Rim-plane interpolation mismatch",
    )
    bottom = set(collision[other == m.geom("bottom").id, 0])
    settled = []
    for i in range(end - round(MIN_DWELL / dt) + 1, end + 1):
        axis = np.empty(3)
        mj.mju_rotVecQuat(axis, np.array([0.0, -SEGMENT, 0.0]), states[i - 1, 12:16])
        pos = positions[i - 1]
        delta = pos[:2] - (0.36, -0.04)
        inside = (
            max(np.linalg.norm(delta - axis[:2]), np.linalg.norm(delta + axis[:2]))
            + RADIUS
            <= CUP_RADIUS + 0.001
            and pos[2] + abs(axis[2]) + RADIUS < RIM
        )
        settled.append(
            i in bottom and inside and np.linalg.norm(states[i, 22:25]) < 0.025
        )
    require(
        all(settled) == (result["outcome"] == "hit"),
        "Independent final containment check disagrees",
    )
    require(
        np.allclose(result["final"], positions[end], rtol=0, atol=1e-8),
        "Final capsule measurement mismatch",
    )
    speed = float(np.linalg.norm(states[sep, 22:25]))
    require(abs(speed - result["velocity_m_s"]) < 1e-8, "Release velocity mismatch")
    require(all(np.isfinite(trace.ravel())), "Invalid controller sample")
    touch = int(collision[collision[:, 0] > sep, 0].min())
    return {
        "outcome": result["outcome"],
        "jaw_command_s": jaw_time,
        "separation_s": result["separation_s"],
        "jaw_to_separation_s": result["separation_s"] - jaw_time,
        "release_m": positions[sep].tolist(),
        "launch_velocity_m_s": states[sep, 22:25].tolist(),
        "speed_m_s": speed,
        "rim_plane_s": float((crossing - 1 - first + fraction) * dt),
        "rim_plane_xy_m": xy.tolist(),
        "first_touch_s": (touch - first) * dt,
        "first_touch_m": positions[touch - 1].tolist(),
        "final_m": positions[end].tolist(),
        "settled_ticks": int(sum(settled)),
        "dwell_s": result["dwell_s"],
        "scored_s": (end - first) * dt,
    }, trace


def review(folder):
    runs, entries = jobs(folder)
    m = make_model()
    cycles, stats = raw_cycles(folder / "controller")
    with np.load(folder / "physics.npz", allow_pickle=False) as data:
        states, contacts, names = data["states"], data["contacts"], data["stages"]
    require(
        np.allclose(np.diff(states[:, 0]), 0.001, atol=1e-9, rtol=0),
        "Missing physics steps",
    )
    drop, _ = audit_flight(folder, "drop", m, states, contacts)
    flight, trace = audit_flight(folder, "throw", m, states, contacts)
    cmd = runs["swing"].steps[0][0].record
    index = int(
        np.max(
            abs(trace[:, 7:12] - cmd.checkpoints[0].measured_joints), axis=1
        ).argmin()
    )
    score = {
        "controller_samples": len(trace),
        "open_waypoint_s": trace[index, 0],
        "open_command_s": flight["jaw_command_s"],
        "separation_s": flight["separation_s"],
    }
    matched = execution_evidence(
        trace, cmd, score, cycles, {tuple(r[3]): i for i, r in enumerate(cycles)}
    )
    flight.update(
        waypoint_s=score["open_waypoint_s"],
        waypoint_joint_feedback_rad=cmd.checkpoints[0].measured_joints,
        waypoint_cycle=matched[0],
        finish_cycle=matched[1],
        matched_samples=len(trace),
    )
    result = {
        "simulation_only": True,
        "controller_cycles": len(cycles),
        "overruns": stats["overruns"],
        "drop": drop,
        "throw": flight,
        "clearance": clearance(m, states, contacts, names),
        "jobs": entries,
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    report = review(args.directory)
    with (args.directory / "audit.json").open("x") as stream:
        print(json.dumps(report, indent=2, allow_nan=False), file=stream)
    print(json.dumps(report["throw"], indent=2))


if __name__ == "__main__":
    main()
