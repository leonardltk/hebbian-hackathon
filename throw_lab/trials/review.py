"""Compare a saved RUA state with a simulated swing. Never connects or moves."""

import argparse
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np
from hebbian_rua import RobotState

from ..physics import make_model
from .experiment import Aim
from .motion import HALF_SWING, JAW
from .plant import Plant
from .runner import PRESETS, target


def sampled_path(model, data, start, end):
    """Screen straight joint interpolation for contacts, without claiming planner parity."""
    samples = 1 + math.ceil(float(np.max(np.abs(np.subtract(start, end)))) / 0.01)
    for index, joints in enumerate(np.linspace(start, end, samples)):
        data.qpos[:6] = joints
        mj.mj_forward(model, data)
        if data.ncon:
            a, b = data.contact.geom[0]
            return {
                "samples": samples,
                "first_contact_sample": index,
                "bodies": [model.body(model.geom_bodyid[g]).name for g in (a, b)],
            }
    return {"samples": samples, "first_contact_sample": None}


def review(state: RobotState, xy, speed):
    m = make_model()
    if len(state.arms) != 1 or state.joint_names != [m.joint(i).name for i in range(5)]:
        raise ValueError("Expected one SO-101 arm with the model's joint order")
    arm = state.arms[0]
    if arm.base_pose is not None or state.jaw_closing_axis != "x":
        raise ValueError("Expected a base at the world origin and a local X jaw axis")
    if arm.controller.value != "ik" or arm.tool is None or arm.gripper_opening is None:
        raise ValueError("Expected joint control, a gripper and tool feedback")
    if not state.surface_guard or state.surface_guard.surface_height_meters != 0:
        raise ValueError(
            "The snapshot table differs from this simulation's Z=0 surface"
        )
    if not 0 < speed <= state.max_joint_speed:
        raise ValueError("Speed exceeds the reported arm limit")
    if arm.measured_joints is None or len(arm.measured_joints) != 5:
        raise ValueError("The snapshot needs all five joint readings")
    jaw = JAW["closed_position_radians"] + arm.gripper_opening * (
        JAW["open_position_radians"] - JAW["closed_position_radians"]
    )
    measured = np.array([*arm.measured_joints, jaw])
    if (
        not np.isfinite(measured).all()
        or np.any(measured < m.jnt_range[:6, 0])
        or np.any(measured > m.jnt_range[:6, 1])
    ):
        raise ValueError("Snapshot joints are outside the local model")
    target_m = tuple(v / 1000 for v in xy)
    plant = Plant(m)
    swing = Aim(plant.pivot, speed).plan(target_m)
    trial = plant.simulate(target_m, swing)
    d = mj.MjData(m)
    d.qpos[:6] = measured
    d.mocap_pos[0] = (*target_m, 0)
    # Check empty-hand approach and return with the prop clear of both paths.
    d.qpos[6:9] = [2, 2, 2]
    mj.mj_forward(m, d)
    tool = d.site("gripper_frame")
    error = float(np.linalg.norm(tool.xpos - arm.tool.position) * 1000)
    if not math.isfinite(error) or error > 1.0:
        raise ValueError(
            "Tool position differs from the saved RUA model by more than 1 mm"
        )
    approach = sampled_path(m, d, measured, [*swing.start, jaw])
    back = sampled_path(
        m,
        d,
        [*swing.joints(-HALF_SWING), swing.open_angle],
        [*arm.measured_joints, swing.open_angle],
    )
    reasons = []
    if (
        arm.active_command
        or arm.fault
        or arm.interlocks
        or arm.active_trip
        or arm.recovery_issue
    ):
        reasons.append("Snapshot reports an active command, fault or interlock")
    if not trial.hit:
        reasons.append(f"Nominal throw did not settle in the cup ({trial.outcome})")
    if (
        approach["first_contact_sample"] is not None
        or back["first_contact_sample"] is not None
    ):
        reasons.append("A sampled path contacted modelled geometry")
    proposal = (
        None
        if reasons
        else swing.job(arm.arm).model_dump(mode="json", exclude_none=True)
    )
    return {
        "purpose": "Offline review only. No server compilation, reservation or motion.",
        "snapshot": {
            "sampled_unix_nano": arm.sampled_unix_nano.root
            if arm.sampled_unix_nano
            else None,
            "profile": state.robot,
            "role": arm.arm,
            "mode": arm.mode.value,
            "tool_model_difference_mm": error,
            "max_joint_speed_rad_s": state.max_joint_speed,
        },
        "target_mm": xy,
        "nominal_outcome": trial.outcome,
        "waypoint_s": trial.waypoint_s,
        "separation_s": trial.separation_s,
        "launch_m_s": trial.velocity_m_s,
        "required_start_rad": swing.start,
        "start_difference_rad": (np.asarray(swing.start) - measured[:5]).tolist(),
        "sampled_empty_approach": approach,
        "sampled_empty_return": back,
        "rejection_reasons": reasons,
        "assumptions": [
            "The swing starts at the specified joint pose with a capsule already held.",
            "The sampled paths are straight joint interpolations, not controller plans.",
            "The saved state cannot establish current clearance, calibration, operator presence or a secure grasp.",
        ],
        "sdk_swing_draft": proposal,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--state", type=Path, required=True, help="Saved rua state --raw JSON"
    )
    parser.add_argument("--target", type=target, default=PRESETS["A"])
    parser.add_argument("--speed", type=float, default=0.65)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        state = RobotState.model_validate_json(args.state.read_bytes())
        result = review(state, args.target, args.speed)
        data = json.dumps(result, allow_nan=False, indent=2)
        if args.output:
            with args.output.open("x") as stream:
                print(data, file=stream)
        print(data)
        if result["rejection_reasons"]:
            raise SystemExit(1)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
