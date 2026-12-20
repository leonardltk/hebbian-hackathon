"""Rehearse one fixed calibration sequence in a new local RUA simulator."""

import argparse
import asyncio
import json
import math
import time
from pathlib import Path

import numpy as np
from hebbian_rua import RobotState
from hebbian_rua.client.contract.server_api import JobGripper, JobJointsGoal, JobMove

from ..learn import A
from ..physics import make_model
from .application import LOAD_SPEED, Aim, execute_throw
from .jobs import run_checked
from .plant import Conditions, Variation
from .server import simulator
from .socket_plant import SocketPlant
from .verify import require

APPROACH_SPEED = 0.25
SWING_SPEED = 0.50
STANDBY = (0.0, -0.5, 0.3, 1.0, 0.0)
ORDER = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


def saved_pose(path):
    """A historical observation can initialize a model. It cannot authorize a job."""
    state = RobotState.model_validate_json(path.read_bytes())
    require(
        state.joint_names == ORDER and len(state.arms) == 1,
        "Expected a single SO-101 snapshot",
    )
    arm = state.arms[0]
    require(
        arm.measured_joints
        and arm.gripper_opening is not None
        and arm.base_pose is None,
        "Expected measured joints, jaw and origin in the SO-101 base frame",
    )
    return [*arm.measured_joints, arm.gripper_opening * 1.5]


def move(joints):
    return JobMove(
        goal=JobJointsGoal(joints=list(joints)), max_joint_speed=APPROACH_SPEED
    )


def jaw(angle):
    return JobGripper(gripper_opening=angle / 1.5, max_joint_speed=LOAD_SPEED)


class Recorder:
    """Preserve millisecond physics, contacts and public SDK evidence for review."""

    def __init__(self, directory):
        self.directory = directory
        self.stage = "settle"
        self.stages = []
        self.series = []
        self.contacts = []
        self.jobs = {}
        self.events = []

    def sample(self, plant, step):
        d = plant.data
        if not self.stages or self.stages[-1] != self.stage:
            self.stages.append(self.stage)
        self.series.append(
            [
                d.time,
                len(self.stages) - 1,
                int(step.powered),
                *d.qpos,
                *d.qvel,
                *step.positions,
                step.gripper_angle,
                *d.ctrl,
                *d.site("gripper_frame").xpos,
            ]
        )
        for a, b in d.contact.geom:
            self.contacts.append([len(self.series) - 1, int(a), int(b)])

    def event(self, stage, kind, **fields):
        self.stage = stage
        entry = {"unix_ns": time.time_ns(), "stage": stage, "event": kind, **fields}
        self.events.append(entry)
        with (self.directory / "events.jsonl").open("a") as stream:
            print(json.dumps(entry, allow_nan=False), file=stream)

    def record(self, stage, run):
        require(stage not in self.jobs, "Duplicate calibration step")
        self.jobs[stage] = run
        with (self.directory / "jobs.jsonl").open("a") as stream:
            print(
                json.dumps(
                    {"stage": stage, "job": run.model_dump(mode="json")},
                    allow_nan=False,
                ),
                file=stream,
            )
        print(stage, run.phase.state, run.id, flush=True)

    def finish(self):
        np.savez_compressed(
            self.directory / "physics.npz",
            stages=self.stages,
            states=np.asarray(self.series, dtype=float),
            contacts=np.asarray(self.contacts, dtype=np.int64).reshape(-1, 3),
        )


def save_flight(output, label, result, trace):
    np.savez_compressed(
        output / f"{label}.npz",
        frames=np.asarray(result.frames, dtype="<f4"),
        samples=np.asarray(trace),
    )
    info = {key: value for key, value in vars(result).items() if key != "frames"}
    (output / f"{label}.json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n"
    )
    print(
        label,
        result.outcome,
        "separation",
        result.separation_s,
        "crossing",
        result.crossing,
        flush=True,
    )


async def rehearse(output, initial):
    output.mkdir(parents=True, exist_ok=False)
    journal = Recorder(output)
    plant = SocketPlant(
        make_model(),
        Conditions(),
        record=True,
        initial_joints=initial,
        monitor=journal.sample,
    )
    swing = Aim(plant.pivot, SWING_SPEED).plan(A)
    # Point the stationary tool toward the cup for the vertical release check.
    bearing = -math.atan2(A[1] - plant.pivot[1], A[0] - plant.pivot[0])
    hover = swing.joints(bearing - swing.pan)
    setup = {
        "simulation_only": True,
        "loading": "scripted_free_capsule",
        "target_m": A,
        "snapshot_joints_rad": initial,
        "standby_rad": STANDBY,
        "hover_rad": hover,
        "approach_rad_s": APPROACH_SPEED,
        "jaw_rad_s": LOAD_SPEED,
        "swing_rad_s": SWING_SPEED,
        "swing": swing.job("arm").model_dump(mode="json"),
        "step_s": plant.dt,
        "qpos_columns": [3, 16],
        "qvel_columns": [16, 28],
        "command_columns": [28, 34],
        "ctrl_columns": [34, 40],
        "tool_columns": [40, 43],
    }
    (output / "plan.json").write_text(json.dumps(setup, indent=2) + "\n")
    try:
        async with simulator(plant, output / "controller") as client:
            arm = client.arm("arm")

            async def run(stage, action):
                return await run_checked(
                    client, arm, stage, action, journal.record, journal.event
                )

            async def load():
                plant.load()

            async def confirm():
                held = plant.confirm_and_track(A, swing)
                journal.event(
                    "grasp", "observed", source="mujoco_contacts", both_fingers=held
                )
                return held

            # Dry path, identical pan waypoint and empty-hand recovery.
            plant.reset_prop(A, Variation())
            await run("entry", move(STANDBY))
            await run("dry_prepare", move(swing.start))
            closed = await run("dry_close", jaw(0))
            require(
                closed.phase.completion.gripper.kind == "reached",
                "Unexpected dry-run jaw obstruction",
            )
            await run("dry_swing", swing.move())
            await run("dry_return", move(STANDBY))

            # Release into the same cup without swinging. No kinematic attachment.
            await run("static_hover", move(hover))
            opened = await run("static_open", jaw(0.15))
            require(
                opened.phase.completion.gripper.kind == "reached",
                "Jaw did not open for static check",
            )
            await load()
            close = await run("static_close", jaw(0))
            require(
                close.phase.completion.gripper.kind == "stopped_short",
                "No static grip obstruction",
            )
            held = plant.confirm_and_track(A, None)
            journal.event(
                "static_grasp", "observed", source="mujoco_contacts", both_fingers=held
            )
            require(held, "Static grasp not confirmed by both fingers")
            await run("static_release", jaw(swing.open_angle))
            drop, trace = await plant.end_swing()
            save_flight(output, "drop", drop, trace)
            require(drop.hit, "Static release check failed. Do not proceed to a throw.")
            await run("static_return", move(STANDBY))

            # The only loaded swing in this protocol. No retry or policy update.
            plant.reset_prop(A, Variation())
            sent = await execute_throw(
                client,
                "arm",
                swing,
                load=load,
                confirm_grasp=confirm,
                record=journal.record,
                event=journal.event,
                approach_speed=APPROACH_SPEED,
            )
            require(sent, "No independently confirmed grasp. No swing was submitted.")
            flight, trace = await plant.end_swing()
            save_flight(output, "throw", flight, trace)
            require(
                flight.separation_s is not None and flight.crossing is not None,
                "Release not verified. Hold for operator review.",
            )
            await run("empty_return", move(STANDBY))
            journal.event("complete", "held", simulator_only=True)
    finally:
        journal.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--snapshot",
        type=Path,
        required=True,
        help="Previously saved SO-101 state JSON",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="A new local directory"
    )
    args = parser.parse_args()
    asyncio.run(rehearse(args.output, saved_pose(args.snapshot)))


if __name__ == "__main__":
    main()
