"""Run the policy through actual RUA jobs and retain each command and sample."""

import csv
import gzip
import json
import time
from dataclasses import replace

import numpy as np

from .application import execute_throw
from .experiment import draws, play
from .server import simulator
from .socket_plant import SocketPlant


async def run_controller(
    model, target, seed, scenario, count, speed, output, *, record=False, staged=True
):
    conditions, practice, moved = draws(seed, scenario, count)
    plant = SocketPlant(model, conditions, record=record)
    evidence = {}
    async with simulator(plant, output) as client:
        with (
            (output / "jobs.jsonl").open("x") as jobs,
            (output / "events.jsonl").open("x") as events,
            gzip.open(
                output / "plant.csv.gz", "xt", newline="", compresslevel=1
            ) as stream,
            (output / "scores.jsonl").open("x") as scores,
        ):
            samples = csv.writer(stream)
            samples.writerow(
                [
                    "mode",
                    "attempt",
                    "t_s",
                    *[f"command_{i}_rad" for i in range(6)],
                    *[f"measured_{i}_rad" for i in range(6)],
                    "x_m",
                    "y_m",
                    "z_m",
                ]
            )

            async def execute(mode, number, xy, swing, noise):
                plant.check()
                plant.reset_prop(xy, noise)
                runs = {}

                def event(stage, kind, **fields):
                    print(
                        json.dumps(
                            {
                                "mode": mode,
                                "attempt": number,
                                "stage": stage,
                                "event": kind,
                                "unix_ns": time.time_ns(),
                                **fields,
                            },
                            allow_nan=False,
                        ),
                        file=events,
                        flush=True,
                    )

                def save(stage, run):
                    runs[stage] = run
                    jobs.write(
                        json.dumps(
                            {
                                "mode": mode,
                                "attempt": number,
                                "stage": stage,
                                "job": run.model_dump(mode="json"),
                            },
                            allow_nan=False,
                        )
                        + "\n"
                    )
                    jobs.flush()

                async def load():
                    plant.load()

                async def confirm():
                    started = time.monotonic()
                    held = plant.confirm_and_track(xy, swing)
                    event(
                        "grasp",
                        "observed",
                        both_fingers=held,
                        source="mujoco_contacts",
                        capture_s=time.monotonic() - started,
                    )
                    return held

                released = await execute_throw(
                    client,
                    "arm",
                    swing,
                    load=load,
                    confirm_grasp=confirm,
                    record=save,
                    event=event,
                )
                plant.check()
                details = {
                    "prepare_job_id": runs["prepare"].id,
                    "open_job_id": runs["open"].id if "open" in runs else None,
                    "close_job_id": runs["close"].id if "close" in runs else None,
                    "grasp_confirmed": int(released),
                    "pan_reference_s": None,
                    "open_command_s": None,
                    "swing_job_id": None,
                    "compilation_id": None,
                    "command_id": None,
                    "waypoint_pan_measured_rad": None,
                    "controller_samples": 0,
                }
                if released:
                    settle_start = time.monotonic()
                    result, trace = await plant.end_swing()
                    event(
                        "score",
                        "observed",
                        source="mujoco_contacts",
                        outcome=result.outcome,
                        dwell_s=result.dwell_s,
                        post_job_wait_s=time.monotonic() - settle_start,
                    )
                    run = runs["swing"]
                    command = run.steps[0][0].record
                    if (
                        command.label != "continuous_move"
                        or [c.label for c in command.checkpoints]
                        != ["waypoint_0", "waypoint_1"]
                        or not trace
                        or result.waypoint_s is None
                    ):
                        raise RuntimeError(
                            f"Missing waypoint execution evidence for {run.id}"
                        )
                    samples_array = np.array(trace)
                    checkpoint = command.checkpoints[0].measured_joints
                    distance = np.abs(samples_array[:, 7:12] - checkpoint).max(axis=1)
                    opening = np.flatnonzero(np.diff(samples_array[:, 6]) > 1e-7)
                    if distance.min() > 1e-8 or not len(opening):
                        raise RuntimeError(
                            "Cannot match the physical feedback to the gripper waypoint"
                        )
                    details.update(
                        pan_reference_s=result.waypoint_s,
                        open_command_s=float(samples_array[opening[0] + 1, 0]),
                        swing_job_id=run.id,
                        compilation_id=run.compilation_id,
                        command_id=command.command_id,
                        controller_samples=len(trace),
                        waypoint_pan_measured_rad=command.checkpoints[
                            0
                        ].measured_joints[0],
                    )
                    result = replace(
                        result, waypoint_s=float(samples_array[distance.argmin(), 0])
                    )
                    samples.writerows([mode, number, *sample] for sample in trace)
                else:
                    result = plant.failed_grasp(xy)
                evidence[mode, number] = details
                print(
                    json.dumps(
                        {
                            "mode": mode,
                            "attempt": number,
                            "outcome": result.outcome,
                            "target": xy,
                            "waypoint_s": result.waypoint_s,
                            "separation_s": result.separation_s,
                            "rim": result.crossing,
                            "dwell_s": result.dwell_s,
                            **details,
                        },
                        allow_nan=False,
                    ),
                    file=scores,
                    flush=True,
                )
                return result

            shots = await play(
                plant, execute, target, practice, moved, speed, staged=staged
            )
    return conditions, shots, evidence
