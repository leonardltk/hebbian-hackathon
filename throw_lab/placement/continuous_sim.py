"""Exercise continuous scheduling with real local MuJoCo scenes and RUA returns.

Each arrival uses a fresh scene and server. This tests the shared scheduler,
not persistence of one server or accumulated pills across placements.
"""

import argparse
import asyncio
import json
import math
import time
from pathlib import Path

import mujoco as mj
from hebbian_rua.client.contract.server_api import ArmMode

from ..trials.server import simulator
from ..trials.vision import Unobserved
from .audit import audit
from .checks import assess
from .continuous import next_cycle, wait_for_pill
from .controller import Controller
from .decisions import SimpleDecisions
from .journal import save
from .loop import Placement
from .model_options import astra_key
from .perception import Perception
from .react import AstraLoop, Choice
from .render import RenderRig, fixture
from .sensors import TaskGeometry
from .simulation import MOUNT, Supported, Trial


class ScriptedSelection:
    """Offline pilot only. The recorded model field is not model execution evidence."""

    model = "gpt-6.3-astra"

    def __init__(self):
        self.axis = None
        self.calls = 0

    async def choose(self, allowed, context, images):
        self.calls += 1
        await asyncio.sleep(0.150)
        return Choice(
            "pick_and_verify",
            self.model,
            f"scripted-{self.calls}",
            f"scripted-call-{self.calls}",
            self.axis,
            0,
            scene_assessment={
                "support": "on_plate",
                "visibility": "complete",
                "clearance": "clear",
                "selection": "only_accessible",
                "distractors": "absent",
            },
        )


def place_pill(plant, geometry, case, *, present):
    """An external fixture arrival moves the real free body, never the camera mask."""
    with plant.lock:
        d = plant.data
        d.qpos[6:9] = (
            [0.22448, 0.02036, geometry.support_z + geometry.radius]
            if present
            else [-0.5, -0.5, geometry.radius]
        )
        angle = (1.43 if case == "rotated" else 0.23765) - math.pi / 2
        d.qpos[9:13] = [math.cos(angle / 2), 0, 0, math.sin(angle / 2)]
        d.qvel[6:12] = 0
        d.mocap_pos[0] = [0.355, 0.078, 0]
        mj.mj_forward(plant.model, d)


async def normal_return(arm, log, stage):
    state = await arm.state()
    expected = state.rest_pose
    log.event(stage, "power_request", revision=state.revision)
    result = await arm.disable(expected_revision=state.revision)
    log.event(stage, "power_outcome", record=result.record.model_dump(mode="json"))
    final = await arm.state()
    parked = bool(
        result.completed
        and final.mode == ArmMode.disabled
        and final.last_command
        and final.last_command.command_id == result.record.command_id
        and expected
        and SimpleDecisions.pose(expected, final.measured_joints)
    )
    log.event(
        stage, "power_feedback", matched=parked, state=final.model_dump(mode="json")
    )
    if not parked:
        raise RuntimeError("Normal simulator return lacks matching disabled feedback")
    return {
        "parked": True,
        "park_command": final.last_command.command_id,
        "parked_joints_rad": list(final.measured_joints),
        "return_kind": "saved_rest",
        "last_observed_mode": "disabled",
        "unknown_command": False,
    }


def verified_arrival(result, evaluation, replay):
    """Require agreement before the simulated scheduler can start another cycle."""
    return bool(
        result.get("outcome") == "placed"
        and result.get("committed_target_m") is not None
        and result.get("crossing_error_m") is not None
        and evaluation.get("contained") is True
        and evaluation.get("settled_ms", 0) >= 150
        and evaluation.get("lifted_between_fingers") is True
        and replay.get("outcome") == "placed"
        and replay.get("contained") is True
    )


async def cycle(output, case, driver, *, pause_s):
    geo = TaskGeometry()
    log = Trial(output, case)
    save(
        output / "fixture.json",
        {
            "case": case,
            "pill_xy_m": log.initial_xy[0],
            "cup_m": [0.355, 0.078],
            "plate_m": [0.218, 0.010],
        },
    )
    plant = Supported(fixture(geo, (0.218, 0.010)), log)
    log.plant = plant
    plant.model.opt.gravity[:] = 0
    rig = RenderRig(plant, geo)
    see = Perception(rig.calibration, geo)
    empty_frames = waits = 0
    previous_stamp = 0
    idle_modes = []
    returned = None
    # The existing simulator helper always enables once at startup. Keep idle
    # outside that lifecycle so idle cannot issue an API request or a job.
    plant.data.qpos[:6] = (*MOUNT.observe, MOUNT.release)
    plant.data.ctrl[:] = plant.data.qpos[:6]
    place_pill(plant, geo, case, present=False)
    try:

        async def ready():
            nonlocal empty_frames, previous_stamp
            idle_modes.append("no_rua_session")
            mj.mj_step(plant.model, plant.data, nstep=20)
            stamp = round(plant.data.time * 1e9)
            frame = rig.expose(
                stamp, plant.data.qpos.copy(), plant.data.mocap_pos[0].copy()
            )
            previous_stamp = frame.stamp_ns
            log.image("idle", frame)
            # Missing support or cup is a fault, not an empty-plate observation.
            see.target(frame)
            try:
                candidates = see.candidates(frame)
            except Unobserved as exc:
                if str(exc) != "Missing pill":
                    raise
                empty_frames += 1
                log.event(
                    "idle",
                    "empty_plate",
                    stamp_ns=frame.stamp_ns,
                    mode="no_rua_session",
                )
                return False
            if isinstance(driver, ScriptedSelection):
                driver.axis = candidates[0].image_axis_deg
            return True

        async def refresh():
            nonlocal waits
            waits += 1
            if waits == 2:
                place_pill(plant, geo, case, present=True)
                log.event("idle", "physical_arrival", case=case)
            mj.mj_forward(plant.model, plant.data)

        await wait_for_pill(ready, refresh, pause_s=pause_s)
        idle = {
            "empty_frames": empty_frames,
            "local_waits": waits,
            "model_requests": log.counts["advice"],
            "placement_jobs": log.counts["accepted"],
            "observed_modes": idle_modes,
        }
        save(output / "idle.json", idle)
        async with simulator(plant, output / "controller") as client:
            # Plant.start initializes the scene. Restore the observed arrival.
            place_pill(plant, geo, case, present=True)
            arm = client.arm("arm")
            with plant.lock:
                log.active = True
            controller = Controller(client, "arm", rig, MOUNT, log)
            app = Placement(controller, driver=driver, grasp_only=True)
            result = await app.run()
            with plant.lock:
                log.active = False
            returned = await normal_return(arm, log, "cycle_normal_return")
    finally:
        rig.close()
    evaluation = log.verify()
    replay = audit(output)
    save(output / "audit.json", replay)
    result = {
        **result,
        **returned,
        "landing_verified": verified_arrival(result, evaluation, replay),
        "release_verified": bool(
            result["outcome"] == "placed"
            and evaluation["contained"]
            and result["committed_target_m"] is not None
        ),
        "reset_verified": bool(returned["parked"]),
    }
    save(output / "cycle_result.json", result)
    return {
        "case": case,
        "result": result,
        "idle": idle,
        "evaluation": evaluation,
        "audit": replay,
    }


async def exercise(output, driver, *, pause_s=5.0, scripted=False):
    output.mkdir(parents=True, exist_ok=False)
    save(
        output / "scope.json",
        {
            "scripted": scripted,
            "live_model": not scripted,
            "model": "gpt-6.3-astra",
            "scenes": "fresh scene and RUA server per arrival",
            "initial_power": "Rendered idle precedes server/session startup; helper enables once per arrival. Real normal disable is verified after each attempt.",
            "limits": "Does not test hardware, persistent server identity, or accumulation of pills across cycles.",
        },
    )
    runs = []
    for index, case in enumerate(("nominal", "rotated", "during_inference"), 1):
        run = await cycle(output / f"{index:02d}-{case}", case, driver, pause_s=pause_s)
        reference = next_cycle(run["result"])
        runs.append(
            {
                "case": case,
                "next_cycle": reference,
                "outcome": run["result"]["outcome"],
                "idle": run["idle"],
                "reviews": run["result"]["reviews"],
                "case_passed": assess(case, run, driver="astra-grasp"),
            }
        )
        print(json.dumps(runs[-1]), flush=True)
        if reference is None:
            break
    passed = bool(
        len(runs) == 3
        and all(r["outcome"] == "placed" and r["next_cycle"] for r in runs[:2])
        and runs[-1]["case"] == "during_inference"
        and runs[-1]["next_cycle"] is None
        and all(
            r["reviews"] == 1
            and r["case_passed"]
            and r["idle"]["empty_frames"] >= 2
            and r["idle"]["model_requests"] == r["idle"]["placement_jobs"] == 0
            for r in runs
        )
    )
    report = {
        "passed": passed,
        "scripted": scripted,
        "cycles": runs,
        "stopped_after_fault": bool(
            runs
            and runs[-1]["case"] == "during_inference"
            and runs[-1]["next_cycle"] is None
        ),
    }
    save(output / "summary.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--scripted",
        action="store_true",
        help="Use an explicit offline model double for a local pilot",
    )
    parser.add_argument("--pause-s", type=float, default=5.0)
    args = parser.parse_args(argv)
    driver = (
        ScriptedSelection()
        if args.scripted
        else AstraLoop("gpt-6.3-astra", api_key=astra_key())
    )
    started = time.monotonic()
    report = asyncio.run(
        exercise(args.output, driver, pause_s=args.pause_s, scripted=args.scripted)
    )
    print(
        json.dumps(
            {
                "passed": report["passed"],
                "scripted": args.scripted,
                "elapsed_s": time.monotonic() - started,
                "output": str(args.output),
            }
        ),
        flush=True,
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
