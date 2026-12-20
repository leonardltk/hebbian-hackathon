"""Compare first throws on the frozen cases using only private local simulators."""

import argparse
import asyncio
import hashlib
import json
import math
import traceback
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import mujoco as mj
import numpy as np
from hebbian_rua.client.contract.server_api import JobJointsGoal, JobMove

from ..physics import RADIUS, make_model
from .application import Aim, execute_throw
from .ballistic import BallisticAim
from .calibration import jaw
from .first_cases import encoded, freeze
from .jobs import run_checked
from .pickup import SoftGripper
from .plant import Conditions, Variation
from .server import simulator
from .socket_plant import SocketPlant

ROOT = Path("artifacts/trials/first-throw-v1")


def flight_metrics(target, release, crossing):
    """Use the measured capsule center at last finger contact and descending crossing."""
    before = math.dist(target, release[:2])
    after = math.dist(target, crossing)
    return {
        "release_gap_m": before,
        "rim_error_m": after,
        "genuine": before > 0.058 and before - after >= 0.010,
    }


def held(plant):
    with plant.lock:
        d = plant.data
        touched = {
            int(b if a == plant.pill else a)
            for a, b in d.contact.geom
            if plant.pill in (a, b)
        }
        return bool(plant.fingers <= touched and d.qpos[8] > 0.03)


async def pickup(plant, swing, run, noise):
    """Pick a free capsule from the known tabletop fixture without inserting it."""
    pose = SoftGripper(plant.model).pickup((0.235, 0), math.pi / 2)

    async def move(stage, joints, speed):
        await run(
            stage,
            JobMove(goal=JobJointsGoal(joints=list(joints)), max_joint_speed=speed),
        )

    await move("entry", (0.8, -0.5, 0.3, 1, 0), 1.5)
    with plant.lock:
        d = plant.data
        # Apply the two millimetre-scale loading offsets in the support plane.
        d.qpos[6:] = [0.235 + noise.grip_x, noise.grip_z, RADIUS, 1, 0, 0, 0]
        d.qvel[6:] = 0
        mj.mj_forward(plant.model, d)
    opened = await run("open", jaw(0.20))
    if opened.phase.completion.gripper.kind != "reached":
        return "open_failed"
    await move("hover", pose.hover, 1.0)
    await move("lower", pose.pinch, 0.25)
    closed = await run("close", jaw(0))
    if closed.phase.completion.gripper.kind != "stopped_short":
        return "failed_grasp"
    await move("lift", pose.hover, 0.25)
    if not held(plant):
        return "failed_lift"
    await move("prepare", swing.start, 1.0)
    if not held(plant):
        return "lost_in_transfer"
    return None


async def attempt(case, mode, loading, speed, directory, row):
    samples = []

    def monitor(plant, step):
        if plant.tracker is not None:
            d = plant.data
            contacts = {
                int(b if a == plant.pill else a)
                for a, b in d.contact.geom
                if plant.pill in (a, b)
            }
            samples.append(
                [
                    *d.qpos[6:],
                    *d.qvel[6:9],
                    int(bool(plant.fingers & contacts)),
                    int(plant.base in contacts),
                ]
            )

    plant = SocketPlant(make_model(), Conditions(**case["settings"]), monitor=monitor)
    target = tuple(case["target_m"])
    noise = Variation(**case["variation"])
    policy = Aim if mode == "aim" else BallisticAim
    swing = policy(plant.pivot, speed).plan(tuple(case["observed_m"]))
    row["swing"] = asdict(swing)
    with (
        (directory / "events.jsonl").open("x") as events,
        (directory / "jobs.jsonl").open("x") as jobs,
    ):

        def record(stage, result):
            print(
                json.dumps({"stage": stage, "job": result.model_dump(mode="json")}),
                file=jobs,
                flush=True,
            )

        def event(stage, kind, **fields):
            row["stage"] = stage
            print(
                json.dumps(dict(stage=stage, event=kind, **fields)),
                file=events,
                flush=True,
            )

        async def load():
            plant.load()

        async def confirm():
            return plant.confirm_and_track(target, swing)

        async with simulator(plant, directory / "controller") as client:
            plant.reset_prop(target, noise)
            if loading == "table":

                async def run(stage, action):
                    return await run_checked(
                        client, client.arm("arm"), stage, action, record, event
                    )

                failure = await pickup(plant, swing, run, noise)
                if failure or not await confirm():
                    row["outcome"] = failure or "lost_in_transfer"
                    return
                await run("swing", swing.move())
            elif not await execute_throw(
                client,
                "arm",
                swing,
                load=load,
                confirm_grasp=confirm,
                record=record,
                event=event,
            ):
                row["outcome"] = "failed_grasp"
                return
            result, trace = await plant.end_swing()
            plant.check()
            np.savez_compressed(
                directory / "flight.npz", capsule=samples, commands=trace
            )
            row.update({k: v for k, v in vars(result).items() if k != "frames"})
            if result.separation_s is not None and result.crossing is not None:
                release = samples[round(result.separation_s / plant.dt) - 1][:3]
                row["release_m"] = release
                row.update(flight_metrics(target, release, result.crossing))
            row["hit"] = result.hit
            row["genuine_hit"] = result.hit and row["genuine"]


def run_pair(args):
    case, loading, speed, root = args
    for mode in case["order"]:
        folder = root / loading / case["id"] / mode
        folder.mkdir(parents=True)
        row = {
            "id": case["id"],
            "mode": mode,
            "loading": loading,
            "hit": False,
            "genuine": False,
            "genuine_hit": False,
        }
        try:
            asyncio.run(attempt(case, mode, loading, speed, folder, row))
        except Exception as exc:  # noqa: BLE001 - preserve every attempt and its traceback
            # Keep every assigned trial in the denominator and retain the full failure.
            refused = str(exc).startswith(
                ("RUA rejected", "RUA requires a stop", "RUA run ")
            )
            row.update(
                outcome="refused" if refused else "error",
                error=str(exc),
                hit=False,
                genuine_hit=False,
            )
            (folder / "error.txt").write_text(traceback.format_exc())
        (folder / "result.json").write_text(
            json.dumps(row, indent=2, allow_nan=False) + "\n"
        )
        print(loading, case["id"], mode, row["outcome"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Use one independent nominal development case.",
    )
    args = parser.parse_args()
    book = freeze()
    data = encoded(book)
    if data != (ROOT / "cases.json").read_bytes():
        raise ValueError("Frozen file differs from generator")
    cases = book["cases"]
    if args.smoke:
        cases = [
            {
                "id": "dev",
                "order": ["aim", "physics"],
                "target_m": [0.36, -0.04],
                "observed_m": [0.36, -0.04],
                "settings": asdict(Conditions()),
                "variation": asdict(Variation()),
                "pickup_check": True,
            }
        ]
    tasks = [
        (case, loading, book["requested_speed_rad_s"], args.output)
        for loading in ("staged", "table")
        for case in cases
        if loading == "staged" or case["pickup_check"]
    ]
    args.output.mkdir(parents=True)
    sources = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in Path(__file__).parent.glob("*.py")
    }
    (args.output / "run.json").write_text(
        json.dumps(
            {
                "simulation_only": True,
                "smoke": args.smoke,
                "workers": args.workers,
                "pairs": len(tasks),
                "cases_sha256": hashlib.sha256(data).hexdigest(),
                "sources": sources,
            },
            indent=2,
        )
        + "\n"
    )
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(run_pair, tasks))


if __name__ == "__main__":
    main()
