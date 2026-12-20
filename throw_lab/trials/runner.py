"""Run paired SO-101 throws with a private RUA simulator and a MuJoCo plant."""

import argparse
import asyncio
import csv
import hashlib
import json
import math
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import numpy as np

from ..learn import A, B, C
from ..physics import CUP_RADIUS, RADIUS, RIM, ROBOT, SEGMENT, XML_SHA, make_model
from .controller import run_controller
from .experiment import SCENARIOS, run_experiment
from .motion import ESTIMATE_SPEED_CAP
from .plant import MIN_DWELL, OBSERVE_AFTER_SEPARATION
from .report import markdown, row, summarize
from .server import RUA, SERVER

PRESETS = {name: tuple(round(v * 1000) for v in p) for name, p in zip("ABC", (A, B, C))}


def target(value):
    if value.upper() in PRESETS:
        return PRESETS[value.upper()]
    try:
        x, y = map(int, value.split(","))
        if 220 <= x <= 460 and -210 <= y <= 300:
            return x, y
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Use A, B, C or X,Y in mm (220..460, -210..300)")


@lru_cache(maxsize=1)
def template(step_ms):
    return make_model(step_ms / 1000)


def run_seed(task):
    xy, speed, seed, config, path, save_to = task
    arguments = (
        template(config["step_ms"]),
        tuple(v / 1000 for v in xy),
        seed,
        config["scenario"],
        config["attempts"],
        speed,
    )
    evidence = {}
    staged = config["loading"] == "staged"
    if config["engine"] == "rua":
        folder = path / "controller" / f"{xy[0]}-{xy[1]}-{speed}" / f"seed-{seed}"
        conditions, shots, evidence = asyncio.run(
            run_controller(
                *arguments, folder, record=save_to is not None, staged=staged
            )
        )
    else:
        conditions, shots = run_experiment(
            *arguments, record=save_to is not None, staged=staged
        )
    if save_to is not None:
        # Frames use the original viewer's body order and [x,y,z,qw,qx,qy,qz] layout.
        np.savez_compressed(
            save_to,
            **{
                f"{s.mode}_{s.attempt}": np.asarray(s.result.frames, dtype="<f4")
                for s in shots
                if s.result.frames
            },
        )
    rows = [
        {
            "case_x_mm": xy[0],
            "case_y_mm": xy[1],
            **row(seed, conditions, shot),
            **evidence.get((shot.mode, shot.attempt), {}),
        }
        for shot in shots
    ]
    if evidence:
        (folder / "trials.json").write_text(json.dumps(rows, allow_nan=False))
        print(f"  {xy}, seed {seed} complete, {len(shots)} attempts", flush=True)
    return rows


def write_experiment(args, path):
    config = {
        "engine": args.engine,
        "loading": args.loading,
        "policy": "paired-aim-v1",
        "observation_source": "simulated rim-plane XY with seeded error and dropout",
        "camera_inference": None,
        "physics_units": "metres, radians, seconds, kilograms",
        "source_sha256": {
            name: hashlib.sha256(
                (Path(__file__).parent / name).read_bytes()
            ).hexdigest()
            for name in (
                "application.py",
                "jobs.py",
                "controller.py",
                "socket_plant.py",
                "server.py",
                "plant.py",
                "experiment.py",
                "motion.py",
                "../physics.py",
            )
        },
        "observe_after_separation_s": OBSERVE_AFTER_SEPARATION,
        "minimum_dwell_s": MIN_DWELL,
        "release_jaw_angle_rad": 0.36 if args.loading == "staged" else 1.0,
        "scenario": args.scenario,
        "step_ms": args.step_ms,
        "seeds": args.seeds,
        "start_seed": args.start_seed,
        "attempts": args.attempts,
        "record_first_seed": args.record,
        "frame_hz": 100,
        "mujoco": version("mujoco"),
        "hebbian_rua": version("hebbian-rua"),
        "numpy": version("numpy"),
        "model_sha256": XML_SHA,
        "profile_sha256": hashlib.sha256(
            (ROBOT / "profiles/so101-common.toml").read_bytes()
        ).hexdigest(),
        "cup_inner_radius_m": CUP_RADIUS,
        "cup_height_m": RIM,
        "capsule_radius_m": RADIUS,
        "capsule_half_segment_m": SEGMENT,
    }
    if args.engine == "rua":
        config["server_version"] = subprocess.check_output(
            [SERVER, "--version"], text=True
        ).strip()
        with SERVER.open("rb") as binary:
            config["server_sha256"] = hashlib.file_digest(binary, "sha256").hexdigest()
        config["rua_checkout"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=RUA, text=True
        ).strip()
    config["targets_mm"] = args.target
    config["speeds_rad_s"] = args.speed
    (path / "config.json").write_text(
        json.dumps(config, indent=2, allow_nan=False) + "\n"
    )
    summary = {"simulation_only": True, "config": config, "cases": []}
    count = min(args.workers, args.seeds)
    with (
        (path / "trials.csv").open("x", newline="") as stream,
        ProcessPoolExecutor(max_workers=count) as pool,
    ):
        writer = None
        for xy in args.target:
            for speed in args.speed:
                replay = f"replay-{xy[0]}-{xy[1]}-{speed}.npz" if args.record else None
                tasks = [
                    (
                        xy,
                        speed,
                        args.start_seed + i,
                        config,
                        path,
                        path / replay if i == 0 and replay else None,
                    )
                    for i in range(args.seeds)
                ]
                rows = []
                print(
                    f"Cup {xy} mm, {speed:g} rad/s, {args.seeds} paired setups",
                    flush=True,
                )
                batches = (
                    pool.map(run_seed, tasks) if count > 1 else map(run_seed, tasks)
                )
                for batch in batches:
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(batch[0]))
                        writer.writeheader()
                    writer.writerows(batch)
                    stream.flush()
                    rows.extend(batch)
                case = {
                    "target_mm": xy,
                    "speed_rad_s": speed,
                    "replay": replay,
                    **summarize(rows),
                }
                summary["cases"].append(case)
                for name, info in case["modes"].items():
                    print(
                        f"  {name:9} {info['hits']}/{info['attempts']} hits, "
                        f"{info['first_attempt_hits']}/{info['rounds']} on the first throw",
                        flush=True,
                    )
    (path / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    (path / "report.md").write_text(markdown(summary))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--engine",
        choices=("rua", "estimate"),
        default="rua",
        help="Use the RUA SDK and local server (default), or the fast offline estimate",
    )
    parser.add_argument(
        "--target",
        action="append",
        type=target,
        help="A, B, C or X,Y in mm. Repeat for a sweep. Default C.",
    )
    parser.add_argument(
        "--speed",
        type=float,
        action="append",
        help="Pan speed cap in rad/s. Repeat for a sweep. Default 0.9.",
    )
    parser.add_argument("--scenario", choices=SCENARIOS, default="varied")
    parser.add_argument(
        "--loading",
        choices=("staged", "combined"),
        help="Staged jaw loading (default for RUA) or the original combined move",
    )
    parser.add_argument(
        "--seeds", type=int, default=5, help="Independent paired setups per case"
    )
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument(
        "--attempts", type=int, default=10, help="Throws per round, including practice"
    )
    parser.add_argument("--step-ms", type=float, choices=(1.0, 0.5), default=1.0)
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 4))
    parser.add_argument(
        "--record",
        action="store_true",
        help="Save 100 Hz poses for the first seed of each case",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="New result directory. Defaults to a timestamp under artifacts/trials.",
    )
    args = parser.parse_args()
    args.loading = args.loading or ("staged" if args.engine == "rua" else "combined")
    args.target = list(dict.fromkeys(args.target or [PRESETS["C"]]))
    args.speed = list(dict.fromkeys(args.speed or [0.9]))
    if any(not math.isfinite(s) or s <= 0 for s in args.speed):
        parser.error("Choose a positive speed in rad/s")
    if args.engine == "estimate" and any(not 0.5 <= s <= ESTIMATE_SPEED_CAP for s in args.speed):
        parser.error(f"The offline estimate covers 0.5 to {ESTIMATE_SPEED_CAP:g} rad/s")
    if (
        not 1 <= args.seeds <= 1000
        or not 1 <= args.attempts <= 100
        or args.start_seed < 0
    ):
        parser.error(
            "Use 1 to 1000 setups, 1 to 100 attempts and a nonnegative start seed"
        )
    if not 1 <= args.workers <= 16:
        parser.error("Use 1 to 16 workers")
    if args.engine == "rua" and not SERVER.is_file():
        parser.error(f"Build the RUA server at {SERVER} before starting a planner run")
    if args.engine == "estimate" and args.scenario == "nominal" and args.seeds != 1:
        print("Nominal trials are deterministic. Running one setup.")
        args.seeds = 1
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    path = args.output or Path("artifacts/trials") / stamp
    try:
        path.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(
            f"{path} already exists. Choose a new directory to preserve prior results."
        )
    print(
        f"Simulation only. Engine {args.engine}. Results in {path.resolve()}",
        flush=True,
    )
    write_experiment(args, path)
    print(path / "report.md")
