"""Run a simulation, inspect recordings or operate one explicitly selected bench."""

import argparse
import asyncio
import json
from pathlib import Path

from .adviser import AstraAdviser
from .decisions import Correction
from .model_options import add_driver, astra_key
from .react import AstraLoop
from .simulation import CASES, simulate


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for name, help_text in (
        ("simulate", "One camera-guided MuJoCo placement"),
        ("prepare", "Build local station references from supervised recordings"),
        (
            "replay",
            "Check proposed decisions against historical images without hardware",
        ),
        ("rehearse", "Run the proposed empty-arm sequence on private MuJoCo"),
        (
            "preflight",
            "Read the selected stationary arm and cameras without acquiring control",
        ),
        ("bench", "Run one physical supervised pick-and-drop, including normal return"),
    ):
        command = sub.add_parser(name, help=help_text, description=help_text)
        command.add_argument(
            "--output", type=Path, required=True, help="New private run folder"
        )
        if name == "simulate":
            command.add_argument("--case", choices=CASES, default="nominal")
            command.add_argument(
                "--memory",
                type=Path,
                help="Reviewed next.json from the same calibrated rig",
            )
        if name in ("prepare", "replay"):
            command.add_argument(
                "--recording",
                type=Path,
                action="append" if name == "prepare" else "store",
                required=True,
            )
        if name not in ("simulate", "prepare"):
            command.add_argument("--station", type=Path, required=True)
        if name == "rehearse":
            command.add_argument("--proposals", type=Path, required=True)
            command.add_argument(
                "--start", type=Path, help="Current start.json from read-only preflight"
            )
        if name in ("preflight", "bench", "replay"):
            command.add_argument(
                "--maps",
                type=Path,
                help="Measured camera-plane registrations for this exact station",
            )
        if name == "simulate":
            command.add_argument(
                "--adviser", choices=["offline", "astra"], default="offline"
            )
        if name in ("simulate", "bench", "replay"):
            add_driver(command, name)
        if name in ("preflight", "bench"):
            command.add_argument(
                "--robot",
                required=True,
                help="Exact RUA Cloud robot ID in the local station",
            )
            source = command.add_mutually_exclusive_group()
            source.add_argument(
                "--workspace-camera",
                help="RUA Cloud workspace name (default: discover the second camera)",
            )
            source.add_argument(
                "--usb", help="Explicit legacy Mac camera device ID or unique name"
            )
            command.add_argument(
                "--use-rua-login",
                action="store_true",
                help="Use the active RUA CLI login instead of RUA_API_TOKEN",
            )
        if name == "bench":
            command.add_argument(
                "--resume-occupied",
                type=Path,
                help="Continue only a confirmed occupied-cup hold after a stopped empty survey",
            )
            command.add_argument(
                "--rehearsal",
                type=Path,
                help="Completed empty-arm rehearsal from the current raised pose",
            )
            command.add_argument(
                "--supervised",
                required=True,
                action="store_true",
                help="Confirm exclusive handoff, support, local stop, empty jaws and clear survey, pickup, carry and return paths",
            )
    args = parser.parse_args(argv)
    if getattr(args, "adviser", None) == "astra" and args.driver != "local":
        parser.error("Select one Astra interface.")
    if args.mode == "bench" and args.driver == "astra-grasp" and args.resume_occupied:
        parser.error("One-call mode requires a new supervised cycle.")
    return args


def main(argv=None):
    args = parse(argv)
    driver = adviser = None
    if getattr(args, "driver", "local") != "local":
        driver = AstraLoop(args.model, api_key=astra_key())
    elif getattr(args, "adviser", None) == "astra":
        adviser = AstraAdviser(args.model, api_key=astra_key())
    if args.mode == "simulate":
        memory = (
            Correction(**json.loads(args.memory.read_text())) if args.memory else None
        )
        result = asyncio.run(
            simulate(
                args.output,
                args.case,
                adviser,
                memory,
                driver=driver,
                grasp_only=args.driver == "astra-grasp",
            )
        )
        ok = (
            result["result"]["outcome"] == "placed"
            and result["evaluation"]["contained"]
        )
    elif args.mode == "prepare":
        from .recordings import prepare

        result = prepare(args.recording, args.output)
        ok = True
    else:
        from .station import Registrations, Station

        station = Station.load(args.station)
        maps = (
            Registrations.model_validate_json(args.maps.read_bytes())
            if getattr(args, "maps", None)
            else None
        )
        if args.mode == "replay":
            from .replay import replay

            result = asyncio.run(
                replay(args.recording, station, args.output, maps=maps, driver=driver)
            )
            ok = result["replay_complete"] and result["archive_evidence"]
        elif args.mode == "rehearse":
            from .rehearsal import rehearse
            from .station import Start

            start = (
                Start.model_validate_json(args.start.read_bytes())
                if args.start
                else None
            )
            seed = plate_seed = None
            if args.start and (args.start.parent / "events.jsonl").is_file():
                records = [
                    json.loads(line)
                    for line in (args.start.parent / "events.jsonl")
                    .read_text()
                    .splitlines()
                ]
                seed = next(
                    (
                        r["empty_jaw_seed_m"]
                        for r in records
                        if r["event"] == "proposed_survey"
                    ),
                    None,
                )
                plate_seed = next(
                    (
                        r["empty_jaw_seed_m"]
                        for r in records
                        if r["event"] == "proposed_plate_search"
                    ),
                    None,
                )
            result = asyncio.run(
                rehearse(
                    station,
                    args.proposals,
                    args.output,
                    start=start,
                    seed=seed,
                    plate_seed=plate_seed,
                )
            )
            ok = result["outcome"] == "completed"
        else:
            from .bench_images import WorkspaceReference
            from .bench_sdk import bench
            from .operator_run import confirm_workspace

            helper = Path(__file__).resolve().parents[2] / ".local/placement-camera"
            result = asyncio.run(
                bench(
                    station,
                    args.output,
                    robot=args.robot,
                    selector=args.workspace_camera or args.usb,
                    cloud_cameras=args.usb is None,
                    helper=helper,
                    execute=args.mode == "bench",
                    supervised=getattr(args, "supervised", False),
                    use_cli=args.use_rua_login,
                    maps=maps,
                    driver=driver,
                    grasp_only=getattr(args, "driver", None) == "astra-grasp",
                    workspace=WorkspaceReference(confirm_workspace)
                    if getattr(args, "driver", None) == "astra-grasp"
                    else None,
                    rehearsal=getattr(args, "rehearsal", None),
                    resume_occupied=getattr(args, "resume_occupied", None),
                )
            )
            ok = result["preflight_passed"] and not result["issue"]
            if args.mode == "bench":
                ok = ok and result["outcome"] == "placed" and result["parked"]
    print(json.dumps(result, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
