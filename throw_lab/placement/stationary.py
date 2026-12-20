"""Check cameras or run one guided placement with stationary observations."""

import asyncio
import json
from datetime import datetime

from ..trials.vision import Unobserved
from .usb import HELPER, check_inputs, check_video, devices


async def confirm_workspace(file):
    from .operator_run import read_confirmation

    print("Check both views and the actual workspace. Reference image", file)
    print("Confirm empty jaws, clear paths and support at power-off. Stay at the stop.")
    print("Type START for one cycle, or Return to cancel > ", end="", flush=True)
    if not await read_confirmation("START"):
        return False
    print("Move hands clear of the keyboard and cameras. Checking the full view again.")
    await asyncio.sleep(3)
    return True


def run_bench(args):
    import fcntl
    import sys

    from .bench_evidence import BENCH_MODEL
    from .bench_images import WorkspaceReference
    from .bench_sdk import bench
    from .model_options import astra_key
    from .operator_run import CONFIG, RUNS, confirm_raised, progress
    from .react import AstraLoop
    from .station import Registrations, Station

    if args.start and not sys.stdin.isatty():
        raise SystemExit("Use an interactive terminal at the bench.")
    config = json.loads(CONFIG.read_text())
    folder = RUNS / config["station"]
    station = Station.load(folder / "station.json")
    if (
        station.key != config["station_key"]
        or station.identity.robot_id != config["robot"]
    ):
        raise SystemExit("Station changed. Check the bench settings.")
    maps = Registrations.model_validate_json((folder / "survey.json").read_bytes())
    output = RUNS / datetime.now().strftime("stationary-%Y%m%d-%H%M%S-%f")
    print(
        "Robot",
        config["label"],
        "arm",
        station.identity.arm,
        "adapter",
        station.identity.serial,
    )
    print(
        "Overhead",
        args.overhead or "RUA Cloud",
        "wrist",
        args.wrist or station.identity.wrist,
    )
    if (
        args.start
        and args.cloud
        and not HELPER.with_name("placement-cloud-preview").is_file()
    ):
        raise SystemExit(
            "Build the cloud preview helper first. See the placement guide."
        )
    if not args.wrist:
        print("Cloud capture times are unknown. This mode assumes short video delays.")
        print("The app cannot verify landing time. There is no automatic repeat.")
    if args.start:
        print(
            "One physical cycle. Both views go to Astra before START. Stay at the local stop."
        )
        print(
            "Check both views, exclusive control, empty jaws, clear paths and support at power-off."
        )
    else:
        print("Read-only preflight. No control, motion or Astra.")
    with CONFIG.with_suffix(".lock").open("a") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another placement launcher is active.") from None
        if json.loads(CONFIG.read_bytes()) != config:
            raise SystemExit("Bench settings changed. Restart the app.")
        driver = AstraLoop(BENCH_MODEL, api_key=astra_key()) if args.start else None
        if args.start and config["upright_reference"] is None:
            from .home import prepare

            try:
                config, station, maps = asyncio.run(
                    prepare(
                        CONFIG,
                        config,
                        station,
                        maps,
                        output.with_name("home-" + output.name),
                    )
                )
            except (Unobserved, ValueError, OSError, TimeoutError) as exc:
                raise SystemExit(
                    f"Startup stopped. {exc or type(exc).__name__}. Check RUA before restarting."
                ) from None
        result = asyncio.run(
            bench(
                station,
                output,
                robot=config["robot"],
                selector=config.get("workspace_camera")
                if args.cloud
                else args.overhead,
                helper=HELPER.with_name("placement-cloud-preview")
                if args.cloud
                else HELPER,
                cloud_cameras=args.cloud,
                settled_cloud=args.cloud,
                external_workspace=config.get("external_workspace")
                if args.cloud
                else None,
                usb_inputs=None if args.cloud else (args.overhead, args.wrist),
                execute=args.start,
                supervised=args.start,
                use_cli=True,
                maps=maps,
                grasp_only=args.start,
                driver=driver,
                preview=args.start or not args.cloud,
                progress=progress,
                rehearsal=RUNS / config["rehearsal"],
                upright_reference=RUNS / config["upright_reference"]
                if config["upright_reference"] is not None
                else None,
                confirm_raised=confirm_raised,
                workspace=WorkspaceReference(confirm_workspace) if args.start else None,
            )
        )
    print("Evidence", output / "result.json")
    print("Arm", result.get("last_observed_mode"), "Jobs", result["jobs"])
    if result.get("issue"):
        print(result["issue"])
    if args.start:
        print("Outcome", result["outcome"], "Normal return confirmed", result["parked"])
        if not result["parked"]:
            print("Check the arm and any accepted job in RUA before approaching.")
        return 0 if result["parked"] and result["outcome"] == "placed" else 1
    if (
        result["preflight_passed"]
        and not result["requires_rehearsal"]
        and not result["issue"]
    ):
        print("Read-only checks passed. No motion requested.")
    elif result["requires_rehearsal"] and result["preflight_passed"]:
        print("This start requires rehearsal.")
    return (
        0
        if result["preflight_passed"]
        and not result["issue"]
        and not result["requires_rehearsal"]
        else 1
    )


def main(argv=None):
    import argparse

    from .journal import Journal

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--overhead")
    source.add_argument(
        "--cloud",
        action="store_true",
        help="Use both cloud cameras with unverified capture times",
    )
    wrist = parser.add_mutually_exclusive_group()
    wrist.add_argument("--wrist")
    wrist.add_argument(
        "--settled-wrist",
        action="store_true",
        help="Check untimed cloud wrist frames after a stationary wait",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument(
        "--start", action="store_true", help="Start one guided physical placement"
    )
    args = parser.parse_args(argv)
    if args.cloud:
        if args.wrist or args.settled_wrist or not (args.preflight or args.start):
            parser.error("Use --cloud with --preflight or --start only.")
        return run_bench(args)
    if not args.overhead:
        if args.wrist or args.settled_wrist or args.preflight or args.start:
            parser.error("Select an overhead device too.")
        rows = devices()
        for row in rows:
            print(row["id"], row["name"])
        if not rows:
            print("No external USB cameras detected.")
            return 1
        return 0
    check_inputs(args.overhead, args.wrist)
    if args.preflight or args.start:
        if not args.wrist and not args.settled_wrist:
            parser.error("Choose --wrist ID or --settled-wrist explicitly.")
        return run_bench(args)
    if args.settled_wrist:
        parser.error("Use --preflight to check the cloud wrist.")
    path = (
        HELPER.parents[1]
        / "artifacts"
        / datetime.now().strftime("usb-%Y%m%d-%H%M%S-%f")
    )
    log = Journal(path)
    try:
        asyncio.run(check_video(args.overhead, args.wrist, log))
    except (TimeoutError, Unobserved, OSError) as exc:
        raise SystemExit(f"USB check stopped. {exc or type(exc).__name__}") from None
    print("USB timestamps advanced. No robot connection or motion.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
