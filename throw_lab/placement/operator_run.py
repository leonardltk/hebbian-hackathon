"""Continuous, operator-launched placement. Only the bench can start the loop."""

import argparse
import asyncio
import fcntl
import json
import os
import shutil
import sys
from datetime import datetime
from functools import partial
from pathlib import Path
from uuid import uuid4

from dotenv import dotenv_values

from .bench_evidence import BENCH_MODEL
from .bench_images import WorkspaceReference
from .bench_sdk import bench
from .continuous import next_cycle
from .react import AstraLoop
from .station import Registrations, Station

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "artifacts/trials/placement-01/standalone"
CONFIG = ROOT / ".local/placement-bench.json"


async def confirm_workspace(file, *, confirmed_at_launch=False):
    """Authorize one reference for this supervised application run."""
    if not sys.stdin.isatty():
        return False
    if confirmed_at_launch:
        print("  Using the first registered workspace view for this run.", file)
        return True
    print("\n  Check the full camera view and the actual workspace.")
    print("  Reference image", file)
    print("  Keep the reset, survey, pickup, carry and return paths clear.")
    print("  Stay at the stop. The app can start the next cycle automatically.")
    print(
        "  Type START to authorize this view, or Return to cancel  › ",
        end="",
        flush=True,
    )
    return await read_confirmation("START")


async def confirm_raised(tool_m, *, confirmed_at_launch=False):
    """Obtain bench clearance without blocking the camera or the RUA event reader."""
    print(
        "\n  RUA's normal return will be UPRIGHT at about",
        round(tool_m[2] * 1000),
        "mm.",
    )
    if confirmed_at_launch:
        print("  You confirmed support at power-off with --supervised.")
        return True
    print("  Power will switch off there. Confirm support for that pose and clearance")
    print(
        "  for the full return. This applies to subsequent cycles at the same return."
    )
    print(
        "  Type UPRIGHT to confirm, or press Return to leave motion locked  › ",
        end="",
        flush=True,
    )
    return await read_confirmation("UPRIGHT")


async def read_confirmation(expected):
    loop = asyncio.get_running_loop()
    answer = loop.create_future()

    def read_line():
        if not answer.done():
            answer.set_result(sys.stdin.readline().strip())

    loop.add_reader(sys.stdin.fileno(), read_line)
    try:
        return await answer == expected
    finally:
        loop.remove_reader(sys.stdin.fileno())


def progress(stage, event, fields):
    # Report only allowlisted RUA telemetry and validated enum responses.
    prefix = datetime.now().strftime("%H:%M:%S")
    if event == "cloud_cameras":
        print(
            prefix,
            " RUA Cloud · wrist",
            fields["wrist"],
            "· workspace",
            fields["workspace"],
            flush=True,
        )
    elif event == "camera_wait":
        reason = {
            "workspace_offline": "Waiting for the workspace camera",
            "wrist_offline": "Waiting for the wrist camera",
            "camera_throttled": "RUA Cloud rate limit. Waiting before retrying the camera read.",
            "inventory_unavailable": "Waiting for camera inventory",
            "workspace_stale": "Waiting for a new workspace frame",
        }.get(fields["reason"], "Waiting for cloud video")
        print(prefix, " RUA Cloud ", reason, flush=True)
    elif event == "camera_receipt":
        counts = ", ".join(
            f"{name} {count}" for name, count in fields["distinct_images"].items()
        )
        print(
            prefix,
            f" Preview only · {fields['round_trip_ms']} ms round trip · distinct images {counts}",
            flush=True,
        )
    elif event == "reset_rehearsal":
        print(
            prefix,
            " Checking the route from the current hold to upright in MuJoCo.",
            flush=True,
        )
    elif event == "reset_rehearsed":
        print(
            prefix, " Simulated reset passed. RUA confirmed the same hold.", flush=True
        )
    elif event == "camera_ready":
        print(prefix, " RUA Cloud · fresh workspace video ready.", flush=True)
    elif event in ("initial_feedback", "feedback"):
        state = fields["state"]
        print(
            prefix,
            " RUA     ",
            state["mode"],
            "  ",
            stage.replace("_", " "),
            flush=True,
        )
    elif event == "advice":
        view = fields.get("secondary_assessment") or {}
        print(
            prefix,
            " Astra   ",
            fields["decision"].replace("_", " "),
            "  ·  cloud",
            view.get("task_pill", "unavailable").replace("_", " "),
            "  ·  cup",
            view.get("burgundy_cup", "unavailable").replace("_", " "),
            flush=True,
        )
    elif event in ("accepted", "verified"):
        print(
            prefix,
            " RUA     ",
            stage.replace("_", " "),
            event,
            str(fields["job_id"])[:8],
            flush=True,
        )
    elif event == "power_request":
        print(prefix, " RUA     ", stage.replace("_", " "), "requested", flush=True)
    elif event == "reset_plan":
        print(
            prefix,
            " Reset   ",
            "Already upright. Verifying."
            if fields["already_upright"]
            else "Checking the empty arm before the upright move.",
            flush=True,
        )
    elif event == "reset_verified":
        print(
            prefix,
            " Reset    Verified upright at",
            round(fields["measured"]["reported_tool_m"][2] * 1000),
            "mm.",
            flush=True,
        )
    elif event in (
        "feedback_gap",
        "feedback_change",
        "session_wait",
        "wait_interrupted",
    ):
        print(
            prefix,
            " RUA     ",
            fields["reason"].replace("_", " "),
            " · waiting for RUA, no new commands",
            flush=True,
        )
    elif event == "feedback_restored":
        print(
            prefix,
            " RUA      Fresh feedback received. Checking the observation.",
            flush=True,
        )
    elif event == "feedback_reconciled":
        print(prefix, " RUA      Feedback verified. No command repeated.", flush=True)
    elif event == "waiting_for_pill":
        print(
            prefix,
            " Waiting for one or two separate capsules on the purple plate.",
            flush=True,
        )
    elif event in ("session_refused", "http_error"):
        print(
            prefix,
            " RUA      HTTP",
            fields["status"],
            fields["reason"].replace("_", " "),
            flush=True,
        )
    elif event == "supervision_required":
        print(
            "\nOperator review required. Keep clear and check RUA. No automatic retry.",
            flush=True,
        )
    elif event == "external" and stage.startswith("astra_"):
        print(
            prefix,
            " cloud     ",
            "Frame",
            fields["index"],
            "for Astra",
            stage[6:].replace("_", " "),
            flush=True,
        )


def verified_return(result, *, grasp_only):
    if not result.get("reset_verified") or bool(result.get("grasp_only")) != grasp_only:
        return None
    if grasp_only and (
        result.get("secondary_assessments") != 1
        or result.get("observed_descent") != "descent_observed"
        or not result.get("contents_stable")
    ):
        return None
    return next_cycle(result, full_driver=not grasp_only)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--preflight",
        action="store_true",
        help="Check RUA Cloud without acquiring control or calling Astra.",
    )
    mode.add_argument(
        "--supervised",
        action="store_true",
        help=(
            "Confirm exclusive control, empty jaws, clear paths, supervision at the "
            "stop and support at power-off, including upright. Powered reset still requires RESET."
        ),
    )
    parser.add_argument(
        "--driver", choices=("astra", "astra-grasp"), default="astra-grasp"
    )
    args = parser.parse_args(argv)
    if not args.preflight and not sys.stdin.isatty():
        raise SystemExit(
            "Start this application from the bench in an interactive terminal."
        )
    # A second launcher must not wait behind the first for the cloud device
    # and silently take over when the first cycle closes its camera.
    with CONFIG.with_suffix(".lock").open("a") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(
                "Pick and Drop is already open. Use the existing Terminal window."
            ) from None
        return run_station(
            grasp_only=args.driver == "astra-grasp",
            confirmed_at_launch=args.supervised,
            preflight=args.preflight,
        )


def run_station(*, grasp_only=True, confirmed_at_launch=False, preflight=False):
    config = json.loads(CONFIG.read_text())
    station_dir = RUNS / config["station"]
    station = Station.load(station_dir / "station.json")
    if (
        station.identity.robot_id != config["robot"]
        or station.key != config["station_key"]
    ):
        raise SystemExit("The selected robot or station changed. No connection made.")
    maps = Registrations.model_validate_json((station_dir / "survey.json").read_bytes())
    maps.validate_for(station)
    helper = ROOT / ".local/placement-cloud-preview"
    if not shutil.which("rua"):
        raise SystemExit("The RUA CLI is missing.")
    if preflight:
        output = RUNS / (
            "preflight-" + datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:6]
        )
        print(
            "Checking RUA Cloud without a control session, motion or Astra.", flush=True
        )
        result = asyncio.run(
            bench(
                station,
                output,
                robot=config["robot"],
                selector=config.get("workspace_camera"),
                helper=None,
                cloud_cameras=True,
                execute=False,
                use_cli=True,
                maps=maps,
                rehearsal=RUNS / config["rehearsal"],
                upright_reference=RUNS / config["upright_reference"]
                if config["upright_reference"] is not None
                else None,
                progress=progress,
            )
        )
        print("Arm state", result.get("last_observed_mode") or "unconfirmed")
        print("Evidence", output / "result.json")
        if result.get("cancelled"):
            return 130
        if result.get("issue") or not result["preflight_passed"]:
            print("Preflight stopped.", result.get("issue") or "No verified start.")
            return 1
        if result["requires_rehearsal"]:
            print("The current pose requires a matching rehearsal.")
            return 1
        print("Read-only checks passed. Motion remains locked.")
        return 0
    if (
        os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        != "https://api.openai.com/v1"
    ):
        raise SystemExit("Select the official OpenAI API endpoint.")
    key = os.getenv("OPENAI_API_KEY") or dotenv_values(
        ROOT / ".env.local", interpolate=False
    ).get("OPENAI_API_KEY")
    if not key:
        raise SystemExit("Missing OpenAI API key. No connection made.")
    arm = station.identity
    camera = config.get("workspace_camera") or "auto workspace"
    review = "one grasp review" if grasp_only else "review at each stage"
    print("\n  PICK AND DROP  /  Continuous supervised operation\n")
    print(f"  Robot     {config['label']}  ·  {arm.arm}  ·  {arm.serial}")
    print(f"  Cameras   RUA Cloud  ·  {camera} + {arm.wrist}")
    print(f"  Astra     {BENCH_MODEL}  ·  {review} per attempt")
    print("\n  Place one or two separate brown capsules on the purple plate.")
    print("  The arm picks one per cycle. Keep cables clear of the finger paths.")
    print("  The app sends camera views to Astra and records each cycle.")
    print("  After a verified drop and return, the next pill starts another cycle.")
    print("  Stay at the local stop. The app can wait indefinitely for feedback.")
    print("  Ctrl-C exits the app. An accepted RUA job can continue.")
    print("  Check the job and power state in RUA before approaching the arm.")
    if confirmed_at_launch:
        print("\n  Bench checks confirmed with --supervised for this run.")
    else:
        print("\n  Check exclusive control, empty jaws, support and clear paths for")
        print("  reset, survey, descent, pickup, carry and return.")
        if grasp_only:
            print("  Checking home before opening the workspace preview.")
        elif (
            input("\n  Type START to begin, or press Return to cancel  › ").strip()
            != "START"
        ):
            print("Canceled before connection.")
            return 0
    workspace = (
        WorkspaceReference(
            partial(confirm_workspace, confirmed_at_launch=confirmed_at_launch)
        )
        if grasp_only
        else None
    )
    previous_return = None
    while True:
        output = RUNS / (
            "bench-" + datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:6]
        )
        print("\n  Log", output, "\n", flush=True)
        result = asyncio.run(
            bench(
                station,
                output,
                robot=config["robot"],
                selector=config.get("workspace_camera"),
                cloud_cameras=True,
                helper=helper,
                execute=True,
                supervised=True,
                use_cli=True,
                maps=maps,
                driver=AstraLoop(BENCH_MODEL, api_key=key),
                grasp_only=grasp_only,
                rehearsal=RUNS / config["rehearsal"],
                progress=progress,
                preview=True,
                watch_plate=True,
                previous_return=previous_return,
                upright_reference=RUNS / config["upright_reference"]
                if config["upright_reference"] is not None
                else None,
                confirm_raised=partial(
                    confirm_raised, confirmed_at_launch=confirmed_at_launch
                ),
                workspace=workspace,
            )
        )
        print("\n  Outcome  ", result["outcome"].replace("_", " "))
        print("  RUA      ", result.get("last_observed_mode") or "unconfirmed")
        print("  Jobs     ", result["verified_jobs"], "verified of", result["jobs"])
        print(
            "  Astra    ",
            result.get("secondary_assessments", 0),
            "secondary-camera assessments",
        )
        print(
            "  Recovery ",
            result["feedback_recoveries"],
            "verified of",
            result["feedback_interruptions"],
            "interruptions",
        )
        for reason in dict.fromkeys((result.get("task_issue"), result.get("issue"))):
            if reason:
                print("  Issue    ", reason)
        if result.get("parked"):
            print("  RUA confirmed normal return and disabled state.")
        else:
            print(
                "  Normal return was not confirmed. Check the arm in RUA. No automatic retry."
            )
        print("\n  Evidence ", output / "result.json", flush=True)
        if result.get("cancelled"):
            print("  Stopped. An accepted RUA job can still be active. Check RUA.")
            return 130
        previous_return = verified_return(result, grasp_only=grasp_only)
        if previous_return:
            print("\n  Placement verified. Watching for the next pill.\n", flush=True)
            continue
        # Never turn an unresolved cycle into an automatic second attempt.
        print("\n  Motion locked. Review the last job and the arm in RUA.")
        if grasp_only or confirmed_at_launch:
            return 1
        print("  After resolving the issue, confirm exclusive control, a clear path,")
        print("  empty jaws and supervision at the stop before a new run.")
        while (
            input(
                "  Type START for a new supervised run, or Control-C to exit  › "
            ).strip()
            != "START"
        ):
            print("  Still locked. No commands sent.")
        previous_return = None


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (KeyboardInterrupt, EOFError):
        print(
            "\nInterrupted. A job accepted by RUA can still be active. Verify the arm in RUA."
        )
        sys.exit(1)
    except Exception as exc:  # noqa: BLE001 - Keep private device and API errors out of the terminal.
        print(
            "Application stopped.",
            type(exc).__name__,
            "Check RUA before approaching the arm.",
        )
        sys.exit(1)
