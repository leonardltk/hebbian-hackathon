"""Continuous, operator-launched placement. Only the bench can start the loop."""

import argparse
import asyncio
import fcntl
import json
import os
import shutil
import sys
from datetime import datetime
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


async def confirm_workspace(file):
    """Authorize one reference for this supervised application run."""
    if not sys.stdin.isatty():
        return False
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


async def confirm_raised(tool_m):
    """Obtain bench clearance without blocking the camera or the RUA event reader."""
    print(
        "\n  RUA's normal return will be UPRIGHT at about",
        round(tool_m[2] * 1000),
        "mm.",
    )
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
            "inventory_unavailable": "Waiting for camera inventory",
            "workspace_stale": "Waiting for a new workspace frame",
        }.get(fields["reason"], "Waiting for cloud video")
        print(prefix, " RUA Cloud ", reason, flush=True)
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
            " Waiting  for a clear, stable view of one pill on the purple plate.",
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--driver", choices=("astra", "astra-grasp"), default="astra-grasp"
    )
    args = parser.parse_args(argv)
    if not sys.stdin.isatty():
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
        return run_station(grasp_only=args.driver == "astra-grasp")


def run_station(*, grasp_only=True):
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
    mode = "CONTINUOUS SUPERVISED MODE"
    print(f"\n  PICK AND DROP    /    {mode}\n")
    print(
        " ",
        config["label"],
        " · ",
        station.identity.arm,
        " · ",
        station.identity.serial,
    )
    print(
        " RUA Cloud ",
        config.get("workspace_camera") or "auto workspace",
        " + ",
        station.identity.wrist,
        " · ",
        BENCH_MODEL,
    )
    print(
        "\n  Place the brown pill on the purple plate. The burgundy cup can contain pills."
    )
    print(
        "  RUA reports arm state and executes motion. Astra reviews fresh cloud work-area"
    )
    print("  images and wrist views. The app records each cycle separately.")
    if grasp_only:
        print("  One Astra grasp decision. Local checks control the rest of the cycle.")
        print("  The app watches locally without model calls. After a verified drop")
        print("  and normal return, it waits for the next eligible pill.")
    else:
        print(
            "  After a verified drop and normal return, the app starts the next cycle"
        )
        print("  automatically when Astra sees a pill on the plate. Stay at the stop.")
    print(
        "  Press Control-C to exit. The app can wait indefinitely for fresh feedback."
    )
    print("  Keep the area clear and stay at the local stop. Closing this window does")
    print(
        "  not cancel a RUA job. Check the final RUA power status before approaching."
    )
    print(
        "\n  Confirm exclusive control, supervision, empty jaws, support and clearance"
    )
    print("  for the upright reset, descent, pickup, carry and RUA's normal return.")
    print("  If RUA reports an upright return, the app will ask about support first.")
    workspace = WorkspaceReference(confirm_workspace) if grasp_only else None
    if grasp_only:
        print("  Opening the read-only preview for startup authorization.")
    elif (
        input(
            "\n  Type START for continuous operation, or press Return to cancel  › "
        ).strip()
        != "START"
    ):
        print("Canceled before connection.")
        return 0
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
                upright_reference=RUNS / config["upright_reference"],
                confirm_raised=confirm_raised,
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
        if grasp_only:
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
