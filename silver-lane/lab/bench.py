"""Keep one Silver Lane SDK and wrist subscription warm between supervised steps.

Starts read-only. An explicit --survey option permits a separate, single high
view command after observation. There is no queue, automatic motion or homing.
"""

import argparse
import asyncio
import json
import os
import sys
import tempfile
import time
from collections import Counter, deque
from contextlib import nullcontext
from pathlib import Path

from cup_tracker.feed import SERIAL, WORKSPACE, require
from cup_tracker.safety import age_ms
from cup_tracker.vision import cv, np
from silver_lane import INVENTORY, API, ARM_ID, ROBOT, ROLE, read_token

from .feedback import check_state
from .health import Changes, Reading, continuous
from .jog_console import owner
from .motion_timing import LOG, measure
from .overhead import Overhead, detect, overlay
from .survey import survey
from .telemetry import BenchClient
from .video import WarmWrist


def save(folder, i, a, f):
    base = folder / f"scene-{i}"
    require(cv.imwrite(str(base.with_suffix(".png")), f.image), "Write failed")
    base.with_suffix(".json").write_text(a.model_dump_json())
    print("Saved", base, f.image.shape, flush=True)


async def observe(client, video, seen, overhead=None):
    changes = Changes()
    while True:
        try:
            state = await asyncio.wait_for(client.state(), 2)
            require(
                state.robot == SERIAL
                and len(state.arms) == 1
                and state.arms[0].arm == ROLE,
                "Arm identity changed",
            )
            (a,) = state.arms
        except (OSError, TimeoutError, RuntimeError, ValueError):
            a = None
        row = Reading.capture(a, video, overhead)
        seen.append(row)
        for msg in changes.observe(row):
            print(time.strftime("%H:%M:%S"), msg, flush=True)
        # Avoid repeatedly querying a missing controller. The camera loop stays live.
        await asyncio.sleep(
            0.8 if row.state in ("faulted", "no feedback", "unavailable") else 0.1
        )


def stats(seen, usb=False):
    if len(seen) < 2:
        return
    dt = seen[-1].arrived - seen[0].arrived
    print(
        "Samples",
        dict(Counter(r.state for r in seen)),
        "longest fresh idle span s",
        round(continuous(seen), 2),
    )
    fields = [("joint_ms", "joint age"), ("wrist_ms", "wrist arrival age")]
    if usb:
        fields.append(("usb_ms", "USB arrival age"))
    for key, name in fields:
        vals = [v for row in seen if (v := getattr(row, key)) is not None]
        latest = getattr(seen[-1], key)
        print(
            name,
            "ms p50 p95 latest",
            np.round(np.percentile(vals, [50, 95])).astype(int) if vals else None,
            round(latest) if latest is not None else None,
            "missing",
            len(seen) - len(vals),
            "/",
            len(seen),
        )
    print(
        "fps",
        round((seen[-1].frames - seen[0].frames) / dt, 1) if dt > 0 else None,
        "in",
        round(dt, 1),
        "s",
        flush=True,
    )


async def bench(allow, usb=False, check_seconds=None):
    require(not allow or check_seconds is None, "Diagnostics cannot control the arm")
    os.umask(0o077)
    folder = Path(tempfile.mkdtemp(prefix="silver-lane-"))
    print("Local observation folder", folder, flush=True)
    seen = deque(maxlen=65 if check_seconds is None else 12 * check_seconds + 1)
    async with BenchClient(API, robot=ROBOT, bearer_token=read_token()) as client:
        (r,) = [
            r
            for r in await client.list_robots()
            if r.id == ROBOT and r.workspace_id == WORKSPACE
        ]
        (entry,) = r.arms
        require(
            entry.id == ARM_ID
            and entry.role == ROLE
            and entry.name == INVENTORY,
            "Wrong arm",
        )
        print("Inventory", r.readiness, entry.feedback_age_ms, flush=True)
        async with (
            WarmWrist(client) as video,
            Overhead() if usb else nullcontext() as overhead,
        ):
            watcher = asyncio.create_task(observe(client, video, seen, overhead))
            if check_seconds is not None:
                try:
                    await asyncio.wait_for(asyncio.shield(watcher), check_seconds)
                except TimeoutError:
                    stats(seen, usb)
                    if overhead is not None:
                        await table(ov=overhead, folder=folder, i=0, write=False)
                finally:
                    watcher.cancel()
                    await asyncio.gather(watcher, return_exceptions=True)
                return
            reader = asyncio.StreamReader()
            transport, _ = await asyncio.get_running_loop().connect_read_pipe(
                lambda: asyncio.StreamReaderProtocol(reader), sys.stdin
            )
            try:
                for i in range(200):
                    print("bench", i, "ready", flush=True)
                    line = await asyncio.wait_for(reader.readline(), 180)
                    entered = time.monotonic()
                    if not line or line.strip() == b"quit":
                        return
                    try:
                        stats(seen, usb)
                        args = line.decode().strip().split()
                        if overhead and args and args[0] == "table":
                            await table(ov=overhead, folder=folder, i=i)
                            continue
                        if not args or args[0] == "status":
                            print(
                                "Video",
                                video.error or getattr(video, "info", "starting"),
                            )
                            session = await asyncio.wait_for(client.get_session(), 3)
                            print(
                                "Session",
                                session.phase.state if session else None,
                                sum(
                                    p.disconnected_unix_nano is None
                                    for p in session.clients
                                )
                                if session
                                else 0,
                            )
                            (a,) = (await asyncio.wait_for(client.state(), 2)).arms
                            print(
                                a.mode,
                                "r",
                                a.revision,
                                "joint deg",
                                np.round(np.degrees(a.measured_joints), 3),
                                "jaw",
                                a.gripper_opening,
                                "fault",
                                a.fault,
                                a.interlocks,
                                a.active_trip,
                                "age",
                                round(age_ms(a)) if a.sampled_unix_nano else None,
                            )
                            continue
                        if args[0] == "snap":
                            async with video.pin() as stream:
                                frame = await stream.next(stream.count, timeout=4)
                            a = check_state(await client.state())
                            require(
                                -100 < age_ms(a) < 500
                                and frame.age_ms < 400
                                and a.mode in ("disabled", "holding")
                                and not a.active_command,
                                "Stale or moving",
                            )
                        elif args[0] in ("preview", "survey", "enable-view"):
                            require(
                                allow or args[0] == "preview", "Disabled for this bench"
                            )
                            # Expected pose is explicit, never taken from an unreviewed target.
                            require(
                                len(args) == 13,
                                "Expected 5 start and 5 target degrees, jaw fraction, min height in m",
                            )
                            q = np.array(args[1:], float)
                            require(np.isfinite(q).all(), "Invalid numbers")
                            trace = (
                                measure(args[0], entered, path=LOG)
                                if args[0] != "preview"
                                else nullcontext()
                            )
                            with trace:
                                async with video.pin() as stream:
                                    a, frame, limits = await survey(
                                        client,
                                        np.radians(q[:5]),
                                        np.radians(q[5:10]),
                                        opening=q[10],
                                        min_height=q[11],
                                        execute=args[0] != "preview",
                                        enable=args[0] == "enable-view",
                                        stream=stream,
                                        overhead=overhead,
                                    )
                            (folder / "limits.json").write_text(json.dumps(limits))
                        else:
                            raise ValueError("Unknown instruction")
                        print(
                            "Pose",
                            a.mode,
                            np.round(np.degrees(a.measured_joints), 3),
                            a.gripper_opening,
                            "xyz mm",
                            np.round(np.array(a.tool.position) * 1000, 1),
                        )
                        save(folder, i, a, frame)
                        if overhead:
                            await table(ov=overhead, folder=folder, i=i)
                    except Exception as e:  # noqa: BLE001 - redact SDK transport errors
                        # Network errors must not leak headers, room grants or credentials.
                        print(
                            "Halted",
                            type(e).__name__,
                            str(e)[:160]
                            if type(e) in (ValueError, RuntimeError)
                            else "",
                            flush=True,
                        )
                    if reader._buffer:
                        print("Extra input discarded. Closing.", flush=True)
                        return
            finally:
                transport.close()
                watcher.cancel()
                await asyncio.gather(watcher, return_exceptions=True)


async def table(ov, folder, i, *, write=True):
    seq, stamp, im = await ov.next(ov.seq, timeout=3)
    p, c = await asyncio.to_thread(detect, im)
    base = folder / f"table-{i}"
    if write:
        require(
            cv.imwrite(str(base.with_suffix(".png")), im), "Could not write table image"
        )
        require(
            cv.imwrite(str(folder / f"marked-{i}.png"), overlay(im, p, c)),
            "Could not save landmarks",
        )
    print(
        "Table",
        base if write else "live",
        "seq",
        seq,
        "age ms",
        round((time.monotonic() - stamp) * 1e3),
        "prop",
        p.prop.center_px if p.prop else p.reason,
        "cup",
        c.rim.center_px if c.rim else c.reason,
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--survey",
        action="store_true",
        help="allow explicit supervised high views only",
    )
    parser.add_argument(
        "--overhead",
        action="store_true",
        help="include external USB Camera with a target check",
    )
    parser.add_argument(
        "--check-seconds",
        type=int,
        help="read-only diagnostics for 3–180 seconds, no images saved",
    )
    args = parser.parse_args()
    if args.check_seconds is not None and (
        args.survey or not 3 <= args.check_seconds <= 180
    ):
        parser.error("Choose a 3–180 second read-only check without --survey")
    if args.survey and not sys.stdin.isatty():
        parser.error("Supervised views require a terminal")
    # The jog terminal and the tabletop bench share a single live operator lock.
    # A read-only observer never claims it or connects for control.
    with owner(live=True) if args.survey else nullcontext():
        asyncio.run(bench(args.survey, args.overhead, args.check_seconds))


if __name__ == "__main__":
    main()
