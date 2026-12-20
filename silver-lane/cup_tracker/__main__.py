"""Inspect the wrist feed by default. Physical tracking must be selected explicitly."""

import argparse
import asyncio
from math import degrees

from hebbian_rua import RuaClient

from silver_lane import API, ROBOT, ROLE, read_token

from .feed import Wrist, assigned
from .loop import CameraLoop, follow, observe
from .safety import age_ms


async def run(args):
    async with RuaClient(API, robot=ROBOT, bearer_token=read_token()) as client:
        _, s = await assigned(client)
        (a,) = s.arms
        print(
            "Initial",
            a.mode,
            [round(degrees(v), 2) for v in a.measured_joints],
            flush=True,
        )
        async with (
            Wrist(client, source=args.source) as stream,
            CameraLoop(stream) as video,
        ):
            try:
                if args.follow:
                    await follow(client, video, args.seconds, args.observer)
                else:
                    await observe(client, video, args.seconds)
            finally:
                print("Video", video.summary(), flush=True)
                try:
                    a = await asyncio.wait_for(client.arm(ROLE).state(), 2)
                    print(
                        "Last sample",
                        a.mode,
                        [round(degrees(v), 2) for v in a.measured_joints],
                        "age_ms",
                        round(age_ms(a)) if a.sampled_unix_nano else "unavailable",
                        "fault",
                        bool(a.fault),
                        "interlocked",
                        bool(a.interlocks),
                        flush=True,
                    )
                except (TimeoutError, RuntimeError, ConnectionError, LookupError):
                    print(
                        "Current state unknown. Treat the arm as powered.", flush=True
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seconds", type=int, default=15, help="Test length, 1 to 15 seconds"
    )
    parser.add_argument(
        "--source",
        choices=["rtc", "jpeg"],
        default="rtc",
        help="LiveKit video or read-only SDK snapshots",
    )
    parser.add_argument(
        "--follow",
        action="store_true",
        help="Move pan and wrist within the test envelope",
    )
    parser.add_argument(
        "--supervised",
        action="store_true",
        help="Confirm live local operator, clear sweep and cup beyond reach",
    )
    parser.add_argument(
        "--observer", help="One previously coordinated, non-controlling RUA observer"
    )
    args = parser.parse_args()
    if args.follow and (not args.supervised or args.source != "rtc"):
        parser.error(
            "Motion requires direct video and --supervised. Read ARM.md first."
        )
    if not 1 <= args.seconds <= 15:
        parser.error("Choose a duration from 1 to 15 seconds.")
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        raise SystemExit(
            "Interrupted. Check the arm is holding and keep it supervised."
        ) from None
    except (RuntimeError, TimeoutError, ConnectionError) as exc:
        raise SystemExit(f"Stopped. {type(exc).__name__} {str(exc)[:200]}") from None


if __name__ == "__main__":
    main()
