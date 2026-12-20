"""Local overhead viewer. Only the named USB camera, no microphone or RUA control."""

import argparse
import asyncio
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from cup_tracker.vision import cv, decode, np

from . import prop, rim

DEVICE = "USB Camera"


def source():
    """Avoid unstable macOS device numbers and never fall back to another camera."""
    ff = shutil.which("ffmpeg")
    if not ff:
        raise RuntimeError("Install ffmpeg with AVFoundation support")
    text = subprocess.run(
        [
            ff,
            "-nostdin",
            "-hide_banner",
            "-f",
            "avfoundation",
            "-list_devices",
            "true",
            "-i",
            "",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=6,
    ).stderr
    section = text.partition("AVFoundation video devices:")[2].partition(
        "AVFoundation audio devices:"
    )[0]
    names = re.findall(r"\[\d+\] (.+)", section)
    if [n.strip() for n in names if n.startswith(DEVICE)] != [DEVICE]:
        raise RuntimeError("Need a unique external USB Camera")
    return [
        ff,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "avfoundation",
        "-framerate",
        "30",
        "-video_size",
        "1280x720",
        "-pixel_format",
        "uyvy422",
        "-i",
        DEVICE + ":none",
        "-an",
        "-vf",
        "fps=12",
        "-f",
        "image2pipe",
        "-vcodec",
        "mjpeg",
        "-q:v",
        "2",
        "pipe:1",
    ]


class Overhead:
    """Discard old images. Monotonic timestamps indicate local delivery only."""

    def __init__(self):
        self.seq = 0
        self.stamp = 0.0
        self.image = None
        self.changed = asyncio.Event()
        self.error = None

    async def __aenter__(self):
        self.process = await asyncio.create_subprocess_exec(
            *await asyncio.to_thread(source),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            limit=4_194_304,
        )
        self.task = asyncio.create_task(self._read())
        return self

    async def _read(self):
        try:
            while True:
                jpeg = await self.process.stdout.readuntil(b"\xff\xd9")
                stamp = time.monotonic()
                im = decode(jpeg)
                if im.shape != (720, 1280, 3):
                    raise ValueError("Unexpected USB frame size")
                self.image = im
                self.stamp = stamp
                self.seq += 1
                self.changed.set()
        except (
            asyncio.IncompleteReadError,
            asyncio.LimitOverrunError,
            OSError,
            ValueError,
            cv.error,
        ) as exc:
            self.error = type(exc).__name__
        finally:
            self.changed.set()

    async def next(self, after=0, timeout=1):
        async with asyncio.timeout(timeout):
            while True:
                self.changed.clear()
                if self.error:
                    raise RuntimeError(f"USB feed unavailable ({self.error})")
                if self.seq > after and time.monotonic() - self.stamp <= 0.35:
                    return self.seq, self.stamp, self.image
                await self.changed.wait()

    async def __aexit__(self, *exc):
        self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)
        if self.process.returncode is None:
            self.process.terminate()
        try:
            await asyncio.wait_for(self.process.communicate(), 2)
        except TimeoutError:
            if self.process.returncode is None:
                self.process.kill()
            await self.process.communicate()
        self.image = None


def detect(im):
    return prop.detect_prop(im, prop.USB_PROFILE), rim.detect_rim(im)


async def locate(stream, reference=None, *, count=3):
    """Check consecutive overhead frames for one stationary target pair, in pixels."""
    seq = stream.seq
    first = reference
    for _ in range(count):
        seq, stamp, im = await stream.next(seq)
        p, c = await asyncio.to_thread(detect, im)
        if p.prop is None or c.rim is None:
            raise RuntimeError(
                f"USB identification withheld. Prop {p.reason}, cup {c.reason}"
            )
        xy = np.array([p.prop.center_px, c.rim.center_px, p.prop.lid_center_px])
        if first is None:
            first = xy
        if (
            np.max(np.linalg.norm(xy - first, axis=1)) > 6
            or time.monotonic() - stamp > 0.3
        ):
            raise RuntimeError("Overhead landmarks changed or observation delayed")
    return xy, im, p, c


def overlay(im, p, c):
    out = im.copy()
    for obj, name, color in [
        (p.prop, "PROP", (96, 245, 110)),
        (c.rim, "CUP", (255, 190, 20)),
    ]:
        if obj:
            xy = tuple(round(x) for x in obj.center_px)
            cv.ellipse(
                out,
                (obj.center_px, (obj.major_px, obj.minor_px), obj.angle_deg),
                color,
                2,
                cv.LINE_AA,
            )
            cv.drawMarker(out, xy, color, cv.MARKER_CROSS, 14, 2)
            cv.putText(
                out,
                name,
                (xy[0] - 22, round(xy[1] - obj.major_px / 2 - 12)),
                cv.FONT_HERSHEY_SIMPLEX,
                0.62,
                (15, 15, 15),
                4,
                cv.LINE_AA,
            )
            cv.putText(
                out,
                name,
                (xy[0] - 22, round(xy[1] - obj.major_px / 2 - 12)),
                cv.FONT_HERSHEY_SIMPLEX,
                0.62,
                color,
                2,
                cv.LINE_AA,
            )
    return out


async def benchmark(n, save, raw=False):
    folder = Path(tempfile.mkdtemp(prefix="overhead-")) if save else None
    samples = []
    positions = {"prop": [], "cup": []}
    async with Overhead() as stream:
        i, t, im = await stream.next(timeout=8)
        await asyncio.sleep(0.45)
        for _ in range(n):
            i, t, im = await stream.next(i, timeout=2)
            before = time.monotonic()
            if not raw:
                p, c = await asyncio.to_thread(detect, im)
                for name, obj in (("prop", p.prop), ("cup", c.rim)):
                    if obj:
                        positions[name].append(obj.center_px)
            samples.append((i, t, (time.monotonic() - before) * 1000))
        if folder:
            if not cv.imwrite(str(folder / "usb.png"), im):
                raise RuntimeError("Could not write overhead frame")
            if not raw:
                cv.imwrite(str(folder / "targets.png"), overlay(im, p, c))
            print("Private folder", folder)
    _, times, cost = np.array(samples).T
    print(
        "USB processed",
        n,
        "resolution",
        im.shape,
        "fps",
        round((n - 1) / (times[-1] - times[0]), 2),
        "p95 frame interval ms",
        round(1000 * np.percentile(np.diff(times), 95), 1),
        "p50 processing ms",
        round(np.median(cost), 1),
    )
    if not raw:
        print("Last frame", p, c)
        for name, points in positions.items():
            print(
                name,
                len(points),
                "/",
                n,
                "median px",
                np.round(np.median(points, axis=0), 1) if points else None,
                "span px",
                np.round(np.ptp(points, axis=0), 1) if points else None,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument(
        "--save",
        action="store_true",
        help="write last view to a private temporary directory",
    )
    parser.add_argument(
        "--raw", action="store_true", help="test the video stream without detection"
    )
    args = parser.parse_args()
    if not 2 <= args.frames <= 240:
        parser.error("Select 2 to 240 frames")
    asyncio.run(benchmark(args.frames, args.save, args.raw))
