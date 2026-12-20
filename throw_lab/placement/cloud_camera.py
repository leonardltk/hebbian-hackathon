"""Timestamped workspace observations from the same RUA robot as the wrist."""

import asyncio
import io
import time
from contextlib import suppress

import numpy as np
from hebbian_rua import HttpError
from hebbian_rua.client.server_types import CameraUnavailable
from PIL import Image

from ..trials.vision import Unobserved
from .bench_images import BENCH
from .journal import save


def calibrated_image(jpeg, size):
    """Preserve the full field of view. Never stretch or crop a new camera."""
    with Image.open(io.BytesIO(jpeg), formats=("JPEG",)) as src:
        if src.width * size[1] != src.height * size[0]:
            raise Unobserved(
                f"Cloud image {src.width} x {src.height} differs from the calibrated "
                f"{size[0]} x {size[1]} aspect ratio. Register the new view."
            )
        rgb = src.convert("RGB")
        if rgb.size != size:
            rgb = rgb.resize(size, Image.Resampling.LANCZOS)
        return np.asarray(rgb)


class CloudCamera:
    survey = True

    def __init__(self, client, identity, selector, log, *, preview=None):
        self.client, self.identity, self.log = client, identity, log
        self.name = selector
        self.preview = preview
        self.viewer = None
        self.reader = None
        self.changed = asyncio.Event()
        self.latest = None
        self.index = 0
        self.last_exposure = None
        self.recording = None
        self.barrier = 0
        self.last_issue = None

    def waiting(self, reason):
        if self.last_issue != reason:
            if self.viewer and self.viewer.returncode is None:
                with suppress(BrokenPipeError, ConnectionResetError):
                    self.viewer.stdin.write(bytes(4))
            self.log.event("setup", "camera_wait", reason=reason)
            self.last_issue = reason

    async def discover(self):
        wrist = self.identity.wrist
        while True:
            try:
                robot = await self.client.describe_robot()
                if (
                    robot.robot != self.identity.profile
                    or self.identity.arm not in robot.arms
                ):
                    raise Unobserved(
                        "Cloud camera inventory belongs to a different robot profile"
                    )
                inventory = {c.name: c.available for c in robot.cameras or ()}
                choices = [
                    n
                    for n in inventory
                    if n != wrist
                    and "wrist" not in n.lower()
                    and not n.startswith("sim_")
                ]
                if not self.name and len(choices) > 1:
                    self.log.event("setup", "camera_ambiguity", candidates=choices)
                    raise Unobserved(
                        "Multiple workspace feeds. Set workspace_camera in .local/placement-bench.json"
                    )
                if not self.name and choices:
                    self.name = choices[0]
                if self.name == wrist or (
                    self.name in inventory and self.name not in choices
                ):
                    raise Unobserved("Select a distinct physical workspace camera")
                if self.name and inventory.get(wrist) and inventory.get(self.name):
                    self.log.event(
                        "setup", "cloud_cameras", wrist=wrist, workspace=self.name
                    )
                    return
                self.waiting(
                    "wrist_offline" if not inventory.get(wrist) else "workspace_offline"
                )
            except (ConnectionError, TimeoutError):
                self.waiting("inventory_unavailable")
            except HttpError as exc:
                if exc.status not in (408, 502, 503, 504):
                    raise
                self.waiting("inventory_unavailable")
            await asyncio.sleep(2)

    async def __aenter__(self):
        await self.discover()
        try:
            if self.preview and self.preview.is_file():
                self.viewer = await asyncio.create_subprocess_exec(
                    self.preview.resolve(),
                    stdin=asyncio.subprocess.PIPE,
                    env={"LANG": "en_US.UTF-8"},
                )
            self.reader = asyncio.create_task(self._read())
            await self.fresh()
            self.log.event(
                "setup", "camera_ready", workspace=self.name, frame=self.index
            )
            return self
        except BaseException:
            await self.__aexit__(None, None, None)
            raise

    async def __aexit__(self, *_):
        if self.reader:
            self.reader.cancel()
            await asyncio.gather(self.reader, return_exceptions=True)
        if self.viewer and self.viewer.returncode is None:
            self.viewer.stdin.close()
            try:
                await asyncio.wait_for(self.viewer.wait(), 2)
            except TimeoutError:
                self.viewer.kill()
                await self.viewer.wait()

    async def _read(self):
        advanced = time.monotonic()
        try:
            while True:
                try:
                    frame = await self.client.camera_jpeg(
                        self.name, maximum_bytes=16_000_000
                    )
                except (
                    CameraUnavailable,
                    ConnectionError,
                    TimeoutError,
                    HttpError,
                ) as exc:
                    if isinstance(exc, HttpError) and exc.status not in (
                        408,
                        502,
                        503,
                        504,
                    ):
                        raise
                    self.waiting("workspace_offline")
                    await asyncio.sleep(0.5)
                    continue
                ns = frame.captured_at_unix_ns
                if not ns:
                    raise Unobserved("RUA did not timestamp the workspace image")
                if self.latest and ns < self.latest.captured_at_unix_ns:
                    raise Unobserved("Workspace camera timestamp moved backwards")
                if self.latest and ns == self.latest.captured_at_unix_ns:
                    if time.monotonic() - advanced > 3:
                        self.waiting("workspace_stale")
                    await asyncio.sleep(0.04)
                    continue
                advanced = time.monotonic()
                self.latest = frame
                self.index += 1
                self.last_issue = None
                if self.recording is not None:
                    if self.log.counts["submission"] == self.before_release:
                        del self.recording[:-5]
                    if len(self.recording) >= 360:
                        self.clip_full = True
                    else:
                        self.recording.append((self.index, frame))
                self.changed.set()
                if self.viewer and self.viewer.returncode is None:
                    stream = self.viewer.stdin
                    if stream.transport.get_write_buffer_size() == 0:
                        with suppress(BrokenPipeError, ConnectionResetError):
                            stream.write(
                                len(frame.jpeg).to_bytes(4, "big") + frame.jpeg
                            )
                if self.recording is None:
                    await asyncio.sleep(0.18)
        finally:
            self.changed.set()

    async def fresh(self):
        # Discard the in-flight response too. Require the next distinct exposure.
        target = self.index + 2
        while True:
            if self.reader.done():
                self.reader.result()
                raise Unobserved("Cloud workspace stream ended")
            if self.index >= target and self.latest.captured_at_unix_ns > self.barrier:
                return self.index, self.latest
            self.changed.clear()
            try:
                await asyncio.wait_for(self.changed.wait(), 3)
            except TimeoutError:
                self.waiting("workspace_stale")

    async def snapshot(self, stage):
        with self.log.timed(stage, "capture"):
            index, frame = await self.fresh()
            filename = f"bench-{index:06d}.jpg"
            with (self.log.path / filename).open("xb") as stream:
                stream.write(frame.jpeg)
            ns = frame.captured_at_unix_ns
            self.last_exposure = {
                "file": filename,
                "index": index,
                "camera": self.name,
                "captured_at_unix_ns": ns,
            }
            self.log.event(stage, "external", **self.last_exposure)
            return calibrated_image(frame.jpeg, BENCH)

    async def begin(self):
        self.clip_full = False
        self.before_release = self.log.counts["submission"]
        self.recording = []
        await self.fresh()
        await self.fresh()

    async def finish(self):
        try:
            await self.fresh()
        finally:
            frames, self.recording = self.recording, None
            folder = self.log.path / "release-frames"
            folder.mkdir()
            rows = []
            for i, f in frames:
                name = f"{i:06d}.jpg"
                (folder / name).write_bytes(f.jpeg)
                rows.append(
                    {
                        "file": name,
                        "index": i,
                        "camera": self.name,
                        "captured_at_unix_ns": f.captured_at_unix_ns,
                    }
                )
            save(folder / "frames.json", rows)
        if self.clip_full:
            raise Unobserved("Cloud release recording incomplete")
        return [f.captured_at_unix_ns for _, f in frames], (
            calibrated_image(f.jpeg, BENCH) for _, f in frames
        )
