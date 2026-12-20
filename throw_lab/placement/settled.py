"""Single-cycle cloud observations under an explicit short-latency assumption."""

import asyncio
import base64
import hashlib
import time

import numpy as np

from ..trials.vision import Unobserved
from .bench_images import BENCH, WRIST, calibrated_image, registration_score
from .cloud_camera import CloudCamera
from .journal import save
from .sensors import Frame

# RUA snapshots expire three seconds after receipt at the media service.
# Waiting longer excludes its old cache entries, not upstream buffering.
SETTLE_SECONDS = 3.1


class SceneChanged(Unobserved):
    """A new stationary series is required before reviewing a start."""


def check_scene(image, reference):
    delta = np.abs(image.astype(np.int16) - reference).mean(axis=2)
    h, w = delta.shape
    cells = delta.reshape(h // 16, 16, w // 16, 16).mean(axis=(1, 3))
    if delta.mean() > 5 or cells.max() > 22:
        raise SceneChanged("Camera view changed while the arm was stationary")


class SettledCloud(CloudCamera):
    """Use receipt order only. Keep acquisition timestamps explicitly unknown."""

    settled_wrist = True
    release_clock = "received_monotonic_ns"

    async def verify_external(self, rig, station):
        robot = await self.client.describe_robot()
        matches = [c for c in robot.cameras or () if c.name == self.name]
        if (
            robot.robot != station.identity.profile
            or len(matches) != 1
            or not matches[0].available
            or self.name == station.identity.wrist
        ):
            raise Unobserved("External workspace unavailable or ambiguous")
        obs = await asyncio.wait_for(rig.observation(), 0.8)
        raw = obs.cameras[self.name]
        if raw.captured_at_unix_ns is not None:
            raise Unobserved("External camera clock changed")
        image = calibrated_image(
            base64.b64decode(raw.jpeg_base64, validate=True), BENCH
        )
        score = registration_score(image, station.registration)
        if not score >= 0.85:
            raise Unobserved("External camera landmarks do not match the station")
        self.log.event(
            "handoff",
            "external_camera_verified",
            camera=self.name,
            registration_score=score,
        )

    async def _read(self):
        self.seen = set()
        timeouts = 0
        try:
            while True:
                start = time.monotonic_ns()
                try:
                    frame = await asyncio.wait_for(
                        self.client.camera_jpeg(self.name, maximum_bytes=16_000_000),
                        0.8,
                    )
                    received = time.monotonic_ns()
                    if frame.captured_at_unix_ns is not None:
                        raise Unobserved(
                            "Overhead capture clock changed. Use timestamped mode."
                        )
                    # A delayed event loop can deliver a response before the
                    # timeout callback runs. Never admit that frame.
                    if received - start > 800_000_000:
                        raise TimeoutError
                except TimeoutError:
                    timeouts += 1
                    if self.recording is not None or timeouts >= 3:
                        raise Unobserved("Overhead camera timed out") from None
                    self.log.event(
                        "setup", "camera_wait", reason="discarded_overhead_timeout"
                    )
                    continue
                timeouts = 0
                key = hashlib.sha256(frame.jpeg).digest()
                if self.latest and frame.jpeg == self.latest[3]:
                    # A cache hit is not a new observation. Bound the wait.
                    if received - self.latest[2] > 1_000_000_000:
                        raise Unobserved("Overhead camera stopped advancing")
                    await asyncio.sleep(0.2)
                    continue
                if key in self.seen:
                    raise Unobserved("Repeated overhead image")
                self.seen.add(key)
                self.index += 1
                self.latest = (self.index, start, received, frame.jpeg)
                if self.recording is not None:
                    if self.log.counts["submission"] == self.before_release:
                        del self.recording[:-5]
                    if len(self.recording) >= 360:
                        raise Unobserved("Incomplete cloud release recording")
                    self.recording.append(self.latest)
                self._preview(frame.jpeg)
                self.changed.set()
                await asyncio.sleep(0.12 if self.recording is not None else 0.28)
        finally:
            self.changed.set()

    async def fresh(self):
        start = time.monotonic_ns()
        async with asyncio.timeout(2):
            while True:
                if self.reader.done():
                    self.reader.result()
                    raise Unobserved("Overhead camera ended")
                if self.latest and self.latest[1] > start:
                    return self.latest
                self.changed.clear()
                await self.changed.wait()

    async def snapshot(self, stage):
        for attempt in range(3):
            try:
                return await self._snapshot(stage)
            except SceneChanged:
                if stage != "preflight" or attempt == 2:
                    raise
                self.log.event(stage, "camera_wait", reason="workspace_changed")

    async def _snapshot(self, stage):
        await asyncio.sleep(SETTLE_SECONDS)
        for i in range(3):
            index, _, received, jpeg = await self.fresh()
            # Compare local areas as well as the entire scene.
            small = calibrated_image(jpeg, (512, 288))
            if not i:
                reference = small
            else:
                check_scene(small, reference)
        filename = f"bench-{index:06d}.jpg"
        with (self.log.path / filename).open("xb") as out:
            out.write(jpeg)
        self.last_exposure = dict(
            file=filename,
            index=index,
            camera=self.name,
            captured_at_unix_ns=None,
            received_monotonic_ns=received,
        )
        self.log.event(stage, "external", **self.last_exposure)
        return calibrated_image(jpeg, BENCH)

    async def begin(self):
        self.before_release = self.log.counts["submission"]
        self.recording = []
        for _ in range(3):
            await self.fresh()

    async def finish(self):
        try:
            await self.fresh()
        finally:
            frames, self.recording = self.recording, None
            folder = self.log.path / "release-frames"
            folder.mkdir()
            rows = []
            for index, _, received, jpeg in frames:
                name = f"{index:06d}.jpg"
                (folder / name).write_bytes(jpeg)
                rows.append(
                    dict(
                        file=name,
                        index=index,
                        camera=self.name,
                        received_monotonic_ns=received,
                        captured_at_unix_ns=None,
                    )
                )
            save(folder / "frames.json", rows)
        return [row[2] for row in frames], (
            calibrated_image(row[3], BENCH) for row in frames
        )


class SettledWrist:
    """Use stable images from a stationary hold under an explicit latency assumption."""

    def __init__(self, rig):
        self.rig = rig
        self.last_arm_sample = 0
        self.seen = set()

    async def wrist_frame(self, before):
        from ..trials.jobs import ready
        from .feedback import same_hold, stamp

        # The RUA media service can cache a received JPEG for three seconds.
        # This wait drains that cache, but cannot bound upstream buffering.
        started = time.monotonic_ns()
        await asyncio.sleep(SETTLE_SECONDS)
        samples = []
        previous = before
        for i in range(3):
            if i:
                await asyncio.sleep(0.25)
            sent = time.monotonic_ns()
            obs = await asyncio.wait_for(self.rig.observation(), 0.8)
            received = time.monotonic_ns()
            if received - sent > 800_000_000 or received - started > 6_500_000_000:
                raise Unobserved("Delayed wrist observation")
            state = obs.state.arms[0]
            if stamp(state) <= stamp(previous):
                raise Unobserved(
                    "Arm feedback did not advance during wrist observation"
                )
            if (
                not same_hold(before, state)
                or state.active_command
                or state.active_trip
                or state.interlocks
                or state.fault
                or state.recovery_issue
                or (state.mode.value != "disabled" and not ready(state))
            ):
                raise Unobserved(
                    "Arm changed or lost feedback during wrist observation"
                )
            previous = state
            raw = obs.cameras[self.rig.identity.wrist]
            if raw.captured_at_unix_ns is not None:
                raise Unobserved("Cloud camera clock changed. Use timestamped mode.")
            jpeg = base64.b64decode(raw.jpeg_base64, validate=True)
            image = calibrated_image(jpeg, WRIST)
            digest = hashlib.sha256(image.tobytes()).hexdigest()
            if digest in self.seen:
                raise Unobserved("Repeated wrist image. Check the camera.")
            self.seen.add(digest)
            if not samples:
                reference = image
            else:
                check_scene(image, reference)
            samples.append(
                {
                    "received_monotonic_ns": received,
                    "round_trip_ms": round((received - sent) / 1e6, 1),
                    "arm_sample_ns": stamp(state),
                    "image_sha256": digest,
                }
            )
        self.last_arm_sample = stamp(previous)
        return Frame(received, {"wrist": image}), {
            "hold_received_monotonic_ns": started,
            "samples": samples,
            "captured_at_unix_ns": None,
        }
