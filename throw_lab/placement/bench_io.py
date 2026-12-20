"""Selected RUA cameras and an optional legacy USB stream.

Only the external helper uses the Mac clock. RUA sample and image times are
checked against the RUA hold, never against external presentation timestamps.
"""

import asyncio
import base64
import json
import time
from dataclasses import dataclass
from pathlib import Path

from hebbian_rua.client.contract.server_api import ArmMode, ObservationRequest

from ..trials.jobs import ready
from ..trials.vision import Unobserved
from .bench_images import BENCH, WRIST, calibrated_image, decode
from .journal import save
from .sensors import Frame


@dataclass(frozen=True)
class Format:
    width: int
    height: int


class ObservationGap(ConnectionError):
    """The RUA observation endpoint could not pair a live arm sample."""


class WristRig:
    clock_domain = "rua_unix_ns"
    local_camera = None

    def __init__(self, client, identity, workspace=None):
        self.calibration = {"wrist": Format(*WRIST)}
        self.client, self.identity = client, identity
        self.workspace = workspace
        self.required_cameras = (
            (identity.wrist, workspace.name) if workspace else (identity.wrist,)
        )
        self.selection = ObservationRequest(
            arms=[identity.arm], required_cameras=list(self.required_cameras)
        )

    def barrier(self, held_ns):
        return time.monotonic_ns() if self.local_camera else held_ns

    async def observation(self):
        """Validate the selected devices before inspecting image timing."""
        ident = self.identity
        obs = (await self.client.capture_observation(self.selection)).root
        if obs.status in (
            "observation_wait_timed_out",
            "observation_required_camera_unavailable",
        ) or (obs.status == "observation_arm_disconnected" and obs.arm == ident.arm):
            raise ObservationGap(obs.status)
        if obs.status != "observation_captured":
            raise Unobserved(f"Wrist camera unavailable ({obs.status})")
        if (
            obs.state.robot != ident.profile
            or [a.arm for a in obs.state.arms] != [ident.arm]
            or set(obs.cameras) != set(self.required_cameras)
        ):
            raise Unobserved("Selected RUA arm or camera changed")
        arm = obs.state.arms[0]
        if arm.revision != ident.revision:
            raise Unobserved("Station hardware revision changed")
        return obs

    async def paired(self):
        """Read one RUA observation. The caller checks the sample before use."""
        obs = await self.observation()
        arm = obs.state.arms[0]
        if self.workspace:
            stamp = obs.cameras[self.workspace.name].captured_at_unix_ns
            if not stamp:
                raise Unobserved("Workspace observation has no timestamp")
            self.workspace.barrier = max(
                self.workspace.barrier,
                int(stamp),
                int(arm.sampled_unix_nano.root) if arm.sampled_unix_nano else 0,
            )
        return arm, obs.cameras[self.identity.wrist]

    @staticmethod
    def decode_frame(frame):
        image = calibrated_image(
            base64.b64decode(frame.jpeg_base64, validate=True), WRIST
        )
        return Frame(int(frame.captured_at_unix_ns), {"wrist": image})

    async def read(self, after_ns, *, disabled=False):
        async with asyncio.timeout(5):
            while True:
                arm, frame = await self.paired()
                if disabled:
                    if (
                        arm.mode != ArmMode.disabled
                        or arm.active_command
                        or arm.active_trip
                        or arm.fault
                        or arm.interlocks
                        or arm.recovery_issue
                        or not arm.measured_joints
                    ):
                        raise Unobserved("Expected an idle disabled arm")
                elif not ready(arm):
                    raise Unobserved(
                        "No stationary arm state paired with the wrist image"
                    )
                if not frame.captured_at_unix_ns or not arm.sampled_unix_nano:
                    raise Unobserved("Observation has no acquisition time")
                stamp = int(frame.captured_at_unix_ns)
                if min(stamp, int(arm.sampled_unix_nano.root)) > after_ns:
                    break
                await asyncio.sleep(0.025)
        return arm, self.decode_frame(frame)

    async def capture(self, after_ns):
        _, frame = await self.read(after_ns)
        return frame


@dataclass(frozen=True)
class Packet:
    index: int
    device: str
    pts_ns: int
    host_ns: int
    unix_ns: int
    jpeg: bytes

    @property
    def local_ns(self):
        return self.unix_ns + self.pts_ns - self.host_ns

    def metadata(self):
        return {
            "index": self.index,
            "device": self.device,
            "host_pts_ns": self.pts_ns,
            "host_received_ns": self.host_ns,
            "received_unix_ns": self.unix_ns,
            "estimated_local_unix_ns": self.local_ns,
        }

    @classmethod
    async def read(cls, stream, previous):
        raw = await stream.readline()
        if not raw:
            raise Unobserved("External camera stream ended")
        fields = json.loads(raw)
        length = fields.pop("bytes")
        if type(length) is not int or not 0 < length <= 16_000_000:
            raise Unobserved("Invalid JPEG packet length")
        frame = cls(**fields, jpeg=await stream.readexactly(length))
        if (
            not frame.device
            or not 0 < frame.pts_ns <= frame.host_ns
            or frame.index < 0
            or (
                previous
                and (
                    frame.pts_ns <= previous.pts_ns
                    or frame.index != previous.index + 1
                    or frame.device != previous.device
                    or frame.local_ns <= previous.local_ns
                )
            )
        ):
            raise Unobserved("Out-of-order or mismatched external camera frames")
        return frame


class ExternalCamera:
    """Continuously drain the native camera, retaining only selected evidence."""

    survey = True

    def __init__(
        self,
        helper: Path,
        selector: str,
        log,
        *,
        preview=False,
        wait_for_device=False,
        role=None,
    ):
        self.helper, self.selector, self.log = helper, selector, log
        self.preview = preview
        self.role = role
        self.wait_for_device = wait_for_device
        self.diagnostics = None
        self.camera_issue = None
        self.latest = None
        self.changed = asyncio.Event()
        self.recording = None
        self.submissions_before_release = None
        self.clip_full = False
        self.reader = None
        self.process = None
        self.last_exposure = None

    async def __aenter__(self):
        if not self.selector.strip():
            raise ValueError("An external camera name or device ID is required")
        attempt = 0
        previous_issue = None
        while True:
            attempt += 1
            self.latest = None
            self.camera_issue = None
            self.changed.clear()
            try:
                await self._start()
                await self.fresh(timeout=10)
                await self.fresh()
            except (Unobserved, TimeoutError, asyncio.IncompleteReadError) as exc:
                await self.__aexit__(None, None, None)
                issue = self.camera_issue or (
                    "no_frames" if isinstance(exc, TimeoutError) else "stream_ended"
                )
                if issue != previous_issue or attempt % 10 == 0:
                    self.log.event(
                        "setup",
                        "camera_wait",
                        reason=issue,
                        attempt=attempt,
                        helper_status=self.process.returncode,
                    )
                if not self.wait_for_device:
                    raise
                # No RUA client or model has been opened at this point.
                # Never fall back to another input or change the calibration.
                previous_issue = issue
                await asyncio.sleep(3)
            except BaseException:
                await self.__aexit__(None, None, None)
                raise
            else:
                self.log.event(
                    "setup",
                    "camera_ready",
                    attempt=attempt,
                    frame=self.latest.index,
                    recovered=attempt > 1,
                )
                return self

    async def _start(self):
        self.process = await asyncio.create_subprocess_exec(
            self.helper.resolve(),
            self.selector,
            *([f"--{self.role}"] if self.role else []),
            *(["--preview"] if self.preview else []),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env={"LANG": "en_US.UTF-8"},
        )
        self.reader = asyncio.create_task(self._drain())
        self.diagnostics = asyncio.create_task(self._diagnostics())

    async def _diagnostics(self):
        async for line in self.process.stderr:
            message = line.decode("utf-8", "replace").strip()
            prefix = "External camera unavailable: "
            if message.startswith(prefix):
                reason = message.removeprefix(prefix)
                if reason in (
                    "missing",
                    "ambiguous",
                    "busy",
                    "permission",
                    "format",
                    "noVideo",
                    "timestamp",
                    "encoding",
                    "usage",
                ):
                    self.camera_issue = reason

    async def __aexit__(self, *_):
        if self.process is not None and self.process.returncode is None:
            self.process.stdin.close()
            try:
                await asyncio.wait_for(self.process.wait(), 2)
            except TimeoutError:
                if self.process.returncode is None:
                    self.process.kill()
                await self.process.wait()
        if self.reader is not None:
            self.reader.cancel()
            await asyncio.gather(self.reader, return_exceptions=True)
        if self.diagnostics is not None:
            await asyncio.gather(self.diagnostics, return_exceptions=True)

    async def _drain(self):
        try:
            while True:
                self.latest = await Packet.read(self.process.stdout, self.latest)
                if self.role and self.latest.device != self.selector:
                    raise Unobserved("USB camera does not match the selected device")
                if self.recording is not None:
                    # A feedback gap before submission can be arbitrarily long.
                    # Keep a rolling baseline until the journal records release.
                    if self.log.counts["submission"] == self.submissions_before_release:
                        del self.recording[:-5]
                    if len(self.recording) < 360:
                        self.recording.append(self.latest)
                    elif not self.clip_full:
                        # Preserve the beginning of the release and keep serving
                        # new exposures to Astra even during a long recovery.
                        self.clip_full = True
                        self.log.event("release", "clip_capacity", frames=360)
                self.changed.set()
        finally:
            self.changed.set()

    async def fresh(self, timeout=3):
        # The host callback stamps an exposure in the helper's own clock domain.
        # Discard any already queued frames or buffered before the latest hold.
        # The role-aware helper converts PTS to Core Media host time.
        # On macOS Python reads the same mach_absolute_time clock.
        clock = time.monotonic_ns if self.role else time.time_ns
        after = clock()
        async with asyncio.timeout(timeout):
            while True:
                if self.reader.done():
                    self.reader.result()
                    raise Unobserved("Camera reader is unavailable")
                if self.latest:
                    stamp = self.latest.pts_ns if self.role else self.latest.local_ns
                    if after < stamp <= clock():
                        return self.latest
                self.changed.clear()
                await self.changed.wait()

    async def snapshot(self, stage):
        with self.log.timed(stage, "capture"):
            packet = await self.fresh()
            filename = f"bench-{packet.index:06d}.jpg"
            with (self.log.path / filename).open("xb") as output:
                output.write(packet.jpeg)
            self.log.event(stage, "external", file=filename, **packet.metadata())
            self.last_exposure = {
                "file": filename,
                "index": packet.index,
                "host_pts_ns": packet.pts_ns,
            }
            return (
                calibrated_image(packet.jpeg, BENCH)
                if self.role
                else decode(packet.jpeg, BENCH)
            )

    async def begin(self):
        self.submissions_before_release = self.log.counts["submission"]
        self.clip_full = False
        self.recording = []
        # A short stationary baseline for the independent descent detector.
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
            for frame in frames:
                filename = f"{frame.index:06d}.jpg"
                with (folder / filename).open("xb") as stream:
                    stream.write(frame.jpeg)
                rows.append({"file": filename, **frame.metadata()})
            save(folder / "frames.json", rows)
        return [frame.pts_ns for frame in frames], (
            (calibrated_image if self.role else decode)(frame.jpeg, BENCH)
            for frame in frames
        )
