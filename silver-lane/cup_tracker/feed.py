"""Subscribe only to Silver Lane's wrist video and keep only its newest frame."""

import asyncio
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import aiohttp

from silver_lane import INVENTORY, CAMERA, WORKSPACE, SERIAL, API, ARM_ID, ROBOT, ROLE, read_token

from .vision import cv, decode, np

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


async def assigned(client):
    paired = getattr(type(client), "inventory_state", None)
    inventory, state = await asyncio.wait_for(
        paired(client)
        if paired
        else asyncio.gather(client.list_robots(), client.state()),
        8,
    )
    (robot,) = [r for r in inventory if r.id == ROBOT and r.workspace_id == WORKSPACE]
    (entry,) = robot.arms
    require(
        entry.id == ARM_ID and entry.role == ROLE and entry.name == INVENTORY,
        "Arm assignment changed",
    )
    for _ in range(8):
        if any(c.name == CAMERA and c.available for c in (robot.cameras or [])):
            break
        await asyncio.sleep(0.6)
        inventory = await asyncio.wait_for(client.list_robots(), 3)
        (robot,) = [
            r for r in inventory if r.id == ROBOT and r.workspace_id == WORKSPACE
        ]
        (entry,) = robot.arms
        require(
            entry.id == ARM_ID
            and entry.role == ROLE
            and entry.name == INVENTORY,
            "Arm assignment changed",
        )
    require(
        any(c.name == CAMERA and c.available for c in (robot.cameras or [])),
        "Assigned wrist camera offline",
    )
    require(
        state.robot == SERIAL
        and state.joint_names == JOINTS
        and len(state.arms) == 1
        and state.arms[0].arm == ROLE,
        "Arm identity changed",
    )
    return robot, state


@dataclass
class Frame:
    image: np.ndarray
    timestamp: int
    received: int
    seq: int
    source: str

    @property
    def age_ms(self):
        return (time.time_ns() - self.timestamp) / 1e6


class Wrist:
    def __init__(self, client, source="rtc"):
        self.client = client
        self.source = source
        self.latest = None
        self.count = 0
        self.failures = 0
        self.changed = asyncio.Event()
        self.task = None
        self.error = None
        self.drops = 0

    def publish(self, image, timestamp):
        now = time.time_ns()
        if timestamp is None or (self.latest and timestamp <= self.latest.timestamp):
            self.drops += 1
            return
        self.count += 1
        self.latest = Frame(image, timestamp, now, self.count, self.source)
        self.changed.set()

    async def next(self, after=0, timeout=2):
        async with asyncio.timeout(timeout):
            while True:
                self.changed.clear()
                if self.error is not None:
                    raise RuntimeError("Video unavailable: " + self.error)
                frame = self.latest
                if frame is not None and frame.seq > after:
                    return frame
                await self.changed.wait()

    async def __aenter__(self):
        self.task = asyncio.create_task(self.run())
        return self

    async def __aexit__(self, *exc):
        self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)
        self.latest = None

    async def run(self):
        try:
            if self.source == "rtc":
                await self.livekit()
            else:
                await self.snapshots()
            self.error = "stream closed"
        except Exception as exc:  # noqa: BLE001 - disclose only exception type, never a credential
            self.error = type(exc).__name__
        finally:
            self.changed.set()

    async def snapshots(self):
        while True:
            before = time.monotonic()
            try:
                im = await asyncio.wait_for(self.client.camera_jpeg(CAMERA), 2.0)
                self.publish(decode(im.jpeg), im.captured_at_unix_ns)
            except (ConnectionError, RuntimeError, TimeoutError, ValueError, OSError):
                self.failures += 1
                await asyncio.sleep(0.25)
            await asyncio.sleep(max(0.01, 0.16 - (time.monotonic() - before)))

    async def livekit(self):
        lib = Path(__file__).resolve().parents[1] / ".rua-tools" / "cup-rtc"
        if lib.is_dir() and str(lib) not in sys.path:
            sys.path.insert(0, str(lib))
        from livekit import rtc

        logging.getLogger("livekit").setLevel(logging.ERROR)
        headers = {
            "Authorization": "Bearer " + read_token(),
            "X-Rua-Client-Version": "0.3.0",
        }
        url = f"{API}/v1/robots/{ROBOT}/media/access-token"
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=12)
        ) as http:
            async with http.get(url, headers=headers, allow_redirects=False) as resp:
                require(resp.status == 200, "Viewer authorization unavailable")
                grant = await resp.json()
        matching = [s for s in grant.get("shared_cameras", []) if s["name"] == CAMERA]
        if matching:
            (grant,) = matching
        room_url = grant["server_url"]
        require(urlparse(room_url).scheme == "wss", "Secure media server required")
        room = rtc.Room()
        tracks = asyncio.Queue(maxsize=1)

        self.info = "waiting for assigned track"

        def subscribe(pub, who):
            if who.identity == CAMERA and pub.kind == rtc.TrackKind.KIND_VIDEO:
                self.info = f"wrist video found, {pub.mime_type}"
                pub.set_subscribed(True)

        @room.on("track_published")
        def published(pub, who):
            subscribe(pub, who)

        @room.on("track_subscribed")
        def subscribed(track, pub, who):
            if (
                who.identity == CAMERA
                and track.kind == rtc.TrackKind.KIND_VIDEO
                and tracks.empty()
            ):
                self.info = f"subscribed to wrist video, {pub.mime_type}"
                tracks.put_nowait(track)

        @room.on("track_unsubscribed")
        def unsubscribed(track, pub, who):
            if who.identity == CAMERA and track.kind == rtc.TrackKind.KIND_VIDEO:
                self.error = "wrist video ended"
                self.changed.set()

        try:
            opts = rtc.RoomOptions(auto_subscribe=False, connect_timeout=16)
            await asyncio.wait_for(
                room.connect(room_url, grant["token"], options=opts), 20
            )
            for who in room.remote_participants.values():
                if who.identity == CAMERA:
                    for pub in who.track_publications.values():
                        subscribe(pub, who)
            track = await asyncio.wait_for(tracks.get(), 16)
            stream = rtc.VideoStream(
                track, capacity=1, format=rtc.VideoBufferType.RGB24
            )
            previous_us = None
            try:
                async for event in stream:
                    now = time.time_ns()
                    if previous_us is not None and event.timestamp_us <= previous_us:
                        self.drops += 1
                        continue
                    previous_us = event.timestamp_us
                    self.media_time = previous_us
                    raw = event.frame
                    rgb = np.frombuffer(raw.data, np.uint8).reshape(
                        raw.height, raw.width, 3
                    )
                    # WebRTC timestamps may be relative to a media clock.
                    # Arrival time bounds local queue age, not camera-to-Mac delay.
                    self.publish(cv.cvtColor(rgb, cv.COLOR_RGB2BGR), now)
            finally:
                await stream.aclose()
        finally:
            await room.disconnect()
