"""Select external USB cameras by exact device ID."""

import asyncio
import json
import subprocess
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

from .bench_images import BENCH, WRIST, calibrated_image
from .bench_io import ExternalCamera
from .sensors import Frame

HELPER = Path(__file__).resolve().parents[2] / ".local/placement-usb"


def devices():
    if not HELPER.is_file():
        raise SystemExit("Build .local/placement-usb first. See the placement guide.")
    return json.loads(subprocess.check_output([HELPER, "--list"], timeout=10))


def check_inputs(overhead, wrist=None):
    available = {d["id"] for d in devices()}
    if wrist is not None and wrist == overhead:
        raise SystemExit("Select distinct overhead and wrist USB devices.")
    if (
        not overhead
        or overhead not in available
        or (wrist is not None and (not wrist or wrist not in available))
    ):
        raise SystemExit(
            "USB camera missing. Check the cables and list the device IDs again."
        )


class UsbCamera(ExternalCamera):
    last_arm_sample = 0

    def __init__(self, selector, log, *, role, preview):
        super().__init__(HELPER, selector, log, role=role, preview=preview)

    async def wrist_frame(self, before):
        packet = await self.fresh()
        return Frame(
            packet.pts_ns, {"wrist": calibrated_image(packet.jpeg, WRIST)}
        ), packet.metadata()


@asynccontextmanager
async def open_inputs(inputs, log, *, preview):
    overhead, wrist = inputs
    async with AsyncExitStack() as stack:
        camera = await stack.enter_async_context(
            UsbCamera(overhead, log, role="overhead", preview=preview)
        )
        if wrist is not None:
            camera.wrist_camera = await stack.enter_async_context(
                UsbCamera(wrist, log, role="wrist", preview=preview)
            )
        camera.settled_wrist = wrist is None
        yield camera


async def check_video(overhead, wrist, log):
    """Read both inputs without opening RUA or sending images to a model."""

    async with AsyncExitStack() as stack:
        cameras = {}
        for role, selector in (("overhead", overhead), ("wrist", wrist)):
            if selector is not None:
                cameras[role] = await stack.enter_async_context(
                    UsbCamera(selector, log, role=role, preview=False)
                )
        for _ in range(3):
            packets = await asyncio.gather(*(cam.fresh() for cam in cameras.values()))
            for role, packet in zip(cameras, packets, strict=True):
                calibrated_image(packet.jpeg, WRIST if role == "wrist" else BENCH)
                log.event("setup", "usb_frame", role=role, **packet.metadata())
                print(role, packet.index, packet.pts_ns)
