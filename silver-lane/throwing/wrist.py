"""Optional, explicitly opened Silver Lane wrist view. Never a scoring input."""

import asyncio
import secrets
import time

from aiohttp import WSMsgType, web


def encode(image):
    from cup_tracker.vision import cv

    h, w = image.shape[:2]
    if w > 640:
        image = cv.resize(image, (640, round(h * 640 / w)), interpolation=cv.INTER_AREA)
    ok, data = cv.imencode(".jpg", image, [cv.IMWRITE_JPEG_QUALITY, 72])
    if not ok:
        raise RuntimeError("JPEG unavailable")
    return data.tobytes()


async def frames(desk):
    # Reuse the other team's verified video-only subscription. No camera JPEG
    # polling, credentials in the browser, microphone or publisher.
    from cup_tracker.feed import ARM_ID, ROBOT, ROLE, SERIAL, Wrist, assigned

    if (
        desk.expected_profile,
        desk.expected_asset,
        desk.binding.robot,
        desk.binding.arm,
    ) != (SERIAL, ARM_ID, ROBOT, ROLE):
        raise RuntimeError("Unrecognised desk")
    client = await desk.api()
    await assigned(client)
    async with Wrist(client, source="rtc") as feed:
        after = 0
        while True:
            frame = await feed.next(after=after, timeout=28 if not after else 3)
            after = frame.seq
            if time.time_ns() - frame.received > 450_000_000:
                continue
            yield await asyncio.to_thread(encode, frame.image)
            await asyncio.sleep(0.075)


async def send_view(request, key, desk, stream=frames):
    if (
        not desk
        or not desk.expected_profile
        or request.headers.get("Origin") != "http://" + request.host
    ):
        raise web.HTTPForbidden()
    ws = web.WebSocketResponse(max_msg_size=256, heartbeat=10, compress=False)
    await ws.prepare(request)
    try:
        msg = await ws.receive(timeout=4)
        if msg.type != WSMsgType.TEXT or not secrets.compare_digest(msg.data, key):
            await ws.close(code=1008)
            return ws

        async def pump():
            async for frame in stream(desk):
                await asyncio.wait_for(ws.send_bytes(frame), 1.5)

        # A closed tab must release the subscription, including during startup.
        producer = asyncio.create_task(pump())
        closed = asyncio.create_task(ws.receive())
        try:
            done, _ = await asyncio.wait(
                [producer, closed], return_when=asyncio.FIRST_COMPLETED
            )
            for task in done:
                task.result()
        finally:
            for task in (producer, closed):
                task.cancel()
            await asyncio.gather(producer, closed, return_exceptions=True)
    except Exception:  # noqa: BLE001 -- never send SDK details or credentials to a local browser
        if not ws.closed:
            await ws.close(code=1011, message=b"Wrist view unavailable")
    finally:
        await ws.close()
    return ws
