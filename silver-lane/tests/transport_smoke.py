"""Exercise browser-native fake video, loopback checks and a mock wrist socket."""

import asyncio
import tempfile
from pathlib import Path
from unittest.mock import patch

from aiohttp import WSMsgType
from aiohttp.test_utils import TestClient, TestServer
from playwright.sync_api import expect, sync_playwright

from tests.browser_smoke import launch
from tests.rig import Rig
from throwing.server import App
from throwing.wrist import send_view


async def local_checks():
    rig = Rig()
    desk = rig.desk()
    desk.expected_profile = "fixture"
    released = asyncio.Event()

    async def fake_frames(_):
        try:
            yield b"local camera fixture"
            await asyncio.Event().wait()
        finally:
            released.set()

    async def isolated(request, key, desk):
        return await send_view(request, key, desk, fake_frames)

    with (
        tempfile.TemporaryDirectory() as directory,
        patch("throwing.server.send_view", isolated),
    ):
        app = App(Path(directory) / "data.sqlite", desk)
        async with TestClient(TestServer(app.application())) as client:
            origin = str(client.make_url("/")).rstrip("/")
            async with client.get("/api/sim/state") as response:
                data = await response.json()
                assert "no-store" in response.headers["Cache-Control"]
            key = data["key"]
            lane = data["lane"]
            headers = {"Origin": origin, "X-Throw-Key": key}
            with patch.object(rig.robot, "readiness", "offline"):
                async with client.post(
                    "/api/live", json={"action": "watch"}, headers=headers
                ) as response:
                    assert response.status == 409
                    assert (await response.json())["code"] == "robot_offline"
            for name in [
                "/.env",
                "/throwing/robot.py",
                "/.throw-again/trials.sqlite3",
                "/silver_lane.py",
                "/tests/rig.py",
            ]:
                async with client.get(name) as r:
                    assert r.status == 404
            for h in (
                {"Origin": origin},
                {"Origin": "https://unrelated.invalid", "X-Throw-Key": key},
                {"X-Throw-Key": key},
                {"Host": "unrelated.invalid"},
            ):
                async with client.post(
                    "/api/live", json={"action": "enable"}, headers=h
                ) as r:
                    assert r.status == 403
            request = {
                "id": lane["id"],
                "version": lane["version"],
                "action": "practice",
            }
            async with client.post("/api/sim", json=request, headers=headers) as r:
                assert r.status == 200
            async with client.post("/api/sim", json=request, headers=headers) as r:
                assert r.status == 409
            async with client.ws_connect("/api/live/wrist", origin=origin) as socket:
                await socket.send_str("invalid")
                assert (await socket.receive(timeout=2)).type == WSMsgType.CLOSE
            async with client.ws_connect("/api/live/wrist", origin=origin) as socket:
                await socket.send_str(key)
                assert await socket.receive_bytes(timeout=2) == b"local camera fixture"
            await asyncio.wait_for(released.wait(), 2)
            assert rig.calls == []
    print(
        "Loopback origin, request key, replay, file isolation, mock wrist video and disconnect passed."
    )


def camera():
    proc, root, db = launch()
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(
                args=[
                    "--use-fake-device-for-media-stream",
                    "--use-fake-ui-for-media-stream",
                    "--disable-webgl",
                ]
            )
            page = browser.new_page(viewport={"width": 1220, "height": 860})
            g = page.locator
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.set_default_timeout(7000)
            page.goto(root, wait_until="networkidle")
            expect(g("#view-controls")).to_be_hidden()
            g("#primary").click()
            expect(g("#next-title")).to_contain_text("Drop test 2")
            g("[data-mode=camera]").click()
            g("#connect").click()
            expect(g("#feed")).to_be_visible()
            for _ in range(30):
                if page.evaluate("document.querySelector('#video').currentTime > 0.3"):
                    break
                page.wait_for_timeout(80)
            else:
                raise AssertionError("Browser video did not advance")
            assert page.evaluate(
                "document.querySelector('#video').srcObject.getAudioTracks().length===0"
            )
            assert page.evaluate("document.querySelector('#device').options.length>0")
            g("#close-camera").click()
            expect(g("#no-camera")).to_be_visible()
            assert page.evaluate("!document.querySelector('#video').srcObject")
            assert not errors, errors
            browser.close()
            print(
                "Chromium native test camera, device selector, video only, disconnect and 2D fallback passed."
            )
    finally:
        proc.terminate()
        proc.wait(timeout=12)
        db.cleanup()


if __name__ == "__main__":
    asyncio.run(local_checks())
    camera()
