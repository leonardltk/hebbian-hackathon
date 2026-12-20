"""Run with .venv/bin/python tests/browser_smoke.py. Uses a temporary database and simulated camera."""

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]

# An injected canvas video stream goes through the same getUserMedia, image-data,
# calibration, component tracking and review path as a connected USB camera.
CAMERA = """() => {
  const make = document.createElement("canvas");
  make.width=800; make.height=450;
  const g=make.getContext("2d");
  window.spot=null;
  const draw=()=>{
    g.fillStyle="#2e363c";g.fillRect(0,0,800,450);
    g.fillStyle="#708099";g.fillRect(80,45,640,360);
    g.strokeStyle="#eeeeee";g.strokeRect(80,45,640,360);
    g.strokeStyle="#c4fa59";g.lineWidth=3;g.strokeRect(552,180,80,90);
    if(window.spot){
      g.fillStyle="#f56429";g.beginPath();g.arc(...window.spot,10,0,Math.PI*2);g.fill();
    }
  };
  setInterval(draw,33);draw();
  Object.defineProperty(navigator.mediaDevices,'getUserMedia',{value:async()=>make.captureStream(30)});
  Object.defineProperty(navigator.mediaDevices,'enumerateDevices',{value:async()=>[
    {kind:'videoinput',label:'Test USB',deviceId:''}]});
}"""


def launch(rig=False):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    root = f"http://127.0.0.1:{port}/"
    db = tempfile.TemporaryDirectory(prefix="throw-ui-")
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("RUA_", "OPENAI_", "HEBBIAN_"))
    }
    p = subprocess.Popen(
        [
            sys.executable,
            "-m",
            *(
                ["tests.rig", str(port), db.name]
                if rig
                else ["throwing.server", "--port", str(port), "--data", db.name]
            ),
        ],
        env=env,
        cwd=ROOT,
    )
    for _ in range(100):
        try:
            with urllib.request.urlopen(root, timeout=1):
                return p, root, db
        except OSError:
            if p.poll() is not None:
                raise
            time.sleep(0.1)
    p.terminate()
    raise RuntimeError("No server")


def main():
    p, root, db = launch()
    out = Path(os.environ.get("THROW_SCREENSHOTS", db.name))
    out.mkdir(parents=True, exist_ok=True)
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(args=["--enable-unsafe-swiftshader"])
            page = browser.new_page(viewport={"width": 1440, "height": 940})
            page.set_default_timeout(7000)
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on(
                "console",
                lambda msg: (
                    print("Browser", msg.text[:120], flush=True)
                    if msg.type == "error"
                    else None
                ),
            )
            page.add_init_script("(" + CAMERA + ")()")
            get = page.locator

            def click(x):
                get("#" + x).click()

            def photo(filename):
                page.screenshot(path=out / (filename + ".png"), full_page=True)

            def at(x, y):
                r = get("#feed").bounding_box()
                page.mouse.click(
                    r["x"] + r["width"] * x / 800, r["y"] + r["height"] * y / 450
                )

            page.goto(root, wait_until="networkidle")
            expect(get("#primary")).to_be_enabled()
            photo("home")
            click("primary")
            expect(get("#next-title")).to_contain_text("Drop test 2")
            expect(get("#count-text")).to_have_text("0 throws")
            click("auto")
            expect(get("#auto")).to_contain_text("Pause")
            expect(get("#stage")).to_have_text("Round complete", timeout=40000)
            expect(get("#hit-count")).to_have_text("7")
            expect(get("#log tr")).to_have_count(12)
            click("overhead")
            photo("complete")
            click("edit-box")
            get("input[name=x]").fill("371")
            get("input[name=y]").fill("35")
            click("accept")
            expect(get("#round")).to_have_text("Round 02")
            click("settings")
            get("[name=animate]").uncheck()
            click("accept")
            click("auto")
            expect(get("#stage")).to_have_text("Round complete", timeout=15000)
            expect(get("#hit-count")).to_have_text("8")
            click("all-records")
            expect(get("#log tr")).to_have_count(22)
            with page.expect_download() as dw:
                click("export")
            saved = json.loads(Path(dw.value.path()).read_text())
            assert len(saved["sessions"][-1]["records"]) == 22
            page.reload(wait_until="networkidle")
            expect(get("#hit-count")).to_have_text("8")
            page.set_viewport_size({"width": 390, "height": 844})
            photo("mobile")
            assert page.evaluate("document.body.scrollWidth<=window.innerWidth")
            page.set_viewport_size({"width": 1366, "height": 900})
            get("[data-mode=camera]").click()
            click("connect")
            expect(get("#feed")).to_be_visible()
            click("mat")
            click("accept")
            expect(get("#camera-instructions")).to_contain_text("1/4")
            for x, y in [(80, 45), (720, 45), (720, 405), (80, 405)]:
                at(x, y)
            expect(get("#camera-instructions")).to_contain_text("inside corner")
            at(552, 180)
            at(632, 270)
            expect(get("#primary")).to_contain_text("Record attempt")
            click("skip")
            expect(get("#next-title")).to_contain_text("Throw 01")
            click("primary")
            expect(get("#primary")).to_contain_text("Finish recording")
            page.evaluate("window.spot=[592,225]")
            page.wait_for_timeout(870)
            click("primary")
            expect(get("#confirm")).to_be_visible()
            expect(get("#next-note")).to_contain_text("Settled position")
            photo("camera")
            click("confirm")
            expect(get("#hit-count")).to_have_text("1")
            expect(get("#log tr")).to_have_count(1)
            click("primary")
            expect(get("#primary")).to_contain_text("Finish recording")
            page.wait_for_timeout(300)
            click("primary")
            expect(get("#confirm")).to_be_hidden()
            at(460, 190)
            expect(get("#next-note")).to_contain_text("Manually marked")
            click("confirm")
            expect(get("#count-text")).to_have_text("2 throws")
            click("primary")
            expect(get("#primary")).to_contain_text("Finish recording")
            click("primary")
            click("in")
            expect(get("#count-text")).to_have_text("3 throws")
            get("[data-mode=live]").click()
            expect(get("#desk-name")).to_contain_text("locked")
            photo("live-locked")
            assert not errors, errors
            print(
                "Browser passed: rendered scene, 2 rounds, target switch, exported history, mobile fit, calibrated capture, manual/visual review, locked hardware.",
                flush=True,
            )
            browser.close()
    except BaseException:
        print("Inspect screenshots in", out)
        raise
    finally:
        p.terminate()
        p.wait(timeout=12)
        db.cleanup()


if __name__ == "__main__":
    main()
