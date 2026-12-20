"""A browser exercise with a simulated USB camera and in-memory RUA transport."""

import os
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

from tests.browser_smoke import CAMERA, launch


def main():
    p, root, db = launch(rig=True)
    out = Path(os.environ.get("THROW_SCREENSHOTS", db.name))
    out.mkdir(parents=True, exist_ok=True)
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(args=["--enable-unsafe-swiftshader"])
            page = browser.new_page(viewport={"width": 1408, "height": 926})
            page.add_init_script("(" + CAMERA + ")()")
            page.set_default_timeout(9000)
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on(
                "response",
                lambda r: (
                    print(r.status, r.url, flush=True) if r.status >= 400 else None
                ),
            )
            g = page.locator

            def click(name):
                g("#" + name).click()

            def photo(name):
                page.screenshot(path=out / (name + ".png"), full_page=True)

            def at(x, y):
                r = g("#feed").bounding_box()
                page.mouse.click(
                    r["x"] + r["width"] * x / 800, r["y"] + r["height"] * y / 450
                )

            def next_step(text, confirm=True):
                expect(g("#primary")).to_contain_text(text)
                click("primary")
                expect(g("#modal")).to_be_visible()
                if confirm:
                    g("#dialog-body input[required]").check()
                click("accept")
                expect(g("#modal")).to_be_hidden()

            try:
                page.goto(root, wait_until="networkidle")
                g("[data-mode=camera]").click()
                click("connect")
                click("mat")
                click("accept")
                expect(g("#camera-instructions")).to_contain_text("1/4")
                for x, y in [
                    (80, 45),
                    (720, 45),
                    (720, 405),
                    (80, 405),
                    (552, 180),
                    (632, 270),
                ]:
                    at(x, y)
                    if x == 80 and y == 405:
                        expect(g("#camera-instructions")).to_contain_text(
                            "inside corner"
                        )
                expect(g("#primary")).to_contain_text("Record attempt")
                page.evaluate("window.spot=[332,225]")
                click("colour")
                page.wait_for_timeout(220)
                at(332, 225)
                expect(g("#camera-instructions")).to_contain_text("size sampled")
                page.evaluate("window.spot=null")
                g("[data-mode=live]").click()
                expect(g("#hardware-status")).to_contain_text("disabled")
                expect(g("#stop")).to_be_disabled()
                page.route(
                    "**/api/live",
                    lambda route: route.fulfill(
                        status=409,
                        json={
                            "code": "robot_offline",
                            "error": "Hebbian Cloud reports the robot offline.",
                        },
                    ),
                    times=1,
                )
                expect(g("#hardware-status")).to_contain_text("Robot offline")
                expect(g("#hardware-status")).to_contain_text("Motor power unknown")
                expect(g("#hardware-status")).not_to_contain_text("disabled")
                expect(g('[data-op="finish"]')).to_be_disabled()
                expect(g("#hardware-status")).to_contain_text("disabled")
                click("connect")
                click("reuse")
                expect(g("#primary")).to_contain_text("Overlay matches")
                click("primary")
                next_step("Teach finish", False)
                next_step("Teach load", False)
                next_step("Enable hold")
                expect(g("#hardware-status")).to_contain_text("Motors on")
                expect(g("#stop")).to_be_enabled()
                next_step("Review opening")
                next_step("Review grip")
                next_step("Review drop")
                expect(g("#review")).to_be_visible()
                at(310, 260)
                click("confirm")
                next_step("Review dry swing")
                next_step("Review return")
                next_step("Review grip")
                expect(g("#primary")).to_contain_text("Review throw")
                photo("mock-arm")
                click("primary")
                expect(g("#commands")).to_contain_text("open to 75%")
                expect(g("#stop-dialog")).to_be_visible()
                photo("review-job")
                g("#dialog-body input[required]").check()
                click("accept")
                expect(g("#primary")).to_contain_text("Running throw")
                page.evaluate("window.spot=[592,225]")
                expect(g("#confirm")).to_be_visible()
                click("confirm")
                expect(g("#hit-count")).to_have_text("1")
                expect(g("#log tr")).to_have_count(2)
                click("coach")
                click("accept")
                expect(g("#advice")).to_contain_text("small correction")
                click("coach")
                expect(g("#advisor")).to_contain_text("Local feedback")
                next_step("Review return")
                expect(g("#primary")).to_contain_text("Review grip")
                click("primary")
                expect(g("#modal")).to_be_visible()
                click("stop-dialog")
                expect(g("#hardware-status")).to_contain_text("Stop latched")
                g("[data-op=disable]").click()
                g("#dialog-body input[required]").check()
                click("accept")
                expect(g("#hardware-status")).to_contain_text("disabled")
                expect(g("#stop")).to_be_disabled()
                assert not errors, errors
                print(
                    "Verified in browser against in-memory controller: webcam handover, torque-off teaching, open, grip, drop, dry swing, return, throw, tracking, scoring, stop and shutdown."
                )
            except BaseException:
                print(g("#notice").text_content())
                print(g("#hardware-status").text_content())
                print(g("#next-title").text_content(), g("#primary").text_content())
                photo("mock-failure")
                raise
            finally:
                browser.close()
    finally:
        p.terminate()
        p.wait(timeout=12)
        db.cleanup()


if __name__ == "__main__":
    main()
