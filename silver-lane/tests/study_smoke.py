"""Check the offline geometry page with every network request intercepted."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlparse

from playwright.sync_api import expect, sync_playwright

from scripts.package_study import build

WEB = Path(__file__).resolve().parents[1] / "web"


def test_view(browser, pictures, fallback=False):
    page = browser.new_page(viewport={"width": 1380, "height": 920})
    page.set_default_timeout(5200)
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.on(
        "console",
        lambda line: errors.append(line.text[:180]) if line.type == "error" else None,
    )

    def local(route):
        u = urlparse(route.request.url)
        path = (WEB / u.path.lstrip("/")).resolve()
        if (
            u.netloc != "localhost:7123"
            or not path.is_relative_to(WEB)
            or not path.is_file()
            or route.request.method != "GET"
        ):
            errors.append(route.request.url)
            return route.abort()
        return route.fulfill(path=path)

    page.route("**/*", local)
    if fallback:
        page.add_init_script("""const real=HTMLCanvasElement.prototype.getContext;
        HTMLCanvasElement.prototype.getContext=function(type,...args) {
          return type==='webgl2'?null:real.call(this,type,...args);
        };""")
    page.goto("http://localhost:7123/objects.html", wait_until="networkidle")
    g = page.locator
    assert not errors, errors
    expect(g("#offset")).to_have_text("Unmeasured")
    expect(g("#measure-length")).to_have_value("")
    page.screenshot(
        path=pictures / ("fallback-study.png" if fallback else "study.png"),
        full_page=True,
    )
    for view in ["side", "pill", "top"]:
        g(f'[data-view="{view}"]').click()
        expect(g(f'[data-view="{view}"]')).to_have_attribute("aria-pressed", "true")
        if view == "pill" and not fallback:
            g("#product").screenshot(path=pictures / "pill.png")
    g("#reset-view").click()
    for button in g("#views button").all():
        button.click()
        expect(button).to_have_attribute("aria-pressed", "true")
        assert len(g("#summary").inner_text()) > 8
        if button.inner_text() in {"Desk", "Pill", "Cup", "Moved"}:
            expect(g("#frames")).to_be_visible()
            count = 6 if button.inner_text() == "Moved" else 3
            expect(g("#frames button")).to_have_count(count)
            for n in range(count):
                frame = g("#frames button").nth(n)
                frame.click()
                expect(frame).to_have_attribute("aria-pressed", "true")
                expect(g("#trace-type")).to_contain_text(frame.get_attribute("title"))
                if button.inner_text() == "Moved":
                    expect(g("#counts")).to_contain_text("Pill · unobserved")
                    expect(g("#counts")).not_to_contain_text("Pill (")
        else:
            expect(g("#frames")).to_be_hidden()
            if button.inner_text() == "Lid":
                expect(g("#counts")).to_contain_text("Pill centre · unobserved")
                expect(g(".key .fit")).to_be_hidden()
        if button.inner_text() in {"Lid", "Moved", "Pill"} and not fallback:
            g(".evidence").screenshot(
                path=pictures / ("study-" + button.inner_text() + ".png")
            )
    g("#measure-length").fill("18")
    g("#measure-inside").fill("60")
    g("#measure-outside").fill("64")
    expect(g("#offset")).to_have_text("21 mm")
    expect(g("#lip")).to_have_text("2 mm")
    g("#measure-width").fill("28")
    expect(g("#export")).to_be_disabled()
    expect(g("#problem")).to_be_visible()
    g("#measure-width").fill("9")
    g("#measure-deck").fill("12")
    g("#measure-height").fill("91")
    g("#measure-thickness").fill("7")
    g("#measure-lidInner").fill("50")
    g("#measure-lidOffset").fill("9")
    g("#measure-lidRim").fill("17")
    expect(g("#top")).to_have_text("19 mm")
    expect(g("#rise")).to_have_text("79 mm")
    expect(g("#recess")).to_have_text("5 mm")
    expect(g("#lidGap")).to_have_text("5.94 mm")
    expect(g("#bounds")).to_be_visible()
    page.reload(wait_until="networkidle")
    expect(g("#measure-width")).to_have_value("9")
    # Exercise the local-file path with a screenshot of the rendered
    # pixel plot. No real image, camera, device, or external server is used.
    g("#still-file").set_input_files(
        {"name": "bad.png", "mimeType": "image/png", "buffer": b"bad"}
    )
    expect(g("#editor")).to_be_visible()
    expect(g("#trace-help")).to_contain_text("Choose a PNG")
    g("#close-editor").click()
    image = g("#trace").screenshot()
    g("#still-file").set_input_files(
        {"name": "private-test.png", "mimeType": "image/png", "buffer": image}
    )
    expect(g("#photo-canvas")).to_be_visible()
    expect(g("#add-observation")).to_be_disabled()

    def mark(u, v):
        box = g("#photo-canvas").bounding_box()
        page.mouse.click(box["x"] + u * box["width"], box["y"] + v * box["height"])

    mark(0.27, 0.5)
    mark(0.33, 0.5)
    mark(0.30, 0.535)
    expect(g("#add-observation")).to_be_enabled()
    g("#undo").click()
    expect(g("#add-observation")).to_be_disabled()
    mark(0.30, 0.535)
    g('[data-object="lid"]').click()
    mark(0.17, 0.5)
    expect(g("#add-observation")).to_be_disabled()
    mark(0.43, 0.5)
    mark(0.30, 0.32)
    g("#add-observation").click()
    expect(g("#editor")).to_be_hidden()
    expect(g('#views [aria-pressed="true"]')).to_have_text("Your still")
    expect(g("#counts")).to_contain_text("of lid diameter")
    with page.expect_download() as info:
        g("#export").click()
    content = info.value.path().read_text()
    assert "private-test.png" not in content and "data:image" not in content
    model = json.loads(content)
    assert model["dimensions"]["width"] == 9 and "lid" not in model["dimensions"]
    assert model["derived"]["radial"] == 21
    assert (
        model["images"][-1]["manual"]
        and model["images"][-1]["prop"]["status"] == "manual"
    )
    assert len(model["footprint"]["frames"]) == 3
    assert model["footprint"]["traced"]["length"] > 0
    assert model["objectGeometry"]["lid_inner_radius"] == 0.025
    assert all(v["units"] == "px" for v in model["overhead"] + model["obstructed"])
    assert len(model["obstructed"]) == 6 and all(
        v["hiddenPill"] and "prop" not in v for v in model["obstructed"]
    )
    assert all("prop" not in v for v in model["images"] if v.get("hiddenPill"))
    page.reload(wait_until="networkidle")
    expect(g("#views")).not_to_contain_text("Your still")
    g("#reset").click()
    expect(g("#measure-length")).to_have_value("")
    expect(g("#offset")).to_have_text("Unmeasured")
    page.set_viewport_size({"width": 390, "height": 820})
    page.screenshot(
        path=pictures
        / ("fallback-study-narrow.png" if fallback else "study-narrow.png"),
        full_page=True,
    )
    for width in [320, 390, 720, 820, 1040, 1390]:
        page.set_viewport_size({"width": width, "height": 800})
        assert page.evaluate("document.body.scrollWidth") <= width, width
    assert not errors, errors
    page.close()


def standalone(browser, directory):
    path = Path(directory) / "Pill and cup.html"
    path.write_text(build())
    page = browser.new_page(viewport={"width": 390, "height": 815})
    page.set_default_timeout(5000)
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)[:180]))
    page.on(
        "console",
        lambda line: errors.append(line.text[:180]) if line.type == "error" else None,
    )
    page.on(
        "request",
        lambda request: (
            errors.append(request.url[:100])
            if not request.url.startswith(("file:", "data:", "blob:"))
            else None
        ),
    )
    page.context.set_offline(True)
    page.goto(path.as_uri())
    g = page.locator
    assert not errors, errors
    expect(g("#views button")).to_have_count(8)
    expect(g('[data-view="3d"]')).to_be_visible()
    g("#views").get_by_text("Moved", exact=True).click()
    expect(g("#counts")).to_contain_text("unobserved")
    assert page.evaluate("document.body.scrollWidth<=window.innerWidth")
    g('a[href="#measure"]').click()
    g("#measure-length").fill("19")
    g("#measure-inside").fill("60")
    expect(g("#offset")).to_have_text("20.5 mm")
    with page.expect_download() as info:
        g("#export").click()
    assert json.loads(info.value.path().read_text())["dimensions"] == {
        "length": 19,
        "inside": 60,
    }
    assert not errors, errors
    page.close()


def main():
    with TemporaryDirectory() as temp, sync_playwright() as pw:
        pictures = Path(os.environ.get("THROW_SCREENSHOTS", temp))
        pictures.mkdir(exist_ok=True, parents=True)
        browser = pw.chromium.launch(args=["--enable-unsafe-swiftshader"])
        try:
            test_view(browser, pictures)
            test_view(browser, pictures, True)
            standalone(browser, temp)
        finally:
            browser.close()
        print(
            "Verified WebGL, fallback, 6 widths, saved views, local tracing, validation, persistence, geometry export and standalone HTML offline. No API requests."
        )


if __name__ == "__main__":
    main()
