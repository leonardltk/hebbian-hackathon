"""Exercise the browser simulator using only intercepted, local static assets."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlparse

from playwright.sync_api import expect, sync_playwright

from scripts.package_study import build

WEB = Path(__file__).resolve().parents[1]/"web"
URL="http://localhost:7139/cup.html"


def exercise(browser,out,*,fallback=False,standalone=None):
    context=browser.new_context(viewport={"width":1380,"height":901},permissions=[])
    page=context.new_page()
    page.set_default_timeout(6000)
    errors=[]
    page.on("pageerror",lambda e:errors.append(str(e)[:200]))
    page.on("console",lambda m:errors.append(m.text[:200]) if m.type=="error" else None)
    page.on("websocket",lambda _: errors.append("Unexpected socket"))
    page.add_init_script("""Object.defineProperty(navigator,'mediaDevices',{get(){throw new Error('No device access in simulation')}});""")
    if fallback:
        page.add_init_script("""const real=HTMLCanvasElement.prototype.getContext;
        HTMLCanvasElement.prototype.getContext=function(type,...args) {
          return type==='webgl2'?null:real.call(this,type,...args);
        };""")
    if standalone:
        page.on("request",lambda r:errors.append(r.url[:160]) if not r.url.startswith(("file:","data:","blob:")) else None)
        context.set_offline(True)
        page.goto(standalone.as_uri())
    else:
        def local(route):
            url=urlparse(route.request.url)
            path=(WEB/url.path.lstrip("/")).resolve()
            if url.netloc!="localhost:7139" or not path.is_relative_to(WEB) or not path.is_file() or route.request.method!="GET" or url.path.startswith("/api/"):
                errors.append(route.request.url)
                return route.abort()
            return route.fulfill(path=path)
        page.route("**/*",local)
        page.goto(URL,wait_until="networkidle")
    g=page.locator
    expect(g("#primary")).to_be_enabled()
    assert not errors,errors
    assert g("#notice").is_hidden()
    expect(g("#basis")).to_contain_text("Assumed scale")
    expect(g("#next-title")).to_contain_text("Toss 01")
    if not fallback and not standalone:
        page.screenshot(path=out/"cup.png",full_page=True)
    g("#quick").check()
    g("#primary").click()
    expect(g("#log tr")).to_have_count(1)
    expect(g("#result")).to_have_text("Rim")
    expect(g('#scatter [data-section="pill"]')).to_have_count(1)
    if not fallback:
        g("#at-grip").click()
        expect(g("#status")).to_have_text("Grip")
        if not standalone:g("#visual").screenshot(path=out/"cup-grip.png")
        g("#at-rim").click()
        if not standalone:g("#visual").screenshot(path=out/"cup-strike.png")
        g('[data-view="desk"]').click()
    g("#auto").click()
    expect(g("#stage")).to_have_text("Round complete",timeout=22000)
    expect(g("#hit-count")).to_have_text("7")
    expect(g("#log tr")).to_have_count(10)
    expect(g("#primary")).to_be_enabled()
    assert not errors,errors
    if not fallback and not standalone:
        g("#at-rim").click()
        page.screenshot(path=out/"cup-round.png",full_page=True)
        g("#replay").click()
        expect(g("#primary")).to_be_enabled(timeout=20000)
        expect(g("#log tr")).to_have_count(10)
    page.reload(wait_until="networkidle")
    expect(g("#log tr")).to_have_count(10)
    g("#quick").check()
    g('[data-exercise="place"]').click()
    expect(g("#log tr")).to_have_count(0)
    g("#primary").click()
    expect(g("#log tr")).to_have_count(1)
    expect(g("#result")).to_have_text("Entry")
    g("#edit-cup").click()
    g("#farther").click()
    g("#accept").click()
    expect(g("#log tr")).to_have_count(0)
    expect(g("#basis")).to_contain_text("Custom layout")
    g("#dimensions").click()
    g('[name="inside"]').fill("80")
    g('[name="outside"]').fill("79")
    g("#accept").click()
    expect(g("#form-error")).to_be_visible()
    g('[name="inside"]').fill("67")
    g('[name="height"]').fill("99")
    g('[name="centred"]').check()
    g("#accept").click()
    expect(g("#modal")).to_be_hidden()
    expect(g("#height-mm")).to_have_text("99")
    expect(g("#cup-mm")).to_have_text("67")
    expect(g("#basis")).to_contain_text("Centred pill")
    g("#edit-plan").click()
    g('[name="trimX"]').fill("2")
    g("#accept").click()
    expect(g("#advice")).to_contain_text("Manual")
    g("#primary").click()
    expect(g("#log tr")).to_have_count(1)
    g("#all-records").click()
    expect(g("#log tr")).to_have_count(12)
    with page.expect_download() as info:
        g("#export").click()
    content=info.value.path().read_text()
    data=json.loads(content)
    assert data["measured"]==dict(inside=67,outside=79,height=99)
    assert len(data["records"])==12 and all(row["source"]=="browser simulation" for row in data["records"])
    assert data["records"][0]["measured"]=={}
    assert data["records"][-1]["plan"]["trimX"]==2
    assert "joints" not in content and "trajectory" not in content
    if not fallback and not standalone:
        for w in [320,375,390,510,761,960,1000,1280]:
            page.set_viewport_size({"width":w,"height":810})
            assert page.evaluate("document.body.scrollWidth")<=w,w
            assert g("#visual").bounding_box()["x"]+g("#visual").bounding_box()["width"]<=w
            if w==390:page.screenshot(path=out/"cup-mobile.png",full_page=True)
        page.set_viewport_size({"width":1220,"height":880})
        g('[data-view="top"]').click()
        g("#reset").click()
        g("#accept").click()
        label=g("#target-label").bounding_box()
        x,y=label["x"]+label["width"]/2,label["y"]+label["height"]+40
        page.mouse.move(x,y)
        page.mouse.down()
        page.mouse.move(x-60,y-25,steps=4)
        page.mouse.up()
        expect(g("#target-label")).not_to_contain_text("408 mm")
        expect(g("#target-label")).to_be_visible()
        page.goto("http://localhost:7139/objects.html",wait_until="networkidle")
        expect(g("#measure-inside")).to_have_value("67")
        g("#measure-length").fill("22")
        g('a[href="/cup.html"]').click()
        expect(g("#pill-mm")).to_have_text("22")
        expect(g("#log tr")).to_have_count(0)
    assert not errors,errors
    context.close()
    print("OK", "standalone" if standalone else "fallback" if fallback else "3D","cup scoring, placement, export, isolated storage, no API or devices",flush=True)


def main():
    with TemporaryDirectory() as temp, sync_playwright() as api:
        out=Path(os.environ.get("THROW_SCREENSHOTS",temp))
        out.mkdir(exist_ok=True,parents=True)
        b=api.chromium.launch(args=["--enable-unsafe-swiftshader"])
        try:
            exercise(b,out)
            exercise(b,out,fallback=True)
            single=Path(temp)/"Cup simulator.html"
            single.write_text(build(True))
            exercise(b,out,standalone=single)
        finally:
            b.close()
if __name__=="__main__": main()
