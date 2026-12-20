"""Build self-contained, browser-only copies of the object study and simulator."""

import base64
import json
import re
from html import escape
from pathlib import Path

WEB = Path(__file__).resolve().parents[1] / "web"
OUTPUT = WEB.parent / ".throw-again" / "Pill and cup.html"
SIM_OUTPUT = OUTPUT.with_name("Cup simulator.html")
MODULES = {
    "display.js",
    "object-model.js",
    "object-profile.js",
    "object-observations.js",
    "object-scene.js",
    "object-trace.js",
    "objects.js",
    "cup.js",
    "cup-motion.js",
    "cup-physics.js",
    "cup-session.js",
    "cup-scene.js",
    "scene.js",
    "assets/three.js",
}


def data(mime, content):
    return "data:" + mime + ";base64," + base64.b64encode(content).decode("ascii")


def module(name, imports):
    if name not in MODULES:
        raise ValueError(f"Unexpected dependency {name}")
    source = (WEB / name).read_text()
    def reference(m):
        dependency = m[1]
        specifier = "throw-again/" + dependency
        if specifier not in imports:
            imports[specifier] = data("text/javascript",module(dependency,imports))
        return 'from "' + specifier + '"'
    return re.sub(
        r'from "\./([^"]+\.js)"',
        reference,
        source,
    ).encode()


def build(simulator=False):
    entry = "cup" if simulator else "objects"
    page = (WEB / (entry+".html")).read_text()
    page = page.replace("connect-src 'self'","connect-src 'none'")
    if simulator:
        # The stock rig is embedded locally. Omit navigation to the server.
        mesh=base64.b64encode((WEB/"assets/arm.bin.gz").read_bytes()).decode("ascii")
        joints=(WEB/"assets/arm.json").read_text()
        page=page.replace("</body>",f'<script id="joint-data" type="application/json">{joints}</script><script id="mesh-data" type="application/octet-stream">{mesh}</script></body>')
        page=re.sub(r'<div class="tools">.*?</div>', '<div class="tools"><span class="micro">Offline</span></div>',page,count=1,flags=re.S)
        page=page.replace("Measurements are shared with the object study in this browser.", "This standalone file keeps measurements in this browser.")
    page = page.replace(
        "connect-src 'none'",
        "default-src 'none'; script-src data: 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; font-src data:; connect-src 'none'",
    )
    page = page.replace(
        "/icon.svg", data("image/svg+xml", (WEB / "icon.svg").read_bytes())
    )
    for name in ["style.css", entry+".css"]:
        sheet = (WEB / name).read_text()
        for face in ["geist", "mono"]:
            font = "assets/" + face + ".woff2"
            sheet = sheet.replace(
                "/" + font, data("font/woff2", (WEB / font).read_bytes())
            )
        page = page.replace(
            f'<link rel="stylesheet" href="/{name}" />', f"<style>{sheet}</style>"
        )
    page = page.replace(
        '<a class="thin" href="/cup.html"><i data-icon="go"></i>Simulate</a>',
        '<a class="thin" href="#measure">Measurements</a>',
    )
    imports={}
    main=module(entry+".js",imports).decode()
    page = page.replace(f'<script type="module" src="/{entry}.js"></script>',
      '<script type="importmap">'+json.dumps({"imports":imports})+'</script><script type="module">'+main+'</script>')
    licenses = (WEB / "assets/NOTICE.txt").read_text()+"\n"+"\n".join(
        (WEB / "assets" / (item + "-license.txt")).read_text()
        for item in ["three", "geist", "mono"]+(["so101"] if simulator else [])
    )
    page = page.replace(
        "</body>",
        '<template id="licenses"><pre>' + escape(licenses) + "</pre></template></body>",
    )
    if re.search(r'(?:src|href)="/|url\("/|from "\./|/api/', page):
        raise ValueError("Unexpected external app dependency")
    if 'type="importmap"' not in page or "connect-src 'none'" not in page:
        raise ValueError("Incomplete offline build")
    return page


if __name__ == "__main__":
    OUTPUT.parent.mkdir(mode=0o700, exist_ok=True)
    OUTPUT.write_text(build())
    print(f"Created {OUTPUT}")
    SIM_OUTPUT.write_text(build(True))
    print(f"Created {SIM_OUTPUT}")
