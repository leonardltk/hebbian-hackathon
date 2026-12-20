"""Local browser viewer for the MuJoCo throw experiment."""

import argparse
import base64
import copy
import gzip
import json
import webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np

from .learn import A, Learner, run_round
from .physics import CUP_RADIUS, RADIUS, RIM, SEGMENT, make_model

WEB = Path(__file__).parent / "web"
THREE = WEB / "node_modules/three"
FILES = {
    "/": WEB / "index.html",
    "/style.css": WEB / "style.css",
    "/app.js": WEB / "app.js",
    "/scene.js": WEB / "scene.js",
    "/three.module.js": THREE / "build/three.module.js",
    "/three.core.js": THREE / "build/three.core.js",
    "/OrbitControls.js": THREE / "examples/jsm/controls/OrbitControls.js",
}


def encoded(values, dtype):
    return base64.b64encode(np.asarray(values, dtype=dtype).tobytes()).decode()


def geometry(model):
    meshes = []
    for i in range(model.nmesh):
        mesh = model.mesh(i)
        verts = model.mesh_vert[mesh.vertadr[0] : mesh.vertadr[0] + mesh.vertnum[0]]
        faces = model.mesh_face[mesh.faceadr[0] : mesh.faceadr[0] + mesh.facenum[0]]
        meshes.append(
            {
                "name": mesh.name,
                "points": encoded(verts, "<f4"),
                "indices": encoded(faces, "<u4"),
            }
        )
    target = model.body("target").id
    parts = []
    for i in range(model.ngeom):
        g = model.geom(i)
        if 0 < g.bodyid[0] < target:
            parts.append(
                {
                    "body": int(g.bodyid[0]),
                    "mesh": int(g.dataid[0]),
                    "pos": g.pos.tolist(),
                    "q": g.quat.tolist(),
                    "size": g.size.tolist(),
                }
            )
    return {
        "meshes": meshes,
        "parts": parts,
        "cup": target,
        "prop": model.body("prop").id,
        "radius": CUP_RADIUS,
        "height": RIM,
        "propRadius": RADIUS,
        "halfLength": SEGMENT,
    }


def pack(value):
    return gzip.compress(
        json.dumps(value, allow_nan=False, separators=(",", ":")).encode(),
        compresslevel=2,
    )


def trace(trial):
    return dict(vars(trial), frames=encoded(trial.frames, "<f4"))


def viewer(model):
    scene = pack(geometry(model))
    trained = Learner()
    practice = run_round(model, A, trained, 0)

    @lru_cache(maxsize=6)
    def challenge(x, y):
        target = (x / 1000, y / 1000)
        result = {"practice": sum(t.hit for t in practice), "target": target}
        for mode in ("learn", "fixed", "speed", "timing"):
            trials = run_round(
                model, target, copy.deepcopy(trained), 100, mode, record=True
            )
            result[mode] = [trace(t) for t in trials]
        return pack(result)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            if self.headers.get("Host") not in {
                f"127.0.0.1:{self.server.server_port}",
                f"localhost:{self.server.server_port}",
            }:
                self.send_error(403)
                return
            if url.path in FILES:
                path = FILES[url.path]
                self.respond(
                    path.read_bytes(),
                    {
                        ".html": "text/html",
                        ".js": "text/javascript",
                        ".css": "text/css",
                    }[path.suffix],
                )
            elif url.path == "/scene":
                self.respond(scene)
            elif url.path == "/round":
                try:
                    params = parse_qs(url.query)
                    x, y = int(params["x"][0]), int(params["y"][0])
                    if not (220 <= x <= 460 and -210 <= y <= 300):
                        raise ValueError
                except (KeyError, ValueError):
                    self.send_error(400, "Cup outside the experiment area")
                    return
                self.respond(challenge(x, y))
            else:
                self.send_error(404)

        def respond(self, body, kind="application/json"):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            if kind == "application/json":
                self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)

    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8796)
    parser.add_argument(
        "--open", action="store_true", help="Open the viewer in the default browser"
    )
    args = parser.parse_args()
    for path in FILES.values():
        if not path.is_file():
            parser.error(f"Missing {path}. Run npm ci --prefix throw_lab/web")
    with ThreadingHTTPServer(("127.0.0.1", args.port), viewer(make_model())) as server:
        address = f"http://127.0.0.1:{server.server_port}/"
        print(f"Throw Again at {address}", flush=True)
        if args.open:
            webbrowser.open(address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
