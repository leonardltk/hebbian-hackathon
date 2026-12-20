"""Loopback-only laptop runtime for Throw Again."""

import argparse
import asyncio
import gzip
import os
import secrets
import shutil
import sys
import time
from copy import deepcopy
from pathlib import Path

from aiohttp import web
from pydantic import ValidationError

from . import coach
from .lane import (
    Problem,
    Store,
    begin,
    check,
    current,
    fresh,
    observe,
    practice,
    proposal,
    set_target,
    view,
)
from .robot import Binding, Desk, RobotOffline, inventory, silver_lane_desk
from .wrist import send_view

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
MODES = ("sim", "camera", "live")


class VideoWatch:
    """Only accept fresh frame numbers for this one scoring attempt.

    The browser sends no pixels. This avoids knowingly starting a trial after
    loss of the measurement feed while waiting on the cloud preflight.
    """

    def __init__(self, ticket, frame):
        self.ticket = ticket
        self.number = -1
        self.seen = -float("inf")
        self.update(frame)

    def update(self, frame):
        if not frame:
            self.seen = -float("inf")
            return
        n, age = frame["number"], frame["age"]
        check(
            type(n) is int and n >= 1 and type(age) in (int, float) and 0 <= age < 500,
            "Invalid webcam frame sample.",
        )
        if n > self.number:
            self.number = n
            self.seen = time.monotonic() - age / 1000

    def verify(self):
        check(
            time.monotonic() - self.seen < 0.55,
            "Webcam feed stalled before dispatch. No release job was submitted.",
        )


def calibration(data):
    length, width = data["length"], data["width"]
    check(
        all(type(x) in (int, float) and 100 <= x <= 3000 for x in (length, width)),
        "Measure the mat in millimetres (100–3000).",
    )
    points = data["corners"]
    check(
        isinstance(points, list)
        and len(points) == 4
        and all(
            isinstance(p, list)
            and len(p) == 2
            and all(type(n) in (float, int) and 0 <= n <= 1 for n in p)
            for p in points
        ),
        "Mark the four corners in order.",
    )
    crosses = []
    for i in range(4):
        a, b, c = points[i - 2], points[i - 1], points[i]
        crosses.append((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
    check(
        min(crosses) > 0.015 or max(crosses) < -0.015,
        "Select a larger rectangle with four corners in order.",
    )
    return {"length": length, "width": width, "corners": points}


class App:
    def __init__(self, path, desk=None, allow_codex=False):
        self.desk = desk
        self.video = None
        self.key = secrets.token_urlsafe(32)
        self.store = Store(path)
        self.states = {mode: self.store.load(mode) for mode in MODES}
        self.coaches = []
        if allow_codex and shutil.which("codex"):
            self.coaches.append("codex")
        if os.environ.get("OPENAI_API_KEY"):
            self.coaches.append("openai")
        self.locks = {mode: asyncio.Lock() for mode in MODES}
        # A previous physical session never grants motion authority after restart.
        if desk:
            self.states["live"] = fresh("live", desk.binding.cap)
            self.states["live"]["pan"] = desk.binding.pan
            self.store.save(
                self.states["live"],
                "launch",
                {"robot": desk.binding.robot, "arm": desk.binding.arm},
            )

    def snapshot(self, mode, **extra):
        return web.json_response(
            {
                "lane": view(self.states[mode]),
                "desk": self.desk.status() if self.desk else None,
                "key": self.key,
                "coaches": self.coaches,
                "cameraReady": bool(self.states["camera"]["target"]),
                "wrist": bool(self.desk and self.desk.expected_profile),
                **extra,
            }
        )

    def mode(self, request):
        name = request.match_info["mode"]
        check(name in MODES, "Unknown lane.")
        return name

    async def state(self, request):
        return self.snapshot(self.mode(request))

    async def download(self, request):
        mode = self.mode(request)
        return web.json_response(
            self.store.export(mode),
            headers={
                "Content-Disposition": f'attachment; filename="throw-again-{mode}.json"'
            },
        )

    async def apply(self, request):
        mode = self.mode(request)
        data = await request.json()
        check(isinstance(data, dict), "Expected an action.")
        cmd = data["action"]
        if cmd == "frame":
            active = bool(
                mode == "live" and self.video and self.video.ticket == data["ticket"]
            )
            if active:
                self.video.update(data.get("frame"))
            return web.json_response({"active": active})
        if cmd == "watch":
            check(mode == "live" and self.desk, "No arm configured.")
            async with asyncio.timeout(8):
                await self.desk.watch()
            return web.json_response({"desk": self.desk.status()})
        if cmd == "discover":
            async with asyncio.timeout(25):
                return self.snapshot(
                    mode,
                    robots=await inventory(self.desk.factory)
                    if self.desk
                    else await inventory(),
                )
        if cmd == "stop":
            check(self.desk, "No arm configured.")
            # Stop is independent of the action lock, model calls and camera.
            check(mode == "live", "Stop is only available from the arm controls.")
            check(
                self.desk.connected or self.desk.busy == "enable",
                "No control session was opened by Throw Again.",
            )
            try:
                async with asyncio.timeout(5):
                    sent = await self.desk.stop()
            finally:
                self.store.save(self.states["live"], "stop-requested")
            return self.snapshot(mode, sent=sent)
        if mode == "live":
            check(
                self.desk,
                "Start ./throw with --robot and --arm after confirming your assignment.",
            )
        lock = self.locks[mode]
        check(not lock.locked(), "An action is already in progress.")
        async with lock:
            original = self.states[mode]
            check(
                data.get("version") == original["version"]
                and data.get("id") == original["id"],
                "State changed in another window. Refresh and review.",
            )
            s = deepcopy(original)
            extra = {}
            event = None
            check(
                not s["pending"]
                or cmd
                in ("score", "discard", "read", "disable", "unlock", "observers"),
                "Confirm or discard the current landing first.",
            )
            if cmd == "reset":
                check(
                    mode != "live" or not self.desk.connected,
                    "Disable the arm before resetting.",
                )
                s = fresh(mode, s["cap"])
                if mode == "live":
                    s["pan"] = self.desk.binding.pan
            elif cmd == "calibrate":
                check(mode != "sim", "Select a camera lane.")
                check(
                    mode != "live" or not self.desk.connected,
                    "Disable before changing the mat calibration.",
                )
                s = fresh(mode, s["cap"])
                s["calibration"] = calibration(data)
                if mode == "live":
                    s["pan"] = self.desk.binding.pan
            elif cmd == "reuse":
                check(
                    mode == "live"
                    and not self.desk.connected
                    and not s["records"]
                    and not s["calibration"],
                    "Import only into an empty, disconnected arm session.",
                )
                source = self.states["camera"]
                check(
                    source["calibration"] and source["target"],
                    "Calibrate and mark a box in Webcam first.",
                )
                s["calibration"] = calibration(deepcopy(source["calibration"]))
                set_target(s, source["target"])
                event = {"from": source["id"]}
            elif cmd == "target":
                set_target(s, data["target"])
                event = s["target"]
            elif cmd == "round":
                check(
                    s["target"] and current(s),
                    "Throw once before starting another round.",
                )
                s["round"] += 1
                s["coach"] = None
            elif cmd == "skip":
                check(mode != "live" and s["drops"], "Drop check required on hardware.")
                s["drops"] = 0
            elif cmd == "practice":
                check(mode == "sim", "Only simulations can run automatically.")
                extra["motion"] = practice(s)
                event = s["records"][-1]["id"]
            elif cmd == "capture":
                check(mode == "camera", "Use the webcam-only lane for manual attempts.")
                begin(s)
            elif cmd == "score":
                check(
                    mode != "sim"
                    and data.get("source") in ("tracking", "manual", "visual"),
                    "Unknown source.",
                )
                check(
                    s["pending"] and data["trial"] == s["pending"]["id"],
                    "Wrong attempt.",
                )
                event = observe(
                    s, data.get("point"), data["source"], data.get("outcome")
                )["id"]
            elif cmd == "discard":
                check(
                    s["pending"] and data["trial"] == s["pending"]["id"],
                    "Wrong attempt.",
                )
                event = s["pending"]
                s["pending"] = None
            elif cmd == "coach":
                check(data["engine"] in self.coaches, "This coach is not configured.")
                check(not view(s)["complete"], "Move the box or start a new ten first.")
                stop_epoch = self.desk.epoch if mode == "live" else None
                s["coach"] = await coach.advise(s, data["engine"])
                if mode == "live":
                    self.desk.fence(stop_epoch)
                event = s["coach"]
            elif cmd == "local":
                s["coach"] = None
            else:
                check(mode == "live", "Choose the live arm tab for RUA commands.")
                d = self.desk
                d.busy = cmd
                try:
                    async with asyncio.timeout(40):
                        if cmd == "read":
                            await d.read()
                            event = d.last
                        elif cmd == "observers":
                            check(
                                data.get("confirm") == "observers",
                                "Confirm observer handover.",
                            )
                            await d.observers(data["roster"])
                            event = {"confirmedObservers": len(d.roster)}
                        elif cmd == "teach":
                            check(
                                not s["records"],
                                "Reset learning before teaching a new swing.",
                            )
                            await d.teach(data["pose"])
                            event = d.poses
                        elif cmd in ("enable", "disable", "unlock"):
                            check(
                                data.get("confirm") == cmd, "Confirm at the desk first."
                            )
                            if cmd == "enable":
                                check(
                                    s["target"],
                                    "Calibrate the mat and mark the box first.",
                                )
                                await d.enable()
                            elif cmd == "disable":
                                await d.disable()
                            else:
                                await d.unlock()
                        elif cmd == "preview":
                            op = data["op"]
                            if op in ("throw", "drop"):
                                check(
                                    op == proposal(s)["kind"]
                                    and s["target"]
                                    and not view(s)["complete"],
                                    "Check the current plan and target.",
                                )
                            extra["preview"] = await d.preview(
                                op, proposal(s), s["version"] + 1
                            )
                            event = extra["preview"]["job"]
                        elif cmd == "execute":
                            d.last_accepted = None
                            check(
                                d.ticket
                                and data["ticket"] == d.ticket[0]
                                and data["confirm"] == d.ticket[5],
                                "Review this operation at the arm.",
                            )
                            op = d.ticket[5]
                            scoring = op in ("throw", "drop")
                            if scoring:
                                self.video = VideoWatch(
                                    data["ticket"], data.get("frame")
                                )
                                self.video.verify()

                            def before_send(operation_id, compilation):
                                if scoring:
                                    self.video.verify()
                                    self.video = None
                                    begin(s).update(
                                        status="dispatching", operation=operation_id
                                    )
                                # Persist the intended command before the first network write.
                                # Its durable operation ID survives a lost admission response.
                                self.states[mode] = self.store.save(
                                    s,
                                    "dispatching",
                                    {
                                        "op": op,
                                        "operation": operation_id,
                                        "compilation": compilation,
                                    },
                                )

                            def accepted(run_id):
                                if scoring:
                                    s["pending"].update(run=run_id, status="running")
                                self.states[mode] = self.store.save(
                                    s, "accepted", {"op": op, "run": run_id}
                                )

                            event = await d.execute(
                                data["ticket"], s["version"], accepted, before_send
                            )
                            if scoring:
                                s["pending"].update(status="review")
                        else:
                            raise Problem("Unknown action.")
                except BaseException as exc:
                    if cmd in ("execute", "enable", "disable"):
                        d.halted = True
                        d.ticket = None
                        if s.get("pending") and s["pending"]["status"] in (
                            "running",
                            "dispatching",
                        ):
                            s["pending"]["status"] = "uncertain"
                        self.states[mode] = self.store.save(
                            s,
                            "interrupted",
                            {
                                "action": cmd,
                                "run": d.last_accepted if cmd == "execute" else None,
                                "error": type(exc).__name__,
                            },
                        )
                    raise
                finally:
                    if cmd == "execute":
                        self.video = None
                    d.busy = None
            self.states[mode] = self.store.save(s, cmd, event)
            return self.snapshot(mode, **extra)

    async def cleanup(self, _):
        if self.desk:
            await self.desk.close()
        self.store.close()

    def application(self):
        @web.middleware
        async def protect(request, handler):
            port = request.transport.get_extra_info("sockname")[1]
            hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            if request.host not in hosts:
                raise web.HTTPForbidden()
            origin = request.headers.get("Origin")
            if origin and origin != "http://" + request.host:
                raise web.HTTPForbidden()
            if request.method == "POST" and (
                not origin
                or request.content_type != "application/json"
                or not secrets.compare_digest(
                    request.headers.get("X-Throw-Key", ""), self.key
                )
            ):
                raise web.HTTPForbidden()
            try:
                response = await handler(request)
            except RobotOffline as exc:
                response = web.json_response(
                    {"error": str(exc), "code": "robot_offline"}, status=409
                )
            except Problem as exc:
                response = web.json_response({"error": str(exc)}, status=409)
            except (ValidationError, KeyError, TypeError, ValueError, IndexError):
                response = web.json_response(
                    {"error": "Check the values and try again."}, status=400
                )
            except asyncio.TimeoutError:
                response = web.json_response(
                    {
                        "error": "No confirmation in time. Check the physical arm and RUA before continuing."
                    },
                    status=504,
                )
            except web.HTTPException:
                raise
            except Exception as exc:  # noqa: BLE001 -- redact SDK errors at the HTTP boundary
                print("Operation failed:", type(exc).__name__, file=sys.stderr)
                response = web.json_response(
                    {
                        "error": f"{type(exc).__name__}. Check the service, credentials and arm state."
                    },
                    status=502,
                )
            if isinstance(response, web.WebSocketResponse):
                return response
            response.headers.update(
                {
                    "Cache-Control": "no-store",
                    "X-Content-Type-Options": "nosniff",
                    "Referrer-Policy": "no-referrer",
                    "Permissions-Policy": "camera=(self), microphone=()",
                    "Content-Security-Policy": f"default-src 'self'; connect-src 'self' ws://{request.host}; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; media-src 'self' blob:; frame-ancestors 'none'; object-src 'none'; base-uri 'none'",
                }
            )
            return response

        app = web.Application(middlewares=[protect], client_max_size=16384)
        app.router.add_get("/api/{mode}/state", self.state)

        async def wrist(request):
            return await send_view(request, self.key, self.desk)

        app.router.add_get("/api/live/wrist", wrist)
        app.router.add_get("/api/{mode}/export", self.download)
        app.router.add_post("/api/{mode}", self.apply)

        async def asset(request):
            path = request.match_info.get("name", "index.html")
            root = (WEB / path).resolve()
            if not root.is_relative_to(WEB) or not root.is_file():
                raise web.HTTPNotFound()
            if path.endswith(".gz"):
                return web.Response(
                    body=gzip.decompress(root.read_bytes()),
                    content_type="application/octet-stream",
                )
            return web.FileResponse(root)

        app.router.add_get("/", asset)
        app.router.add_get("/{name:.*}", asset)
        app.on_cleanup.append(self.cleanup)
        return app


async def check_desk(desk):
    try:
        async with asyncio.timeout(25):
            s = await desk.read()
            print(
                f"Hebbian Cloud · {desk.binding.robot} · {desk.label} · controller role {desk.binding.arm}"
            )
            print(
                f"{s.mode} · {len(s.measured_joints)} joints · gripper {s.gripper_opening:.2f} · advancing feedback"
            )
            print(
                "Session:",
                desk.session_state,
                "· controller tool position (mm):",
                desk.last["tip"],
            )
            print("Read only. No control session or motion requested.")
    finally:
        await desk.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8741)
    parser.add_argument(
        "--silver-lane",
        action="store_true",
        help="Bind to the verified Silver Lane desk and its private .env",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Read two feedback samples and exit without a control session",
    )
    parser.add_argument("--robot", help="Exact assigned Hebbian Cloud robot ID")
    parser.add_argument("--arm", help="Exact controller arm role")
    parser.add_argument(
        "--cap",
        type=float,
        default=1.0,
        help="Live swing speed cap in rad/s (default 1.0)",
    )
    parser.add_argument(
        "--pan",
        type=float,
        default=6.0,
        help="Maximum taught pan adjustment in degrees (default 6)",
    )
    parser.add_argument(
        "--grip", type=float, default=0.15, help="Grip opening fraction (default 0.15)"
    )
    parser.add_argument(
        "--open",
        type=float,
        default=0.75,
        help="Release opening fraction (default 0.75)",
    )
    parser.add_argument(
        "--codex",
        action="store_true",
        help="Offer opt-in, read-only Codex CLI coaching",
    )
    parser.add_argument("--data", type=Path, default=ROOT / ".throw-again")
    args = parser.parse_args()
    if args.silver_lane and (args.robot or args.arm):
        parser.error("--silver-lane already pins one robot, arm ID and controller role")
    if bool(args.robot) != bool(args.arm):
        parser.error("--robot and --arm must be supplied together")
    try:
        opts = {
            "cap": args.cap,
            "grip": args.grip,
            "opening": args.open,
            "pan": args.pan,
        }
        desk = None
        if args.silver_lane:
            desk = silver_lane_desk(**opts)
        elif args.robot:
            desk = Desk(Binding(args.robot, args.arm, **opts))
        if args.check:
            check(desk, "Use --silver-lane or --robot ID --arm ROLE with --check.")
            try:
                asyncio.run(check_desk(desk))
            except Problem as exc:
                parser.exit(1, f"Check failed · {exc}\n")
            except Exception as exc:  # noqa: BLE001 -- no raw SDK errors or secrets
                parser.exit(
                    1,
                    f"Could not verify the robot ({type(exc).__name__}). "
                    "Check the laptop network, Hebbian Cloud and login. Motor power is unknown.\n",
                )
            return
    except Problem as exc:
        parser.error(str(exc))
    args.data.mkdir(exist_ok=True, parents=True, mode=0o700)
    print(
        "Throw Again · Silver Lane ·",
        f"Bound to {desk.binding.robot} / {desk.binding.arm}. No motion on launch."
        if desk
        else "Practice and webcam. Hardware controls locked.",
        flush=True,
    )
    runtime = App(args.data / "trials.sqlite3", desk, args.codex)
    web.run_app(
        runtime.application(), host="127.0.0.1", port=args.port, access_log=None
    )


if __name__ == "__main__":
    main()
