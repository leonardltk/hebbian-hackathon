"""Run the production admission, tracking, command and persistence path offline."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

from tests.rig import FINISH, LOAD, ROLE, Rig, client_entry, session_entry
from throwing.lane import Problem, proposal
from throwing.learning import DEFAULT_BOX
from throwing.robot import Binding, RobotOffline, cloud_origin, make_job
from throwing.server import App, VideoWatch

MAT = {"length": 600, "width": 400, "corners": [[0, 0], [1, 0], [1, 1], [0, 1]]}


class Supervised(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "test.db"
        self.r = Rig()
        self.d = self.r.desk()
        self.app = App(self.path, self.d)
        self.addAsyncCleanup(self.app.cleanup, None)
        # Avoid the operator shutdown warning for in-memory components only.
        self.addCleanup(setattr, self.d, "connected", False)
        p = patch("throwing.robot.asyncio.sleep", new=AsyncMock())
        p.start()
        self.addCleanup(p.stop)

    @property
    def s(self):
        return self.app.states["live"]

    async def action(self, action, mode="live", **kwargs):
        s = self.app.states[mode]
        body = {"action": action, "id": s["id"], "version": s["version"], **kwargs}
        request = NS(match_info={"mode": mode}, json=AsyncMock(return_value=body))
        return json.loads((await self.app.apply(request)).text)

    async def ready(self):
        await self.action("calibrate", **MAT)
        await self.action("target", target=DEFAULT_BOX)
        await self.action("teach", pose="finish")
        self.r.q = LOAD.copy()
        await self.action("teach", pose="load")

    async def power(self):
        await self.ready()
        await self.action("enable", confirm="enable")
        self.assertTrue(self.d.enabled)
        self.assertEqual(self.d.session_state, "ours")

    async def run_op(self, op):
        preview = (await self.action("preview", op=op))["preview"]
        await self.action(
            "execute",
            ticket=preview["ticket"],
            confirm=op,
            frame={"number": 32, "age": 5},
        )
        return preview["job"]["steps"]

    async def prepare_throw(self):
        await self.power()
        await self.run_op("open")
        await self.run_op("grip")
        await self.run_op("drop")
        self.assertEqual(self.s["pending"]["status"], "review")
        await self.action(
            "score", trial=self.s["pending"]["id"], point=[255.0, 15.0], source="manual"
        )
        self.assertEqual(self.s["drops"], 0)
        await self.run_op("dry")
        self.assertTrue(self.d.dry)
        await self.run_op("return")
        await self.run_op("grip")

    async def test_complete_two_physical_attempts_using_recorded_contract(self):
        await self.prepare_throw()
        first = await self.run_op("throw")
        self.assertEqual(len(first), 1)
        cmd = first[0]["arms"][ROLE]
        self.assertEqual(cmd["waypoints"][0]["gripper_opening"], 0.75)
        self.assertNotIn("gripper_opening", cmd)
        trial = self.s["pending"]
        self.assertEqual(trial["run"], self.d.last_run)
        await self.action(
            "score", trial=trial["id"], point=[340.0, 20.0], source="tracking"
        )
        self.assertGreater(proposal(self.s)["aim"], 0)
        await self.run_op("return")
        await self.run_op("grip")
        second = await self.run_op("throw")
        self.assertEqual(len(second), 2)
        self.assertLessEqual(second[1]["arms"][ROLE]["max_joint_speed"], 1.0)
        output = await self.action(
            "score",
            trial=self.s["pending"]["id"],
            point=[430.0, -23.0],
            source="manual",
        )
        self.assertEqual(output["lane"]["hits"], 1)
        self.assertEqual(output["lane"]["attempts"], 2)
        await self.run_op("return")
        await self.action("disable", confirm="disable")
        self.assertEqual(self.r.calls[-2:], ["disable", "disconnect"])
        self.assertEqual(self.r.motor, "disabled")
        exported = self.app.store.export("live")
        self.assertEqual(
            sum(e["action"] == "accepted" for e in exported["events"]),
            self.r.calls.count("dispatch"),
        )
        self.assertEqual(self.app.store.export("sim")["events"], [])

    async def test_shared_session_and_camera_only_isolation(self):
        self.r.live_session = session_entry([client_entry("observer")])
        self.r.motor = "holding"
        desk = (await self.action("watch"))["desk"]
        self.assertEqual(desk["sessionState"], "other")
        self.assertEqual(desk["others"], ["observer"])
        for op, kw in [
            ("stop", {}),
            ("observers", {"confirm": "observers", "roster": desk["roster"]}),
            ("teach", {"pose": "load"}),
            ("disable", {"confirm": "disable"}),
        ]:
            with self.assertRaises(Problem):
                await self.action(op, **kw)
        self.assertEqual(self.r.calls, [])
        await self.action("calibrate", mode="camera", **MAT)
        await self.action("target", mode="camera", target=DEFAULT_BOX)
        await self.action("skip", mode="camera")
        await self.action("capture", mode="camera")
        await self.action(
            "score",
            mode="camera",
            trial=self.app.states["camera"]["pending"]["id"],
            point=[440, 0],
            source="manual",
        )
        await self.action("reuse")
        self.assertEqual(self.s["target"], DEFAULT_BOX)
        self.assertEqual(self.s["records"], [])
        self.assertEqual(self.s["drops"], 1)
        self.assertEqual(self.r.calls, [])

    async def test_recognises_only_agreed_connections(self):
        self.r.live_session = session_entry([client_entry("observer")])
        snapshot = (await self.action("watch"))["desk"]
        await self.action("observers", confirm="observers", roster=snapshot["roster"])
        await self.power()
        self.assertEqual(self.d.session_state, "ours")
        self.r.live_session.clients[0] = client_entry("observer", when="555")
        with self.assertRaises(Problem):
            await self.action("preview", op="open")
        self.assertIsNone(self.d.agreed)
        self.assertNotIn("dispatch", self.r.calls)
        with self.assertRaises(Problem):
            await self.action(
                "observers", confirm="observers", roster=snapshot["roster"]
            )

    async def test_race_during_connection_cannot_enable(self):
        await self.ready()
        self.r.failure = "race"
        with self.assertRaises(Problem):
            await self.action("enable", confirm="enable")
        self.assertEqual(self.r.calls, ["connect", "disconnect"])
        self.assertFalse(self.d.enabled)
        self.assertTrue(self.d.halted)

    async def test_no_recording(self):
        await self.ready()
        self.r.failure = "record"
        with self.assertRaises(Problem):
            await self.action("enable", confirm="enable")
        self.assertNotIn("enable", self.r.calls)

    async def test_read_guards(self):
        for target, key, value in [
            (self.r.entry, "id", "wrong"),
            (self.r.entry, "role", "wrong"),
            (self.r.entry, "feedback_age_ms", 501),
            (self.r.entry, "feedback_fresh", False),
            (self.r.entry.capabilities, "joint_names", ["wrong"]),
            (self.r.robot, "reservation", "busy"),
            (self.r, "interlocks", ["trip"]),
            (self.r, "fault", "blocked"),
            (self.r, "advance", False),
            (self.r, "lag_ms", 5000),
            (self.r, "lag_ms", -500),
            (self.r, "q", [0.0] * 4),
            (self.r, "motor", "moving"),
            (self.r, "opening", None),
        ]:
            with (
                self.subTest(key=key),
                patch.object(target, key, value),
                self.assertRaises(Problem),
            ):
                await self.d.read()
        self.r.q[1] = -1.814
        await self.d.read()
        with self.assertRaises(Problem):
            await self.d.teach("load")
        self.assertNotIn("connect", self.r.calls)

    async def test_disable_requires_verified_home(self):
        await self.power()
        self.r.home = [1.0] * 5
        with self.assertRaises(Problem):
            await self.action("disable", confirm="disable")
        self.assertNotIn("disable", self.r.calls)

    async def test_guard_unsafe_preview(self):
        await self.power()
        for op in ("grip", "drop", "dry", "throw", "return", "unknown"):
            with self.subTest(op=op), self.assertRaises(Problem):
                await self.action("preview", op=op)
        self.r.failure = "arm"
        with self.assertRaises(Problem):
            await self.action("preview", op="open")
        self.assertIsNone(self.d.ticket)
        self.assertNotIn("dispatch", self.r.calls)

    async def test_invalid_live_actions_are_never_automatic(self):
        for cmd in ("practice", "capture", "skip"):
            with self.assertRaises(Problem):
                await self.action(cmd)
        for mode in ("camera", "sim"):
            for cmd in ("teach", "enable", "stop", "execute", "watch", "preview"):
                with self.assertRaises(Problem):
                    await self.action(cmd, mode=mode)
        self.assertEqual(self.r.calls, [])

    async def test_changed_revision_cannot_run(self):
        await self.power()
        ticket = (await self.action("preview", op="open"))["preview"]["ticket"]
        self.r.revision += 1
        with self.assertRaises(Problem):
            await self.action("execute", confirm="open", ticket=ticket)
        self.assertTrue(self.d.halted)
        self.assertNotIn("dispatch", self.r.calls)

    async def test_replay_and_expiry(self):
        await self.power()
        ticket = (await self.action("preview", op="open"))["preview"]["ticket"]
        await self.action("execute", confirm="open", ticket=ticket)
        with self.assertRaises(Problem):
            await self.action("execute", confirm="open", ticket=ticket)
        await self.action("unlock", confirm="unlock")
        ticket = (await self.action("preview", op="grip"))["preview"]["ticket"]
        saved = self.d.ticket
        self.d.ticket = (*saved[:2], 0, *saved[3:])
        with self.assertRaises(Problem):
            await self.action("execute", confirm="grip", ticket=ticket)
        self.assertEqual(self.r.calls.count("dispatch"), 1)

    async def test_offline_overrides_disabled_inventory_and_invalidates_preview(self):
        await self.power()
        ticket = (await self.action("preview", op="open"))["preview"]["ticket"]
        self.r.robot.readiness = "offline"
        self.r.entry.mode = "disabled"
        self.r.entry.feedback_fresh = False
        self.r.entry.feedback_age_ms = None
        self.d.observation["at"] -= 2
        with self.assertRaisesRegex(RobotOffline, "Motor power is unknown"):
            await self.action("watch")
        self.assertIsNone(self.d.observation)
        self.assertIsNone(self.d.ticket)
        self.r.robot.readiness = "ready"
        with self.assertRaisesRegex(Problem, "feedback is stale"):
            await self.action("watch")
        self.r.entry.feedback_fresh = True
        self.r.entry.feedback_age_ms = 25
        desk = (await self.action("watch"))["desk"]
        self.assertEqual(desk["observation"]["mode"], "holding")
        with self.assertRaisesRegex(Problem, "Review this operation"):
            await self.action("execute", confirm="open", ticket=ticket)
        self.assertNotIn("dispatch", self.r.calls)

    async def test_intervening_command_blocks_stale_preview(self):
        await self.power()
        ticket = (await self.action("preview", op="open"))["preview"]["ticket"]
        self.r.last = NS(command_id="different")
        with self.assertRaises(Problem):
            await self.action("execute", confirm="open", ticket=ticket)
        self.assertNotIn("dispatch", self.r.calls)

    async def test_timeout_cancels_once_and_cannot_score(self):
        await self.prepare_throw()
        self.r.failure = "timeout"
        with self.assertRaises(TimeoutError):
            await self.run_op("throw")
        self.assertEqual(self.r.calls[-2:], ["dispatch", "cancel"])
        self.assertTrue(self.d.halted)
        self.assertEqual(self.s["pending"]["status"], "uncertain")
        with self.assertRaises(Problem):
            await self.action(
                "score",
                trial=self.s["pending"]["id"],
                source="manual",
                point=[365.0, 5.0],
            )
        await self.action("discard", trial=self.s["pending"]["id"])
        self.assertEqual(len(self.s["records"]), 1)

    async def test_stop_interrupts_pending_request(self):
        await self.power()
        self.r.failure = "wait"
        running = asyncio.create_task(self.run_op("open"))
        await asyncio.wait_for(self.r.admitted.wait(), 2)
        with self.assertRaises(Problem):
            await self.action("read")
        result = await self.action("stop")
        self.assertTrue(result["sent"])
        self.assertTrue(result["desk"]["halted"])
        self.r.resume.set()
        with self.assertRaises(Problem):
            await running
        self.assertTrue(self.d.halted)
        self.assertIn("stop", self.r.calls)
        self.assertNotIn("disable", self.r.calls)
        self.assertEqual(self.r.calls.count("dispatch"), 1)

    async def test_interlock_recovered_during_motion_is_still_detected(self):
        await self.power()
        self.r.failure = "wait"
        running = asyncio.create_task(self.run_op("open"))
        await asyncio.wait_for(self.r.admitted.wait(), 2)
        self.r.revision += 1
        with self.assertRaisesRegex(Problem, "safety condition"):
            await asyncio.wait_for(running, 1)
        self.assertEqual(self.r.calls[-1], "cancel")
        self.assertTrue(self.d.halted)

    async def test_inflight_loss_of_feedback_requests_cancellation(self):
        await self.power()
        self.r.failure = "wait"
        running = asyncio.create_task(self.run_op("open"))
        await asyncio.wait_for(self.r.admitted.wait(), 2)
        self.r.lag_ms = 5100
        with self.assertRaisesRegex(Problem, "delayed"):
            await asyncio.wait_for(running, 1)
        self.assertEqual(self.r.calls[-1], "cancel")
        self.assertTrue(self.d.halted)

    async def test_expected_motion_does_not_trip_monitor(self):
        await self.power()
        self.r.failure = "wait"
        running = asyncio.create_task(self.run_op("open"))
        await asyncio.wait_for(self.r.admitted.wait(), 2)
        self.r.motor = "moving"
        event = asyncio.Event()
        asyncio.get_running_loop().call_later(0.23, event.set)
        await event.wait()
        self.assertFalse(running.done())
        self.r.motor = "holding"
        self.r.resume.set()
        await running
        self.assertFalse(self.d.halted)
        self.assertNotIn("cancel", self.r.calls)

    async def test_unexpected_shoulder_movement_during_grip(self):
        await self.power()
        self.r.failure = "wait"
        running = asyncio.create_task(self.run_op("open"))
        await asyncio.wait_for(self.r.admitted.wait(), 2)
        self.r.q[0] += 0.31
        with self.assertRaises(Problem):
            await asyncio.wait_for(running, 1)
        self.assertEqual(self.r.calls[-1], "cancel")
        self.assertTrue(self.d.halted)

    async def test_missing_crossing(self):
        await self.prepare_throw()
        self.r.failure = "missing"
        with self.assertRaisesRegex(Problem, "checkpoint"):
            await self.run_op("throw")
        self.assertEqual(self.s["pending"]["status"], "uncertain")

    async def test_gripper_not_open_at_finish(self):
        await self.prepare_throw()
        self.r.failure = "jaw"
        with self.assertRaisesRegex(Problem, "release unconfirmed"):
            await self.run_op("throw")
        self.assertTrue(self.d.halted)

    async def test_frame_stale_while_waiting_for_cloud(self):
        await self.power()
        await self.run_op("open")
        await self.run_op("grip")
        ticket = (await self.action("preview", op="drop"))["preview"]["ticket"]
        original = self.d.read

        async def interrupted(mode):
            state = await original(mode)
            await self.action("frame", ticket=ticket, frame=None)
            return state

        count = self.r.calls.count("dispatch")
        with (
            patch.object(self.d, "read", interrupted),
            self.assertRaisesRegex(Problem, "stalled"),
        ):
            await self.action(
                "execute", ticket=ticket, confirm="drop", frame={"number": 1, "age": 5}
            )
        self.assertEqual(count, self.r.calls.count("dispatch"))
        self.assertIsNone(self.s["pending"])

    async def test_duplicate_frame_cannot_refresh_camera_watch(self):
        watch = VideoWatch("abc", {"number": 2, "age": 5})
        watch.seen -= 1.5
        watch.update({"number": 2, "age": 0})
        with self.assertRaises(Problem):
            watch.verify()
        watch.update({"number": 3, "age": 5})
        watch.verify()
        for snapshot in ({"number": -1, "age": 0}, {"number": 4, "age": 600}):
            with self.assertRaises(Problem):
                watch.update(snapshot)

    async def test_limits_no_local_or_unbounded_job(self):
        for address in (
            "http://localhost:3000",
            "http://192.168.1.2",
            "https://other.example",
        ):
            with self.assertRaises(Problem):
                cloud_origin(address)
        for k, v in (("pan", 18), ("grip", 0.64), ("opening", 1.1), ("cap", 2.5)):
            with self.assertRaises(Problem):
                Binding("robot", ROLE, **{k: v})
        for k, v in (("speed", 1.1), ("aim", 8.0), ("release", 90.0)):
            with self.assertRaises(Problem):
                make_job(
                    self.d.binding,
                    {"finish": FINISH, "load": LOAD},
                    "throw",
                    {"kind": "throw", "speed": 0.6, "release": 32.0, "aim": 0.0, k: v},
                )
