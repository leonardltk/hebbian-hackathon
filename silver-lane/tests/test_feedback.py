import json
import math
import tempfile
import unittest
from pathlib import Path
from statistics import mean
from unittest.mock import AsyncMock, patch

from throwing.coach import POLICIES, advise, packet, parse_answer
from throwing.lane import (
    Problem,
    Store,
    begin,
    current,
    fresh,
    observe,
    practice,
    proposal,
    set_target,
    view,
)
from throwing.learning import DEFAULT_BOX, THROW_LIMITS, miss, next_plan
from throwing.physics import RADIUS, G, simulate
from throwing.server import calibration


def round_of_ten(s):
    while not view(s)["complete"]:
        practice(s)
    return current(s)


class Feedback(unittest.TestCase):
    def test_twodrops_then_ten(self):
        s = fresh("sim", 1.8)
        for i in (1, 2):
            motion = practice(s)
            self.assertEqual(view(s)["attempts"], 0)
            self.assertEqual(motion["start"], motion["finish"])
            self.assertEqual(motion["velocity"], [0.0, 0.0, 0.0])
        rows = round_of_ten(s)
        self.assertEqual(len(rows), 10)
        self.assertEqual(len(s["records"]), 12)
        self.assertGreaterEqual(view(s)["hits"], 6)
        self.assertLess(rows[-1]["error"], rows[0]["error"] / 3)
        with self.assertRaises(Problem):
            practice(s)

    def test_real_displacement_not_predetermined(self):
        s = fresh("sim", 1.8)
        s["drops"] = 0
        p = proposal(s)
        flight = simulate(p, 7)
        self.assertGreater(flight["release"], flight["crossing"])
        self.assertLess(flight["crossing"], flight["duration"])
        t = flight["flight"]
        for i in (0, 1):
            self.assertAlmostEqual(
                flight["origin"][i] + flight["velocity"][i] * t,
                flight["landing"][i] / 1000,
                delta=0.00051,
            )
        self.assertAlmostEqual(
            flight["origin"][2] + flight["velocity"][2] * t - G * t * t / 2, RADIUS
        )
        self.assertNotEqual(
            flight["landing"], simulate({**p, "speed": 1.4}, 7)["landing"]
        )
        self.assertNotEqual(flight["landing"], simulate({**p, "aim": -5}, 7)["landing"])
        self.assertNotEqual(
            flight["landing"], simulate({**p, "release": 55}, 7)["landing"]
        )

    def test_retarget_does_not_rewrite_history(self):
        s = fresh("sim", 1.8)
        rows = round_of_ten(s)
        old = json.dumps(rows)
        set_target(s, {**DEFAULT_BOX, "x": 371, "y": 35})
        self.assertEqual(view(s)["attempts"], 0)
        self.assertEqual(s["round"], 2)
        self.assertEqual(s["drops"], 0)
        p = proposal(s)
        self.assertLess(p["speed"], rows[-1]["plan"]["speed"])
        self.assertLess(p["aim"], rows[-1]["plan"]["aim"])
        self.assertNotEqual(p["speed"], 0.62)
        second = round_of_ten(s)
        self.assertEqual(
            old,
            json.dumps(
                [
                    r
                    for r in s["records"]
                    if r["round"] == 1 and r["plan"]["kind"] == "throw"
                ]
            ),
        )
        self.assertLess(mean(r["error"] for r in second[-3:]), 15)

    def test_target_sweep(self):
        results = []
        for x in range(320, 451, 10):
            for y in range(-60, 61, 15):
                s = fresh("sim", 1.8)
                set_target(s, {**DEFAULT_BOX, "x": x, "y": y})
                rows = round_of_ten(s)
                results.append(
                    (
                        rows[0]["error"],
                        mean(t["error"] for t in rows[-3:]),
                        view(s)["hits"],
                    )
                )
        a, b, c = map(mean, zip(*results))
        self.assertLess(b, a * 0.3)
        self.assertGreater(c, 6)
        print(
            f"{len(results)} simulated targets · mean first error {a:.2f} mm · final three {b:.2f} mm · mean hits {c:.2f}/10"
        )

    def test_corrections_respect_per_step_and_live_limits(self):
        for cap in (0.35, 0.62, 0.91, 1.8):
            s = fresh("live", cap, DEFAULT_BOX)
            s.update(pan=4.0, drops=0, calibration={"width": 1000, "length": 2000})
            for i in range(10):
                prev = begin(s)["plan"]
                observe(s, [0 if i < 5 else 1950, 250 * (-1) ** i], "tracking")
                for p in POLICIES:
                    new = next_plan(s, p)
                    for (k, (lo, hi)), step in zip(THROW_LIMITS.items(), (0.2, 4, 2)):
                        self.assertLessEqual(abs(prev[k] - new[k]), step + 1e-8)
                        self.assertTrue(lo <= new[k] <= hi)
                    self.assertLessEqual(abs(new["aim"]), s["pan"])
                    self.assertLessEqual(new["speed"], cap)

    def test_inverse_corrections(self):
        for point, direction in [([370, 20], 1), ([480, -60], -1)]:
            s = fresh("camera", 1.8, DEFAULT_BOX)
            s.update(calibration={"width": 400, "length": 600}, drops=0)
            before = begin(s)["plan"]
            observe(s, point, "manual")
            after = proposal(s)
            for axis in ("speed", "release", "aim"):
                self.assertGreater((after[axis] - before[axis]) * direction, 0)

    def test_bounds_and_interaction(self):
        self.assertTrue(miss([460, 4], DEFAULT_BOX)["hit"])
        self.assertFalse(miss([461, 4], DEFAULT_BOX)["hit"])
        mat = {"length": 600, "width": 400, "corners": [[0, 0], [1, 0], [1, 1], [0, 1]]}
        s = fresh("camera", 1.8)
        with self.assertRaises(Problem):
            begin(s)
        with self.assertRaises(Problem):
            calibration({**mat, "corners": [[0, 0], [1, 0], [0, 1], [1, 1]]})
        s["calibration"] = calibration(mat)
        with self.assertRaises(Problem):
            set_target(s, {**DEFAULT_BOX, "y": 190})
        set_target(s, DEFAULT_BOX)
        begin(s)
        with self.assertRaises(Problem):
            begin(s)
        for p in [
            None,
            [700, 1],
            [150, 300],
            [math.nan, 1],
            [math.inf, 0],
            ["1", 2],
            [True, False],
        ]:
            with self.assertRaises(Problem):
                observe(s, p, "tracking")
        observe(s, [100, 10], "manual")
        p = proposal(s)
        begin(s)
        observe(s, None, "visual", "in")
        self.assertEqual(view(s)["hits"], 1)
        self.assertIsNone(current(s)[0]["error"])
        self.assertEqual(p, proposal(s))

    def test_persistence_modes_and_archive(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "test.sqlite"
            db = Store(path)
            s = db.load("sim")
            practice(s)
            db.save(s, "practice")
            db.close()
            db = Store(path)
            self.assertEqual(s, db.load("sim"))
            self.assertEqual(db.load("live")["records"], [])
            s2 = fresh("sim", 1.8)
            db.save(s2, "reset")
            self.assertEqual(len(db.export("sim")["sessions"]), 2)
            self.assertEqual(len(db.export("sim")["events"]), 2)
            self.assertEqual(s2, db.load("sim"))
            db.close()


class Coach(unittest.IsolatedAsyncioTestCase):
    async def test_choices_are_typed_and_secret_free(self):
        s = fresh("sim", 1.8)
        for _ in range(4):
            practice(s)
        s["records"][-1]["run"] = "robot-run-id"
        s["records"][-1]["plan"]["note"] = "untrusted content"
        data = packet(s)
        self.assertNotIn("robot-run-id", json.dumps(data))
        self.assertNotIn("untrusted content", json.dumps(data))
        self.assertEqual(set(data["candidates"]), set(POLICIES))
        for api, method in (("openai", "responses"), ("codex", "codex")):
            with patch(
                "throwing.coach." + method,
                new=AsyncMock(
                    return_value='{"policy":"repeat","reason":"Check scatter."}'
                ),
            ):
                s["coach"] = await advise(s, api)
                self.assertEqual(proposal(s), data["candidates"]["repeat"])
                self.assertEqual(s["coach"]["engine"], api)
        for raw in [
            '{"policy":"fast","reason":"x"}',
            '{"policy":"gentle","reason":"","cmd":1}',
            '{"policy":"repeat","reason":null}',
            "[]",
        ]:
            with self.assertRaises(Problem):
                parse_answer(raw, "openai")

    async def test_failure_does_not_change_plan(self):
        s = fresh("sim", 1.8)
        s["drops"] = 0
        practice(s)
        plan = proposal(s)
        with (
            patch("throwing.coach.responses", new=AsyncMock(side_effect=TimeoutError)),
            self.assertRaises(Problem),
        ):
            await advise(s, "openai")
        self.assertEqual(plan, proposal(s))
