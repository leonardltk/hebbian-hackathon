"""Exercise the application control flow with offline image and SDK doubles."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np

from ..trials.pickup import Pickup
from .adviser import Advice, AstraAdviser
from .decisions import Correction, Outcome
from .journal import Journal
from .loop import Placement
from .motion import Mount
from .perception import PickupView
from .sensors import Frame, TaskGeometry
from .test_adviser import FakeClient
from .test_placement import camera


class ScriptedController:
    """Test the state machine only. None of these pose values are measured."""

    def __init__(self, folder):
        self.arm = SimpleNamespace(name="arm")
        self.rig = SimpleNamespace(
            geometry=TaskGeometry(),
            clock_domain="fake",
            required_cameras=(),
            calibration={
                "overhead": camera(0),
                "front": camera(-0.3),
                "side": camera(0.3),
            },
            begin=lambda: None,
            finish=lambda: iter(()),
        )
        self.mount = Mount((0.0, 1.5), 0.17, 0.032, 0.36, (0.75, -0.5, 0.3, 1.0, 0.0))
        self.goals = SimpleNamespace(
            grasp=lambda *args: Pickup((0.1,) * 5, (0.2,) * 5),
            above=lambda *args: (0.3,) * 5,
        )
        self.log = Journal(folder)
        self.frame = None
        self.tool = (0.22, 0.01, 0.018)
        self.stage = "setup"
        self.reconcile = False
        self.time_ns = 0
        self.actions = []

    async def observe(self, stage, *, span_ns=0):
        self.stage = stage
        self.time_ns += span_ns + 1_000_000
        self.frame = Frame(self.time_ns, {"overhead": np.zeros((30, 40, 3), np.uint8)})
        return self.frame

    async def act(self, stage, action):
        self.actions.append(stage)
        if stage == "lift":
            self.tool = (0.22, 0.01, 0.055)
        if stage.startswith("transport_"):
            self.tool = (0.355, 0.078, 0.18)
        return await self.observe(stage)


class PlacementTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ctrl = ScriptedController(Path(tmp.name) / "test")
        self.model = SimpleNamespace(model="requested", review=AsyncMock())
        self.app = Placement(self.ctrl, adviser=self.model)
        self.view = PickupView((0.22, 0.01), 0.2, 32.5, (0.22, 0.01), (5.0, 8.0))
        self.app.see = SimpleNamespace(
            candidates=lambda f: [self.view],
            target=lambda f: (0.355, 0.078),
            spatial=lambda *args, **kwargs: (
                (0.355, 0.078, 0.011)
                if "release" in self.ctrl.actions
                else self.ctrl.tool
            ),
            support_overlap=lambda *args: {"front": 0.9, "side": 0.95},
        )
        self.selection = Advice("confirm", "private", "actual", "resp_1", 32.5, 0)
        self.confirm = Advice("confirm", "private", "actual", "resp_2")
        self.rescan = Advice("reobserve", "private", "actual", "resp_3")

    async def test_two_reviews_do_not_bypass_verification(self):
        self.model.review.side_effect = [self.selection, self.confirm]
        result = await self.app.run()
        self.assertEqual(result["outcome"], Outcome.PLACED)
        self.assertEqual(result["runtime_models"], ["actual", "actual"])
        self.assertEqual(
            self.ctrl.actions,
            [
                "open",
                "approach",
                "lower",
                "close",
                "lift",
                "transport_0",
                "release",
                "withdraw",
            ],
        )
        self.assertNotIn("private", (self.ctrl.log.path / "events.jsonl").read_text())
        self.assertIsNone(result["crossing_error_m"])

    async def test_api_failure_stops_once_without_any_action(self):
        client = FakeClient(error=TimeoutError("not for logs"))
        self.app.adviser = AstraAdviser(client=client)
        result = await self.app.run()
        self.assertEqual(result["outcome"], Outcome.UNKNOWN)
        self.assertEqual(self.ctrl.actions, [])
        self.assertEqual(result["reviews"], 1)
        self.assertEqual(result["runtime_models"], [])
        self.assertNotIn(
            "not for logs", (self.ctrl.log.path / "events.jsonl").read_text()
        )

    async def test_review_orientation_must_match_measured_axis(self):
        self.model.review.side_effect = [
            Advice("confirm", "private", "actual", "resp_1", 90.0, 0),
            Advice("stop", "private", "actual", "resp_2"),
        ]
        result = await self.app.run()
        self.assertEqual(result["outcome"], Outcome.UNKNOWN)
        self.assertEqual(self.ctrl.actions, [])
        self.assertIn("orientation", result["issue"])

    async def test_lift_ambiguity_requires_another_review_and_hold(self):
        self.model.review.side_effect = [self.selection, self.rescan, self.confirm]
        result = await self.app.run()
        self.assertEqual(result["outcome"], Outcome.PLACED)
        self.assertEqual(result["reviews"], 3)
        self.assertEqual(self.ctrl.actions.count("lift"), 1)
        self.assertIn(
            "retain_after_review", (self.ctrl.log.path / "events.jsonl").read_text()
        )

    async def test_user_must_not_reuse_correction_for_another_calibration(self):
        with self.assertRaisesRegex(ValueError, "another arm or calibration"):
            Placement(self.ctrl, memory=Correction("different-setup"))

    async def test_ambiguous_candidates_need_selection(self):
        self.app.adviser = None
        self.app.see.candidates = lambda f: [self.view, self.view]
        result = await self.app.run()
        self.assertEqual(self.ctrl.actions, [])
        self.assertEqual(result["outcome"], Outcome.UNKNOWN)

    async def test_plate_moving_with_fingers_does_not_count_as_grasp(self):
        self.model.review.side_effect = [self.selection, self.confirm]
        self.app.see.support_overlap = lambda *args: {"front": 0.3, "side": 0.15}
        result = await self.app.run()
        self.assertFalse(result["pick_verified"])
        self.assertEqual(self.ctrl.actions[-1], "lift")
        self.assertEqual(result["outcome"], Outcome.UNKNOWN)
