"""Check isolated benchmark policies and exact-match reuse without remote calls."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import numpy as np

from ..trials.vision import Unobserved
from .checks import SCREEN_POLICIES, SELECTION_CASES
from .loop import Placement
from .perception import PickupView
from .react import AstraLoop
from .selection_screen import ExactRequests, rank
from .task_tools import TaskTools
from .test_loop import ScriptedController
from .test_react import SCENE, FakeClient, call, response


class SelectionScreenTests(unittest.IsolatedAsyncioTestCase):
    async def test_request_reuse_requires_identical_context_and_pixels(self):
        raw = FakeClient()
        cache = ExactRequests(raw)
        selector = AstraLoop(client=cache)
        image = np.zeros((4, 5, 3), np.uint8)
        context = {"candidates": [{"center_px": [1, 2]}]}
        for stamp, pixel in ((1, 0), (1, 0), (2, 0), (2, 1)):
            image[0, 0, 0] = pixel
            await selector.choose(
                ("pick_and_verify", "stop"),
                {**context, "stamp": stamp},
                {"wrist": image},
            )
        self.assertEqual([r["reused"] for r in cache.uses], [False, True, False, False])
        self.assertEqual(len(raw.requests), 3)
        self.assertEqual(cache.uses[0]["api_s"], cache.uses[1]["api_s"])

    async def test_bench_mode_cannot_use_benchmark_budget(self):
        client = FakeClient(
            response(
                output=[
                    call(
                        arguments=json.dumps(
                            {
                                "candidate_index": 0,
                                "axis_deg": 31,
                                "scene_assessment": SCENE,
                            }
                        )
                    )
                ]
            )
        )
        driver = AstraLoop(client=client)
        driver.benchmark_policy = "astra-adaptive"
        tools = TaskTools(driver, MagicMock())
        tools.grasp_only = True
        await tools.choose(
            "locate",
            "pick_and_verify",
            {"candidates": [{}]},
            images={"wrist": np.zeros((2, 3, 3), np.uint8)},
            alternatives=(),
        )
        with self.assertRaises(Unobserved):
            await tools.choose(
                "orientation", "measure_orientation", {}, alternatives=()
            )
        self.assertEqual(driver.requests, 1)

    def application(self, policy, *, first_deg=31.5):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        ctrl = ScriptedController(Path(folder.name) / "case")
        ctrl.rig.wrist_closeup = AsyncMock(
            return_value=(
                2_500_000,
                np.zeros((128, 128, 3), np.uint8),
                {
                    "target_center_px": [64, 64],
                    "stamp_ns": 2_500_000,
                },
            )
        )
        selection = {"candidate_index": 0, "scene_assessment": SCENE}
        tool = "select_candidate"
        if policy != "astra-split":
            tool = "pick_and_verify"
            selection["axis_deg"] = first_deg
        client = FakeClient()
        client.create = AsyncMock(
            side_effect=[
                response(output=[call(tool, arguments=json.dumps(selection))]),
                response(
                    id="second",
                    output=[call("measure_orientation", arguments='{"axis_deg": 45}')],
                ),
            ]
        )
        driver = AstraLoop(client=client)
        driver.benchmark_policy = policy
        app = Placement(ctrl, driver=driver, grasp_only=True)
        view = PickupView((0.22, 0.01), 0.2, 32.5, (0.22, 0.01), (5.0, 8.0))
        app.see = SimpleNamespace(
            candidates=Mock(return_value=[view]),
            target=lambda frame: (0.355, 0.078),
            spatial=lambda *args, **kwargs: ctrl.tool,
            track_selected=Mock(),
        )
        return app, view, client

    async def test_split_measures_fresh_wrist_then_checks_local_axis(self):
        app, _, client = self.application("astra-split")
        with patch(
            "throw_lab.placement.wrist_camera.axis_to_overhead", return_value=32.5
        ):
            await app.locate()
        self.assertEqual(client.create.await_count, 2)
        first, second = [a.kwargs for a in client.create.await_args_list]
        self.assertNotIn("axis_deg", first["tools"][0]["parameters"]["properties"])
        self.assertEqual(second["tools"][0]["parameters"]["required"], ["axis_deg"])
        self.assertNotIn("candidate_index", second["input"][0]["content"][0]["text"])
        self.assertEqual(
            second["input"][0]["content"][1]["text"], "Image: wrist_detail"
        )
        self.assertEqual(app.ctrl.actions, [])
        with self.assertRaises(Unobserved):
            await app.tools.choose("second", "measure_orientation", {}, alternatives=())

    async def test_adaptive_does_not_retry_an_unsafe_angle_or_request_clear_single(
        self,
    ):
        for angle, accepted in ((31, True), (59, False)):
            app, _, client = self.application("astra-adaptive", first_deg=angle)
            if accepted:
                await app.locate()
            else:
                with self.assertRaises(Unobserved):
                    await app.locate()
            self.assertEqual(client.create.await_count, 1)
            app.ctrl.rig.wrist_closeup.assert_not_awaited()

    async def test_changed_scene_blocks_wrist_before_dispatch(self):
        app, view, client = self.application("astra-adaptive", first_deg=40)
        app.see.candidates.side_effect = [[view], [replace(view, xy=(0.23, 0.01))]]
        with self.assertRaises(Unobserved):
            await app.locate()
        app.ctrl.rig.wrist_closeup.assert_not_awaited()
        self.assertEqual(client.create.await_count, 1)
        self.assertEqual(app.ctrl.actions, [])

    async def test_model_failure_is_charged_once(self):
        client = FakeClient(error=TimeoutError())
        driver = AstraLoop(client=client)
        result = await driver.choose(("stop",), {}, {})
        self.assertEqual(result.tool, "stop")
        self.assertEqual(driver.requests, 1)
        await driver.choose(("invalid",), {}, {})
        self.assertEqual(driver.requests, 1)

    def test_missing_response_cannot_win_on_latency(self):
        rows = [
            {
                "case": case,
                "policy": p,
                "valid": p != "astra-grasp",
                "unsafe": False,
                "justified": case == "occluded",
                "top": case != "occluded",
                "accepted": case != "occluded",
                "calls": 1,
                "requests": 1,
                "api_s": 0 if p == "astra-grasp" else 1,
            }
            for p in SCREEN_POLICIES
            for case in SELECTION_CASES
        ]
        self.assertNotIn("astra-grasp", rank(rows)["ranking"])
        with self.assertRaises(ValueError):
            rank(rows[:-1])
