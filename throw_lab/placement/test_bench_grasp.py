"""Exercise the physical one-call policy with local doubles and synthetic pixels."""

import json
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as Bag
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import numpy as np

from ..trials.vision import Unobserved
from .__main__ import parse
from .bench import BenchPlacement
from .bench_evidence import BENCH_MODEL
from .bench_images import Support, WorkspaceReference, workspace_pill
from .bench_sdk import BenchSession, bench
from .bench_vision import Detection, ImageCandidate
from .continuous import wait_for_pill
from .feedback import FeedbackUnavailable
from .operator_run import verified_return
from .react import AstraLoop
from .station import Mark
from .task_tools import TaskTools
from .test_react import SCENE, FakeClient, call, response


def observed(item):
    return Detection("observed", (item,), item, image_shape=(240, 320))


class AutonomousChecks(unittest.IsolatedAsyncioTestCase):
    async def test_full_view_interlock_blocks_a_change_away_from_the_plate(self):
        approval = AsyncMock(return_value=True)
        guard = WorkspaceReference(approval)
        plate = Support((1240, 750), (200.0, 200.0), 30000)
        empty = np.full((1080, 1920, 3), [175, 119, 170], dtype=np.uint8)
        self.assertFalse(guard.unchanged(empty, plate))
        await guard.authorize(empty, ("station", "work-area"), Path("initial.jpg"))
        ready = empty.copy()
        y, x = np.ogrid[:1080, :1920]
        ready[((x - 1240) / 38) ** 2 + ((y - 750) / 18) ** 2 <= 1] = [128, 86, 110]
        self.assertIsNotNone(workspace_pill(ready, plate))
        self.assertTrue(guard.unchanged(ready, plate))
        blocked = ready.copy()
        blocked[180:680, 450:590] = [220, 155, 112]
        self.assertIsNotNone(workspace_pill(blocked, plate))
        self.assertFalse(guard.unchanged(blocked, plate))
        await guard.authorize(blocked, ("station", "work-area"), Path("second.jpg"))
        self.assertFalse(guard.unchanged(blocked, plate))
        self.assertTrue(guard.unchanged(ready, plate))
        approval.assert_awaited_once()
        with self.assertRaises(Unobserved):
            await guard.authorize(ready, ("station", "other"), Path("other.jpg"))

    async def test_cancelled_start_does_not_save_a_workspace_reference(self):
        guard = WorkspaceReference(AsyncMock(return_value=False))
        with self.assertRaises(Unobserved):
            await guard.authorize(
                np.zeros((1, 1, 3)), ("station", "camera"), Path("initial.jpg")
            )
        self.assertIsNone(guard.reference)

    def test_bench_switch_is_explicit_and_supervised(self):
        args = [
            "bench",
            "--station",
            "unused",
            "--output",
            "unused",
            "--robot",
            "unused",
            "--supervised",
        ]
        self.assertEqual(parse(args).driver, "astra")
        self.assertEqual(
            parse([*args, "--driver", "astra-grasp"]).driver, "astra-grasp"
        )
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            parse([*args[:-1], "--driver", "astra-grasp"])

    async def test_unsupervised_or_invalid_start_rejected_before_connecting(self):
        params = {
            "station": Bag(identity=Bag(robot_id="test")),
            "output": Path("unused"),
            "robot": "test",
            "selector": None,
            "helper": None,
            "execute": True,
            "supervised": True,
            "driver": AstraLoop(BENCH_MODEL, client=FakeClient()),
            "grasp_only": True,
            "workspace": WorkspaceReference(AsyncMock()),
        }
        with (
            patch("throw_lab.placement.bench_sdk.RuaClient") as client,
            patch("throw_lab.placement.bench_sdk.credentials") as auth,
        ):
            for extra in (
                {"previous_return": {"kind": "low"}},
                {"resume_occupied": Path("unused")},
                {"execute": False},
                {"supervised": False},
                {"driver": None},
                {"workspace": None},
                {"watch_plate": True, "previous_return": {"kind": "low"}},
            ):
                with self.subTest(keys=list(extra)), self.assertRaises(ValueError):
                    await bench(**(params | extra))
            client.assert_not_called()
            auth.assert_not_called()

    def test_workspace_requires_one_complete_capsule(self):
        plate = Support((140.0, 140.0), (200.0, 200.0), 30000)
        y, x = np.mgrid[:280, :280]

        def image(centers):
            rgb = np.full((280, 280, 3), [175, 119, 170], dtype=np.uint8)
            for u, v in centers:
                rgb[((x - u) / 38) ** 2 + ((y - v) / 18) ** 2 <= 1] = [128, 86, 110]
            return rgb

        self.assertIsNone(workspace_pill(image([]), plate))
        self.assertIsNone(workspace_pill(image([(140, 100), (140, 180)]), plate))
        self.assertIsNone(workspace_pill(image([(230, 140)]), plate))
        self.assertIsNone(workspace_pill(image([(199, 140)]), plate))
        self.assertIsNone(
            workspace_pill(image([(140, 140)]), replace(plate, visible_area_px=5000))
        )
        self.assertLess(
            np.linalg.norm(
                np.subtract(workspace_pill(image([(140, 140)]), plate), (140, 140))
            ),
            2,
        )

    def test_cloud_plate_shadow_does_not_merge_with_the_capsule(self):
        plate = Support((140.0, 140.0), (200.0, 200.0), 30000)
        y, x = np.mgrid[:280, :280]
        rgb = np.full((280, 280, 3), [175, 119, 170], dtype=np.uint8)
        # A dark purple lip and the capsule shadow both pass the original red test.
        rgb[((x - 140) ** 2 + (y - 140) ** 2 > 85**2) & (y > 200)] = [140, 84, 122]
        rgb[((x - 130) / 30) ** 2 + ((y - 125) / 45) ** 2 <= 1] = [127, 65, 111]
        self.assertIsNone(workspace_pill(rgb, plate))
        rgb[((x - 140) / 19) ** 2 + ((y - 125) / 38) ** 2 <= 1] = [105, 62, 76]
        np.testing.assert_allclose(workspace_pill(rgb, plate), (140, 125), atol=1)
        rgb[((x - 190) / 19) ** 2 + ((y - 125) / 38) ** 2 <= 1] = [105, 62, 76]
        self.assertIsNone(workspace_pill(rgb, plate))

    async def test_missing_or_moving_workspace_object_blocks_handoff(self):
        app = BenchPlacement.__new__(BenchPlacement)
        app.grasp_only = True
        app.ctrl = Bag(stage="preflight")
        app.log = Mock()
        app.target = object()
        app.moved = Mock(return_value=False)
        app.plate_seed = Mock(return_value=(0.0, 0.0))
        app.tools = Bag(choose=AsyncMock())
        plate = Support((350.0, 250.0), (200.0, 200.0), 30000)
        app.support_views = [plate, plate]
        for after in (None, (360.0, 250.0), (351.0, 250.0)):
            positions = iter([(350.0, 250.0), after])

            async def fixed(stage, positions=positions):
                app.start_pill = next(positions)
                return app.target

            app.fixed = fixed
            if after == (351.0, 250.0):
                self.assertTrue(await app.authorize_start(object()))
            else:
                with self.assertRaises(Unobserved):
                    await app.authorize_start(object())
        app.tools.choose.assert_not_awaited()

    async def test_idle_observations_spend_no_call_and_do_not_start_jobs(self):
        app = BenchPlacement.__new__(BenchPlacement)
        app.grasp_only = True
        app.ctrl = Bag(stage="preflight", act=AsyncMock())
        app.log = Mock()
        app.target = object()
        app.moved = Mock(return_value=False)
        app.plate_seed = Mock(return_value=(0.0, 0.0))
        app.tools = Bag(choose=AsyncMock())
        plate = Support((350.0, 250.0), (200.0, 200.0), 30000)
        app.support_views = [plate, plate]
        positions = iter([None, None, (350, 250), (365, 250), (351, 250), (350, 250)])

        async def observe(stage):
            app.start_pill = next(positions)
            return app.target

        app.fixed = observe
        refresh = AsyncMock()
        await wait_for_pill(
            lambda: app.authorize_start(object(), watch_plate=True), refresh, pause_s=0
        )
        self.assertEqual(refresh.await_count, 2)
        app.ctrl.act.assert_not_awaited()
        app.tools.choose.assert_not_awaited()

    def test_only_a_complete_autonomous_cycle_can_repeat(self):
        ok = {
            "outcome": "placed",
            "grasp_only": True,
            "reset_verified": True,
            "parked": True,
            "park_command": "cmd-1",
            "parked_joints_rad": [0.1] * 5,
            "return_kind": "low",
            "last_observed_mode": "disabled",
            "pick_verified": True,
            "release_verified": True,
            "landing_verified": True,
            "jobs": 13,
            "verified_jobs": 13,
            "secondary_assessments": 1,
            "reviews": 1,
            "runtime_models": [BENCH_MODEL],
            "observed_descent": "descent_observed",
            "contents_stable": True,
        }
        self.assertEqual(
            verified_return(ok, grasp_only=True),
            {"command": "cmd-1", "joints_rad": [0.1] * 5, "kind": "low"},
        )
        invalid = {
            "outcome": "unverified",
            "grasp_only": False,
            "reset_verified": False,
            "parked": False,
            "park_command": None,
            "parked_joints_rad": [],
            "return_kind": None,
            "last_observed_mode": "holding",
            "pick_verified": False,
            "release_verified": False,
            "landing_verified": False,
            "verified_jobs": 12,
            "secondary_assessments": 0,
            "reviews": 2,
            "runtime_models": ["unexpected"],
            "observed_descent": "uncertain",
            "contents_stable": False,
            "cancelled": True,
            "issue": "fault",
            "unknown_command": "unknown",
            "needs_operator_review": True,
            "retries": 1,
        }
        for name, value in invalid.items():
            with self.subTest(field=name):
                self.assertIsNone(verified_return(ok | {name: value}, grasp_only=True))

    async def test_idle_feedback_failure_propagates_without_another_attempt(self):
        ready = AsyncMock(return_value=False)
        refresh = AsyncMock(side_effect=FeedbackUnavailable("unverified hold"))
        with self.assertRaises(FeedbackUnavailable):
            await wait_for_pill(ready, refresh, pause_s=0)
        self.assertEqual(ready.await_count, 1)

    def placement(self, *, shift=0, angle=31.5, task="on_plate", stamp=2):
        args = json.dumps(
            {
                "axis_deg": 31.5,
                "candidate_index": 0,
                "scene_assessment": SCENE,
                "secondary_assessment": {
                    "purple_plate": "visible",
                    "burgundy_cup": "visible",
                    "task_pill": task,
                },
            }
        )
        client = FakeClient(response(model=BENCH_MODEL, output=[call(arguments=args)]))
        app = BenchPlacement.__new__(BenchPlacement)
        app.grasp_only = True
        app.log = MagicMock()
        app.tools = TaskTools(AstraLoop(BENCH_MODEL, client=client), app.log)
        app.tools.grasp_only = True
        app.tools.required_model = BENCH_MODEL
        image = np.zeros((240, 320, 3), np.uint8)

        async def acquire(stage, images):
            return {"secondary_camera": image, **images}, {
                "index": 1,
                "camera": "workspace",
                "captured_at_unix_ns": 1,
            }

        app.tools.acquire_views = acquire
        pill = ImageCandidate(
            (152, 121), 31.5, 55.0, 24.0, (125, 108, 179, 134), 1000, False, 1.0, 3
        )
        plate = replace(pill, center=(150, 120), bbox=(45, 20, 260, 230), width_px=190)
        app.inspect = Mock(
            side_effect=[
                (observed(pill), observed(plate)),
                (
                    observed(replace(pill, center=(152 + shift, 121), axis_deg=angle)),
                    observed(plate),
                ),
            ]
        )
        frame = Bag(images={"wrist": image}, stamp_ns=1)
        app.ctrl = Bag(
            stage="align_center",
            feedback=Bag(measured_joints=(0.0,) * 5),
            observe=AsyncMock(return_value=Bag(stamp_ns=stamp)),
            act=AsyncMock(),
        )
        app.camera = Bag(survey=True)
        app.station = Bag(
            align_center=Bag(q=(0.0,) * 5),
            choose=Mock(
                return_value=(Bag(roll=None, centered=Mark.measure(pill)), 0.0)
            ),
        )
        app.maps = Bag(wrist_at_align_center=None)
        app.pickup_delta = (0.0, 0.0)
        return app, frame, client

    async def test_grasp_is_the_only_call_and_needs_current_wrist_evidence(self):
        app, frame, client = self.placement()
        for name in ("survey_cup", "locate_pill"):
            await app.select(name, {})
        await app.locate(frame)
        for name in ("transfer_to_cup", "release_and_verify"):
            await app.select(name, {})
        app.ctrl.observe.assert_awaited_once_with("confirm_candidate")
        self.assertEqual(len(client.requests), 1)
        req = client.requests[0]
        self.assertEqual([t["name"] for t in req["tools"]], ["pick_and_verify", "stop"])
        self.assertNotIn("axis_deg", req["input"][0]["content"][0]["text"])
        self.assertFalse(app.tools.stopped)
        with self.assertRaises(Unobserved):
            await app.tools.choose("second", "pick_and_verify", {}, alternatives=())
        self.assertEqual(len(client.requests), 1)

    async def test_stale_or_contradictory_selection_stops(self):
        for changes in (
            {"shift": 9},
            {"stamp": 1},
            {"angle": 60.0},
            {"task": "in_cup"},
        ):
            app, frame, client = self.placement(**changes)
            with self.subTest(changes=changes), self.assertRaises(Unobserved):
                await app.locate(frame)
            self.assertTrue(app.tools.stopped)
            app.station.choose.assert_not_called()
            app.ctrl.act.assert_not_awaited()
            self.assertEqual(len(client.requests), 1)

    async def test_feedback_gap_cannot_resume_active_one_call_cycle(self):
        session = BenchSession.__new__(BenchSession)
        session.connection = object()
        session.app = Bag(grasp_only=True, review_feedback=AsyncMock())
        with self.assertRaises(FeedbackUnavailable):
            await session.review_feedback(
                "release", "before_submission", None, None, ["timeout"]
            )
        session.app.review_feedback.assert_not_awaited()
