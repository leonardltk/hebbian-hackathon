"""Offline checks of image registration, ordered task tools and the bench handoff."""

import asyncio
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Bag
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

from ..trials.vision import Unobserved
from .bench import BenchPlacement, contents_match
from .bench_images import Support
from .bench_io import Packet
from .bench_sdk import bench, match_session, reviewed_start
from .journal import Journal
from .motion import Goals
from .react import Choice
from .servo import CupMove, pickup_view
from .station import Pose, Registrations, Start
from .task_tools import TaskTools, silhouette


class HandoffTests(unittest.IsolatedAsyncioTestCase):
    async def test_rim_registration_never_requires_a_count_to_start_pickup(self):
        app = BenchPlacement.__new__(BenchPlacement)
        app.log = Mock()
        app.station = Bag(return_clear=object())
        app.pose = AsyncMock()
        view = Bag(stamp_ns=8)
        app.register_cup = AsyncMock(return_value=view)
        app.count = Mock(side_effect=AssertionError("No counting before pickup"))
        app.leave_survey = AsyncMock()
        await app.survey(object(), (0.0, 0.0))
        self.assertIs(app.survey_frame, view)
        app.count.assert_not_called()
        app.leave_survey.assert_awaited_once()

    async def test_empty_return_only_from_confirmed_pre_grasp_route(self):
        app = BenchPlacement.__new__(BenchPlacement)
        app.log = Mock(counts={"accepted": 3, "verified": 3, "wait_interrupted": 0})
        app.tools = Bag(stopped=False)
        q = (0.1, 0.2, 0.3, 0.4, 0.5)
        app.station = Bag(return_hover=Bag(q=q), return_clear=Bag(q=q))
        app.original_opening = 0.13
        app.ctrl = Bag(
            stage="survey_repeat",
            feedback=Bag(measured_joints=q, gripper_opening=0.13),
            reconcile=False,
            observe=AsyncMock(),
        )
        app.empty_route = [
            ("locate", None),
            ("survey_clear", None),
            ("survey_cup", None),
        ]
        app.in_flight = app.close_requested = False
        app.pose = AsyncMock()
        for key in ("in_flight", "close_requested"):
            setattr(app, key, True)
            self.assertFalse(await app.return_empty(Unobserved("unverified")))
            setattr(app, key, False)
        app.log.counts["verified"] = 2
        self.assertFalse(await app.return_empty(Unobserved("unfinished")))
        app.pose.assert_not_called()
        app.log.counts["verified"] = 3
        self.assertTrue(await app.return_empty(Unobserved("contents missing")))
        self.assertEqual(
            [call.args[0] for call in app.pose.await_args_list],
            ["return_clear", "return_hover"],
        )
        self.assertTrue(app.home_ready)

    def setUp(self):
        self.ident = Bag(
            robot_id="selected",
            arm="arm",
            serial="serial",
            wrist="wrist",
            wrist_id="camera",
        )
        self.station = Bag(key="station", identity=self.ident)
        self.start = Start(
            station_key="station",
            mode="disabled",
            command_id="c",
            q=(0, 0, 0, 0, 0),
            jaw=0.13,
            rest=None,
            revision=3,
        )

    def test_session_requires_verified_device_and_no_other_client(self):
        client = Bag(disconnected_unix_nano=None)
        arm = Bag(kind="arm", name="arm", adapter_serial="serial")
        camera = Bag(kind="camera", name="wrist", camera_id="camera")
        session = Bag(
            robot_id="selected",
            recording="session",
            devices=[arm, camera],
            clients=[client],
        )
        match_session(session, self.ident)
        for attr, value in (
            ("clients", [client, client]),
            ("devices", [arm]),
            ("robot_id", "other"),
            ("recording", None),
        ):
            other = Bag(**{**vars(session), attr: value})
            with self.subTest(attr=attr), self.assertRaises(Unobserved):
                match_session(other, self.ident)
        arm.adapter_serial = "not-the-station"
        with self.assertRaises(Unobserved):
            match_session(session, self.ident)

    def test_start_bound_to_revision_last_command_and_pose(self):
        state = Bag(
            mode=Bag(value="disabled"),
            last_command=Bag(command_id="c"),
            measured_joints=[0] * 5,
            gripper_opening=0.13,
            rest_pose=None,
            revision=3,
        )
        self.assertTrue(self.start.matches(self.station, state))
        for attr, bad in (
            ("revision", 4),
            ("measured_joints", [0, 0, 0, 0, 1]),
            ("last_command", Bag(command_id="other")),
            ("gripper_opening", 0.5),
        ):
            self.assertFalse(
                self.start.matches(self.station, Bag(**{**vars(state), attr: bad}))
            )

    def test_rehearsal_requires_verified_normal_return_for_nonstandard_rest(self):
        self.station.locate = Pose(
            q=(0, 0, 0, 0, 0), speed=0.25, held_tool_m=(0.2, 0.1, 0.05)
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = {
                "station_key": "station",
                "observed_start": self.start.model_dump(),
                "actions": [
                    {
                        "stage": "locate",
                        "action": self.station.locate.action().model_dump(mode="json"),
                    }
                ],
            }
            (root / "plan.json").write_text(json.dumps(plan))
            report = {
                "mode": "empty_arm_rehearsal",
                "outcome": "completed",
                "verified_jobs": 1,
                "matched_samples": 120,
            }
            (root / "result.json").write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                reviewed_start(root, self.station)
            report["normal_return"] = True
            (root / "result.json").write_text(json.dumps(report))
            self.assertEqual(reviewed_start(root, self.station), self.start)

    async def test_no_camera_or_transport_without_selection_and_supervision(self):
        with patch("throw_lab.placement.bench_sdk.ExternalCamera") as camera:
            for robot, supervised in (("other", True), ("selected", False)):
                with self.assertRaises(ValueError):
                    await bench(
                        self.station,
                        Path("not-created"),
                        robot=robot,
                        supervised=supervised,
                        selector="usb",
                        helper=None,
                        execute=True,
                    )
            camera.assert_not_called()

    async def test_usb_exposure_must_advance_on_same_device(self):
        previous = Packet(5, "fixed", 10, 11, 15, b"x")
        for changes in (
            {},
            {"index": 5},
            {"pts_ns": 10},
            {"device": "swapped"},
            {"host_ns": 8},
        ):
            fields = {
                "index": 6,
                "device": "fixed",
                "pts_ns": 20,
                "host_ns": 21,
                "unix_ns": 26,
                "bytes": 1,
            }
            fields.update(changes)
            stream = asyncio.StreamReader()
            stream.feed_data(json.dumps(fields).encode() + b"\nx")
            stream.feed_eof()
            if changes:
                with self.assertRaises(Unobserved):
                    await Packet.read(stream, previous)
            else:
                self.assertEqual((await Packet.read(stream, previous)).index, 6)


class VisualFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.goals = Goals()
        self.view = Pose(
            q=(-0.46, 0.126, -0.55, 1.24, -1.42),
            speed=0.23,
            held_tool_m=(0.314, 0.142, 0.154),
        )
        self.approach = Pose(
            q=(-0.421, -0.024, 0.040, 1.554, -1.38),
            speed=0.25,
            held_tool_m=(0.211, 0.076, 0.061),
        )

    def test_near_and_far_cup_consistent_with_measured_fk(self):
        for turn, reach in ((0.05, -0.060), (-0.055, 0.032), (0, 0)):
            change = CupMove(turn, reach)
            proposed = change.goal(self.goals, self.view, survey=True)
            verified = CupMove.from_survey(
                self.goals, self.view, proposed.q, self.view.q
            )
            self.assertAlmostEqual(verified.turn_rad, turn, places=6)
            self.assertAlmostEqual(verified.reach_m, reach, places=6)
            self.assertAlmostEqual(
                self.goals.position(proposed.q)[2],
                self.goals.position(self.view.q)[2],
                places=6,
            )

    def test_no_goal_from_weak_estimate_after_a_move(self):
        reg = Registrations(
            station_key="test", survey_m_per_px=((0.0003, 0), (0, -0.0004))
        )
        app = object.__new__(BenchPlacement)
        app.station = Bag(plate_px=(100, 100), rim=Bag(center_px=(200, 200)))
        app.maps, app.camera, app.log, app.ctrl, app.fix = (
            reg,
            Bag(survey=True),
            Mock(),
            Bag(stage="survey"),
            None,
        )
        shifted = Bag(center_px=(300, 150))
        np.testing.assert_allclose(app.survey_seed(shifted), (0.030, 0.020))
        np.testing.assert_allclose(app.plate_seed((140, 220)), (0.012, -0.048))
        with self.assertRaises(Unobserved):
            app.offset(shifted)
        app.fix = Bag(rim_px=shifted.center_px)
        self.assertEqual(app.offset(shifted), (0, 0))
        with self.assertRaises(Unobserved):
            app.offset(Bag(center_px=(320, 165)))

    def test_shifted_plate_retargets_without_changing_height(self):
        for delta in [(0.0, 0.0), (0.014, 0.089), (-0.020, 0.023)]:
            result = pickup_view(self.goals, self.approach, delta)
            self.assertAlmostEqual(
                self.goals.position(result.q)[2],
                self.goals.position(self.approach.q)[2],
                places=6,
            )
            self.assertAlmostEqual(result.q[4], self.approach.q[4])
        close = self.approach.model_copy(
            update={
                "held_tool_m": (0.212, 0.078, 0.019),
                "q": (-0.432, 0.039, 0.31, 1.222, -1.42),
            }
        )
        new = pickup_view(self.goals, close, (0.015, 0.075))
        np.testing.assert_allclose(
            np.subtract(self.goals.position(new.q), self.goals.position(close.q)),
            (0.015, 0.075, 0.0),
            atol=1e-6,
        )
        self.assertAlmostEqual(sum(new.q[1:4]), sum(close.q[1:4]), places=6)

    def test_occluded_plate_is_only_a_search_hint(self):
        visible = Support((1152, 422), (156, 80), 8464)
        self.assertTrue(visible.fragment())
        self.assertFalse(visible.on_table(visible.center_px))
        self.assertFalse(Support((0, 0), (10, 20), 400).fragment())

    def test_empty_cup_before_and_stable_contents_after(self):
        def count(*points):
            return Bag(
                status="observed",
                count=len(points),
                candidates=[Bag(center=p) for p in points],
                interior=Bag(center=(150, 120), radius_px=96),
            )

        self.assertTrue(contents_match(count(), count()))
        self.assertTrue(
            contents_match(count((110, 130), (140, 100)), count((141, 99), (110, 131)))
        )
        self.assertFalse(contents_match(count(), count((130, 140))))
        self.assertFalse(contents_match(count((121, 115)), count((129, 120))))

    def test_only_segmented_pixels_leave_the_camera(self):
        rng = np.random.default_rng(8)
        frame = rng.integers(0, 256, size=(240, 320, 3), dtype=np.uint8)
        data = silhouette(frame, [Bag(bbox=(130, 110, 165, 175))])
        self.assertLessEqual(
            set(map(tuple, data.reshape(-1, 3))),
            {(235, 235, 235), (150, 80, 160), (70, 32, 16)},
        )


class TaskTests(unittest.IsolatedAsyncioTestCase):
    async def test_action_is_bound_to_current_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Journal(Path(tmp) / "test")
            driver = Bag(
                choose=AsyncMock(
                    return_value=Choice("release_and_verify", "fake", "r", "c")
                )
            )
            tools = TaskTools(driver, log, replay=False)
            with self.assertRaises(Unobserved):
                await tools.choose("locate", "locate_pill", {"visible": False})
            self.assertEqual(log.counts["accepted"], 0)
            self.assertTrue(math.isfinite(log.seconds["inference"]))
            self.assertFalse(tools.history)
