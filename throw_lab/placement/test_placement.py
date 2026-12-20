"""No equipment, renderer, credentials or server required."""

import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np
from hebbian_rua.client.contract.server_api import (
    ArmMode,
    ControllerKind,
    JobGripper,
    JobJointsGoal,
    JobMove,
    JobWaypoint,
)

from ..trials.jobs import split_stops
from ..trials.vision import Camera, Unobserved
from .audit import check_cycles
from .decisions import Correction, Outcome, Sample, SimpleDecisions
from .hardware import FixedRig, FixedView
from .journal import Journal
from .loop import calibration
from .motion import Mount
from .perception import Perception, groups, project, triangulate
from .sensors import Frame, TaskGeometry


class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.rules = SimpleDecisions(TaskGeometry())
        self.target = (0.355, 0.078)
        self.inside = [
            Sample(t, (*self.target, 0.011), self.target)
            for t in (0, 80_000_000, 160_000_000)
        ]

    def test_grasp_needs_a_lift_and_proximity(self):
        self.assertFalse(
            self.rules.retained((0.225, 0.02, 0.018), (0.225, 0.02, 0.018))
        )
        self.assertFalse(self.rules.retained((0.225, 0.02, 0.06), (0.3, 0.02, 0.06)))
        self.assertTrue(
            self.rules.retained((0.225, 0.02, 0.055), (0.226, 0.021, 0.056))
        )
        self.assertFalse(
            self.rules.retained((math.nan, 0.02, 0.055), (0.226, 0.021, 0.056))
        )

    def test_heading_wrap_and_stable_pose(self):
        self.assertTrue(self.rules.same_axis(174.0, 3.0))
        self.assertFalse(self.rules.same_axis(174.0, 82.0))
        self.assertTrue(self.rules.pose((0.0,) * 5, (0.02,) * 5))
        self.assertFalse(self.rules.pose((0.0,) * 5, (0.10,) * 5))
        self.assertFalse(self.rules.pose((0.0,) * 4, (0.0,) * 5))
        self.assertFalse(self.rules.jaw_opened(0.4, 0.08))

    def test_containment_needs_spacing_and_settling(self):
        self.assertEqual(self.rules.landing(self.inside, self.target), Outcome.PLACED)
        for samples in [
            self.inside[:2],
            [self.inside[0], self.inside[0], self.inside[2]],
            [*self.inside[:2], Sample(160_000_000, (0.365, 0.078, 0.011), self.target)],
        ]:
            self.assertEqual(self.rules.landing(samples, self.target), Outcome.UNKNOWN)

    def test_no_learning_from_motion_or_missing_track(self):
        self.assertEqual(self.rules.landing(self.inside, (0.22, 0.1)), Outcome.MOVED)
        c = Correction("a", (0.002, -0.004))
        for outcome in Outcome:
            if outcome != Outcome.MISSED:
                self.assertIs(c.learn(outcome, (0.03, 0.04)), c)
        self.assertIs(c.learn(Outcome.MISSED, None), c)
        with self.assertRaises(ValueError):
            Correction("a", (math.nan, 0.005))

    def test_descent_with_signed_error_and_relocation(self):
        track = [
            Sample(t, (0.367, 0.056, z), self.target)
            for t, z in [(1, 0.11), (20_000_001, 0.08)]
        ]
        delta = self.rules.crossing_error(track, self.target)
        np.testing.assert_allclose(delta, [0.012, -0.022])
        correction = Correction("a").learn(Outcome.MISSED, delta)
        np.testing.assert_allclose(correction.apply((0.34, -0.06)), [0.334, -0.049])
        for bad in (
            list(reversed(track)),
            [track[0], Sample(100_000_000, track[1].pill, self.target)],
            [track[0], Sample(12_000_000, track[1].pill, (0.4, 0.1))],
        ):
            self.assertIsNone(self.rules.crossing_error(bad, self.target))

    def test_rim_uncertainty_and_observed_miss(self):
        for distance, expected in [
            (0.03162, Outcome.UNKNOWN),
            (0.039, Outcome.UNKNOWN),
            (0.08, Outcome.MISSED),
        ]:
            p = (self.target[0] + distance, self.target[1], 0.009)
            rows = [Sample(s.stamp_ns, p, self.target) for s in self.inside]
            self.assertEqual(self.rules.landing(rows, self.target), expected)


def camera(x):
    return Camera(
        40,
        30,
        35.0,
        35.0,
        20.0,
        15.0,
        (x, 0.0, 1.0),
        (1.0, 0.0, 0.0),
        (0.0, -1.0, 0.0),
        (0.0, 0.0, -1.0),
    )


class CalibrationTests(unittest.TestCase):
    def test_separate_tip_requires_a_unique_main_component_and_support_prior(self):
        # Two gripper-occluded patches and a clearly separate table distractor.
        cams = {
            name: Camera(
                800,
                300,
                1000,
                1000,
                400,
                150,
                (x, 0, 1),
                (1, 0, 0),
                (0, -1, 0),
                (0, 0, -1),
            )
            for name, x in (("overhead", 0), ("left", -0.2), ("right", 0.2))
        }
        see = Perception(cams, TaskGeometry())
        see.off_support = ((0.08, 0, 0),)

        def patch_at(x, count):
            return (
                np.array([(x + i % 5, i // 5 - 2) for i in range(count)], dtype=float)
                + 0.5
            )

        def measured(*parts, near=None):
            def segments(name, feature):
                return np.vstack(parts) + project(cams[name], (0, 0, 0))

            frame = Frame(1, {name: name for name in cams})
            with patch("throw_lab.placement.perception.pixels", side_effect=segments):
                return see.spatial(frame, near=near)

        body, tip, other = patch_at(-8, 25), patch_at(8, 7), patch_at(78, 25)
        main = measured(body, tip, other)
        recovered = measured(body, tip, other, near=(0, 0, 0))
        expected = np.vstack([body, tip]).mean(0)[0] / 1000
        self.assertAlmostEqual(recovered[0], expected)
        self.assertGreater(recovered[0], main[0])
        self.assertAlmostEqual(
            measured(body, patch_at(18, 7), other, near=(0, 0, 0))[0], main[0]
        )
        with self.assertRaises(Unobserved):
            measured(tip, other, near=(0, 0, 0))
        with self.assertRaises(Unobserved):
            measured(body, patch_at(10, 25), other, near=(0, 0, 0))

    def test_recover_a_point_from_rays_in_metres(self):
        cameras = [camera(x) for x in (-0.30, 0.30)]
        point = (0.022, 0.032, 0.16)
        rays = []
        for cam in cameras:
            uv = project(cam, point)
            np.testing.assert_allclose(cam.plane(uv, 0.16), point[:2])
            ray = cam.rays(uv)
            rays.append((cam.origin, ray / np.linalg.norm(ray)))
        xyz, residual = triangulate(rays)
        np.testing.assert_allclose(xyz, point)
        self.assertLess(residual, 1e-10)
        with self.assertRaises(Unobserved):
            triangulate([rays[0], rays[0]])

    def test_reject_bad_dimensions_or_incomplete_views(self):
        with self.assertRaises(ValueError):
            TaskGeometry(half_length=0.060)
        with self.assertRaises(ValueError):
            Perception({"overhead": camera(0)}, TaskGeometry())
        old = Frame(123, {"overhead": np.zeros((30, 40, 3), np.uint8)})
        for rig, after in [({"overhead": camera(0)}, 123), ({"side": camera(0)}, 100)]:
            with self.assertRaises(Unobserved):
                old.check(rig, after)

    def test_separate_candidates_without_label_order(self):
        block = np.indices((6, 6)).reshape(2, -1).T
        result = groups(np.vstack([block + 24, block + 5]) + 0.5)
        self.assertEqual(len(result), 2)
        np.testing.assert_allclose(result[0].mean(0), [8, 8])


class CameraTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.views = {
            name: FixedView(
                f"cam_{name}", camera(x), lambda raw: np.zeros((30, 40, 3), np.uint8)
            )
            for name, x in (("overhead", 0), ("left", -0.3), ("right", 0.3))
        }
        self.client = SimpleNamespace(capture_observation=AsyncMock())
        self.rig = FixedRig(
            self.client,
            "arm",
            self.views,
            TaskGeometry(),
            calibration_id="bench-a",
            max_skew_ns=10,
        )

    def answer(self, stamps):
        s = SimpleNamespace(
            arm="arm",
            mode=ArmMode.holding,
            controller=ControllerKind.ik,
            active_command=None,
            active_trip=None,
            fault=None,
            interlocks=[],
            recovery_issue=None,
            measured_joints=[0.1] * 5,
            gripper_opening=0.1,
            sampled_unix_nano=SimpleNamespace(root="300"),
        )
        cams = {
            v.camera_name: SimpleNamespace(
                captured_at_unix_ns=stamp, jpeg_base64="AA=="
            )
            for v, stamp in zip(self.views.values(), stamps)
        }
        return SimpleNamespace(
            root=SimpleNamespace(
                status="observation_captured",
                state=SimpleNamespace(arms=[s]),
                cameras=cams,
            )
        )

    async def test_select_every_camera_and_wait_for_fresh_frames(self):
        self.client.capture_observation.side_effect = [
            self.answer(["99", "100", "100"]),
            self.answer(["202", "205", "207"]),
        ]
        f = await self.rig.capture(100)
        self.assertEqual(f.stamp_ns, 202)
        self.assertEqual(self.client.capture_observation.await_count, 2)
        self.assertEqual(
            {k.root for k in self.rig.selection.required_cameras},
            set(self.rig.required_cameras),
        )
        self.assertEqual(self.rig.selection.optional_cameras, [])

    async def test_missing_wrong_or_unsynchronized_camera(self):
        for stamps in [["201", "202", None], ["500", "201", "205"], ["205", "204"]]:
            self.client.capture_observation.return_value = self.answer(stamps)
            with self.assertRaises(Unobserved):
                await self.rig.capture(100)

    def test_calibration_identity_guards_correction(self):
        mount = Mount((0.0, 1.5), 0.17, 0.032, 0.36, (0.75, -0.5, 0.3, 1.0, 0.0))
        first = calibration(self.rig, mount, "arm")[0]
        self.assertNotEqual(first, calibration(self.rig, mount, "other")[0])
        self.rig.calibration_id = "bench-b"
        self.assertNotEqual(first, calibration(self.rig, mount, "arm")[0])
        self.assertEqual(list(self.rig.finish()), [])


class PlanningTests(unittest.TestCase):
    @staticmethod
    def goal(k):
        return JobJointsGoal(joints=[0.1 * k] * 5)

    def setUp(self):
        self.move = JobMove(
            goal=self.goal(5),
            max_joint_speed=0.35,
            gripper_opening=0.12,
            at_seconds=5.0,
            waypoints=[
                JobWaypoint(
                    at=self.goal(k),
                    at_seconds=float(k),
                    gripper_opening=0.24 if k == 2 else None,
                )
                for k in range(1, 5)
            ],
        )

    def test_split_and_rebase_only_required_waypoints(self):
        first, grip, second, third = split_stops(self.move, [1, 3])
        self.assertEqual(
            [s.goal for s in (first, second, third)],
            [self.goal(2), self.goal(4), self.goal(5)],
        )
        self.assertEqual(
            [s.at_seconds for s in (first, second, third)], [2.0, 2.0, 1.0]
        )
        self.assertEqual([p.at_seconds for p in second.waypoints], [1.0])
        self.assertEqual(second.waypoints[0].at, self.goal(3))
        self.assertIsInstance(grip, JobGripper)
        self.assertEqual(grip.gripper_opening, 0.24)
        self.assertEqual(first.gripper_opening, 0.12)
        self.assertIsNone(second.gripper_opening)
        self.assertIsNone(third.gripper_opening)
        self.assertEqual(self.move.waypoints[1].gripper_opening, 0.24)

    def test_reject_wrong_indices_and_incomplete_timing(self):
        for indices in ([], [-1], [4], [2, 0], [1, 1], [True]):
            with self.assertRaises(ValueError):
                split_stops(self.move, indices)
        with self.assertRaises(ValueError):
            split_stops(self.move.model_copy(update={"at_seconds": None}), [0])

    def test_trace_order_and_single_run_directory(self):
        cycles = [(7 + i, i, [float(i)] * 5, [float(i + 1)] * 5) for i in range(3)]
        samples = np.array(
            [(i * 0.02, *row[2], *row[3]) for i, row in enumerate(cycles)]
        )
        self.assertEqual(check_cycles(samples, cycles), 7)
        with self.assertRaises(ValueError):
            check_cycles(samples, [cycles[0], cycles[2], cycles[1]])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "attempt"
            writer = Journal(path)
            writer.event("lift", "accepted", job_id="abc")
            with self.assertRaises(FileExistsError):
                Journal(path)
            self.assertEqual(
                json.loads((path / "events.jsonl").read_text())["job_id"], "abc"
            )
