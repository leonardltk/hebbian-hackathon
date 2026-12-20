"""Hypothetical dimensions and joint limits only. No hardware or room assets."""

import unittest
from copy import copy
from dataclasses import replace
from math import pi, radians

try:
    from lab import geometry as geo
    from lab.clearance import Cup
    from lab.plan import Jaws, Scene, build_plan
except ModuleNotFoundError as exc:
    if exc.name != "numpy":
        raise
    raise unittest.SkipTest("Install cup_tracker/requirements.txt") from exc

import numpy as np

SCENE = Scene(
    table_z=0.0,
    lid_xy=(0.17, 0.02),
    lid_outer_radius=0.030,
    lid_inner_radius=0.027,
    lid_surface_height=0.006,
    lid_rim_height=0.010,
    prop_xy=(0.17, 0.02),
    prop_major=0.025,
    prop_minor=0.013,
    prop_height=0.013,
    prop_yaw=pi / 2,
    cup=Cup((0.30, 0), 0.042, 0.094),
    cup_inner_radius=0.038,
    margin=0.001,
)
JAWS = Jaws(closed_rad=0, open_rad=1.5, contact_rad=0.036, pregrasp_rad=0.136)
START = [-0.152, -0.575, 0.605, 1.54, -0.103]
LIMITS = [(-1.8, 1.8)] * 5


def build(scene=SCENE, jaws=JAWS, limits=LIMITS, height=0.130, pitch=pi / 3):
    return build_plan(
        scene,
        jaws,
        START,
        0.2,
        limits,
        test_lift=0.008,
        transport_height=height,
        transport_pitch=pitch,
    )


@unittest.skipUnless(geo.URDF.exists(), "Requires locally installed RUA SO-101 assets")
class TabletopPlan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.preview = build()

    def test_contact_reference_and_clearance(self):
        plan = self.preview
        steps = {s.stage: s for s in plan.steps}
        self.assertEqual(
            list(steps),
            [
                "pregrasp",
                "approach",
                "descend",
                "align",
                "close",
                "test_lift",
                "lift",
                "transfer",
                "release",
            ],
        )
        target = [*SCENE.prop_xy, SCENE.pick_z]
        for stage in ("descend", "close"):
            step = steps[stage]
            np.testing.assert_allclose(
                geo.jaw_center(step.q, step.jaw_rad), target, atol=1e-7
            )
        self.assertEqual(steps["close"].q, steps["align"].q)
        self.assertEqual(steps["release"].q, steps["transfer"].q)
        self.assertGreater(
            abs(geo.jaw_center(steps["align"].q, JAWS.pregrasp_rad)[0] - target[0]),
            0.004,
        )
        self.assertAlmostEqual(steps["close"].tool_z, 0.011761, delta=1e-5)
        self.assertAlmostEqual(
            min(s.min_table_clearance for s in plan.steps), 0.008669, delta=1e-5
        )
        previous = plan.start
        for step in plan.steps:
            self.assertLessEqual(
                np.max(abs(np.subtract(step.q, previous.q))), radians(8)
            )
            self.assertTrue(previous.q == step.q or previous.jaw_rad == step.jaw_rad)
            self.assertAlmostEqual(
                geo.jaw_angle(
                    step.opening, closed_rad=JAWS.closed_rad, open_rad=JAWS.open_rad
                ),
                step.jaw_rad,
            )
            previous = step
        np.testing.assert_allclose(
            geo.jaw_center(steps["transfer"].q, JAWS.contact_rad),
            [*SCENE.cup.xy, 0.130],
            atol=1e-7,
        )
        self.assertAlmostEqual(
            geo.frames(steps["transfer"].q)[geo.TOOL][2, 2], -np.sin(pi / 3)
        )

    def test_one_step_feedback_and_retention_gates(self):
        plan = copy(self.preview)
        previous = plan.start
        for expected in plan.steps:
            state = (previous.q, previous.jaw_rad)
            with self.assertRaises(ValueError):
                plan.next_step(*state, pose_verified=False)
            with self.assertRaises(ValueError):
                plan.next_step(previous.q, previous.jaw_rad + 0.02, pose_verified=True)
            if expected.stage in ("test_lift", "lift", "transfer", "release"):
                with self.assertRaisesRegex(ValueError, "closure"):
                    plan.next_step(*state, pose_verified=True)
                if expected.stage != "test_lift":
                    with self.assertRaisesRegex(ValueError, "lifted"):
                        plan.next_step(
                            *state, pose_verified=True, closure_verified=True
                        )
            previous = plan.next_step(
                *state, pose_verified=True, closure_verified=True, lift_verified=True
            )
            self.assertEqual(previous, expected)
        with self.assertRaisesRegex(ValueError, "empty gripper"):
            plan.next_step(previous.q, previous.jaw_rad, pose_verified=True)
        self.assertIsNone(
            plan.next_step(
                previous.q, previous.jaw_rad, pose_verified=True, drop_verified=True
            )
        )

    def test_off_target_feedback_never_combines_grip_and_arm_motion(self):
        plan = copy(self.preview)
        q = np.array(START)
        q[3] += 0.008
        with self.assertRaisesRegex(ValueError, "fingertips"):
            plan.next_step(q, 0.2, pose_verified=True)
        q[3] -= 0.0079
        grip = plan.next_step(q, 0.2, pose_verified=True)
        self.assertTrue(grip.jaw_only)
        np.testing.assert_array_equal(grip.q, q)
        angle = grip.jaw_rad + 0.0001
        arm = plan.next_step(q, angle, pose_verified=True)
        self.assertFalse(arm.jaw_only)
        self.assertEqual(arm.jaw_rad, angle)

    def test_narrow_lid_thin_prop_or_wide_finger_sweep(self):
        with self.assertRaisesRegex(ValueError, "lid rim"):
            build(replace(SCENE, lid_inner_radius=0.020))
        with self.assertRaisesRegex(ValueError, "lid rim"):
            build(jaws=replace(JAWS, pregrasp_rad=0.24))
        with self.assertRaisesRegex(ValueError, "lid surface"):
            build(replace(SCENE, prop_height=0.008))
        with self.assertRaisesRegex(ValueError, "displace"):
            build(jaws=replace(JAWS, pregrasp_rad=0.08))

    def test_reject_insufficient_carry_and_release_clearance(self):
        with self.assertRaisesRegex(ValueError, "transport clearance"):
            build(height=0.1)
        with self.assertRaisesRegex(ValueError, "outside the cup"):
            build(replace(SCENE, cup_inner_radius=0.018))
        with self.assertRaisesRegex(ValueError, "No solution"):
            build(pitch=pi / 2)

    def test_refuse_invalid_measurements_and_limits(self):
        for scene in (
            replace(SCENE, prop_xy=(0.17, float("nan"))),
            replace(SCENE, lid_surface_height=0.016),
            replace(SCENE, prop_minor=0.008),
            replace(SCENE, cup=Cup((0.18, 0), 0.042, 0.10)),
        ):
            with self.assertRaises(ValueError):
                build(scene)
        with self.assertRaises(ValueError):
            build(jaws=replace(JAWS, closed_rad=0.04))
        with self.assertRaises(ValueError):
            build(limits=[(-0.1, 0.1)] * 5)
