"""Kinematic round trips only. A solved target is not a motion plan."""

import unittest
from math import atan2, cos, pi, sin

try:
    from lab import geometry as geo
    from lab.ik import solve
except ModuleNotFoundError as exc:
    if exc.name != "numpy":
        raise
    raise unittest.SkipTest("Install cup_tracker/requirements.txt for IK") from exc

import numpy as np

# Fixture only. The solver requires each caller to supply the actual limits.
LIMITS = [(-1.92, 1.92), (-1.74, 1.74), (-1.69, 1.69), (-1.658, 1.658), (-2.74, 2.84)]
SEED = [0, -0.8, 1, 1.2, -1.4]
LOW = [0.20, 0, 0.005]
HIGH = [0.245, 0.062, 0.145]


@unittest.skipUnless(geo.URDF.exists(), "Requires locally installed RUA SO-101 assets")
class GraspIK(unittest.TestCase):
    def test_contact_midpoint_is_independent_of_actual_pregrasp_opening(self):
        q = solve(LOW, SEED, LIMITS, contact_rad=0.05, jaw_yaw=pi / 2)
        np.testing.assert_allclose(geo.jaw_center(q, 0.05), LOW, atol=1e-8)
        self.assertGreater(np.linalg.norm(geo.jaw_center(q, 0.3) - LOW), 0.009)
        tool = geo.frames(q)[geo.TOOL]
        np.testing.assert_allclose(tool[:3, 2], [0, 0, -1], atol=2e-5)
        np.testing.assert_allclose(tool[:3, 0], [0, 1, 0], atol=2e-5)

    def test_jaw_yaw_is_directed_and_never_silently_flips_pads(self):
        with self.assertRaises(ValueError):
            solve(LOW, SEED, LIMITS, contact_rad=0.05, jaw_yaw=0)
        q = solve(LOW, SEED, LIMITS, contact_rad=0.05, jaw_yaw=pi)
        self.assertAlmostEqual(geo.frames(q)[geo.TOOL][0, 0], -1)

    def test_tilting_enables_a_higher_lift(self):
        with self.assertRaises(ValueError):
            solve(HIGH, SEED, LIMITS, contact_rad=0.05, jaw_yaw=pi / 2)
        q = solve(HIGH, SEED, LIMITS, contact_rad=0.05, pitch=pi / 3, jaw_yaw=pi / 2)
        np.testing.assert_allclose(geo.jaw_center(q, 0.05), HIGH, atol=1e-8)
        tool = geo.frames(q)[geo.TOOL]
        self.assertAlmostEqual(atan2(tool[1, 0], tool[0, 0]), pi / 2)
        self.assertAlmostEqual(tool[2, 2], -sin(pi / 3))

    def test_frozen_roll_and_live_limits(self):
        q = solve(LOW, SEED, LIMITS, contact_rad=0)
        self.assertAlmostEqual(q[4], SEED[4])
        q = solve(LOW, SEED, LIMITS, contact_rad=0, q4=-0.9)
        self.assertAlmostEqual(q[4], -0.9)
        for angle, (lower, upper) in zip(q, LIMITS, strict=True):
            self.assertTrue(lower <= angle <= upper)
        restricted = LIMITS.copy()
        restricted[3] = (-0.1, 0.1)
        with self.assertRaises(ValueError):
            solve(LOW, SEED, restricted, contact_rad=0, q4=-0.9)

    def test_nearest_elbow_branch(self):
        seed = [0.14, 1, -1.5, 1.2, -1.5]
        alt = [0, 0.4, -0.8, 1.25, -1.5]
        target = geo.jaw_center(seed, 0.03)
        a = solve(target, seed, LIMITS, contact_rad=0.03, pitch=0.7)
        b = solve(target, alt, LIMITS, contact_rad=0.03, pitch=0.7)
        self.assertGreater(abs(a[2] - b[2]), 0.4)
        for q in (a, b):
            np.testing.assert_allclose(geo.jaw_center(q, 0.03), target, atol=1e-8)

    def test_fk_round_trips_with_mixed_pan_and_pitch(self):
        for seed in ([0.45, -0.5, 0.72, 1.1, -0.75], [-0.8, 0.25, -0.1, 0.6, 1.7]):
            t = geo.frames(seed)[geo.TOOL]
            heading = cos(seed[0]) * t[0, 2] - sin(seed[0]) * t[1, 2]
            q = solve(
                geo.jaw_center(seed, 0.2),
                seed,
                LIMITS,
                contact_rad=0.2,
                pitch=atan2(-t[2, 2], heading),
                jaw_yaw=atan2(t[1, 0], t[0, 0]),
            )
            np.testing.assert_allclose(q, seed, atol=1e-8)

    def test_bad_inputs_and_unreachable_pose_fail(self):
        for kw in (
            {"q4": 4},
            {"jaw_yaw": 1, "q4": 0},
            {"pitch": -0.1},
            {"jaw_yaw": 0, "pitch": 0},
            {"jaw_yaw": float("nan")},
        ):
            with self.assertRaises(ValueError):
                solve(LOW, SEED, LIMITS, contact_rad=0, **kw)
        for limits in (None, LIMITS[:4], [(0, 0)] * 5, [(0, float("inf"))] * 5):
            with self.assertRaises(ValueError):
                solve(LOW, SEED, limits, contact_rad=0)
        with self.assertRaises(ValueError):
            solve([1, 0, 0.2], SEED, LIMITS, contact_rad=0)
        with self.assertRaises(ValueError):
            solve(LOW, SEED, LIMITS, contact_rad=14.3)
