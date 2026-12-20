"""Physics and application contract checks for the independent aiming policy."""

import json
import math
import unittest
from dataclasses import asdict

from .ballistic import (
    CLEARANCE_HEIGHT,
    GRAVITY,
    BallisticAim,
    descending_flight,
    required_velocity,
)


class FlightTests(unittest.TestCase):
    def test_backward_solution_matches_descending_crossing(self):
        position = (0.31, -0.08, 0.36)
        target = (0.38, 0.03)
        seconds = 0.24
        velocity = required_velocity(position, target, seconds)
        actual_time, actual_xy = descending_flight(position, velocity)
        self.assertAlmostEqual(actual_time, seconds)
        for actual, expected in zip(actual_xy, target):
            self.assertAlmostEqual(actual, expected)
        self.assertLess(velocity[2] - GRAVITY * seconds, 0)
        self.assertAlmostEqual(
            position[2] + velocity[2] * seconds - GRAVITY * seconds**2 / 2,
            CLEARANCE_HEIGHT,
        )

    def test_rejects_invalid_flight(self):
        for seconds in (0, -1, float("nan")):
            with self.assertRaises(ValueError):
                required_velocity((0, 0, 0.3), (0, 0), seconds)
        with self.assertRaises(ValueError):
            descending_flight((0, 0, 0), (0, 0, 0))
        with self.assertRaises(ValueError):
            descending_flight((0, 0, 0.3), (float("nan"), 0, 0))

    def test_no_future_ascending_solution(self):
        with self.assertRaises(ValueError):
            required_velocity((0, 0, 0.01), (0, 0), 0.01)


class PolicyTests(unittest.TestCase):
    def test_job_is_continuous_and_serializable(self):
        swing = BallisticAim((0.0388353, 0)).plan((0.36, 0.08))
        self.assertTrue(swing.staged)
        self.assertEqual(swing.open_angle, 0.36)
        self.assertGreater(swing.start[0], swing.joints()[0])
        self.assertGreater(swing.joints()[0], swing.joints(-0.8)[0])
        move = swing.move()
        self.assertEqual(len(move.waypoints), 1)
        self.assertEqual(move.max_joint_speed, 0.9)
        self.assertAlmostEqual(move.waypoints[0].gripper_opening, 0.24)
        json.dumps(asdict(swing), allow_nan=False)
        json.dumps(swing.job("arm").model_dump(mode="json"), allow_nan=False)

    def test_rotation_and_translation(self):
        pivot = (0.0388353, 0.01)
        aim = BallisticAim(pivot)
        first = aim.plan((pivot[0] + 0.35, pivot[1]))
        second = aim.plan((pivot[0], pivot[1] + 0.35))
        self.assertAlmostEqual(first.pan - second.pan, math.pi / 2)
        shifted = BallisticAim((pivot[0] + 0.1, pivot[1] - 0.2)).plan(
            (pivot[0] + 0.45, pivot[1] - 0.2)
        )
        self.assertAlmostEqual(first.pan, shifted.pan)
        self.assertAlmostEqual(first.wrist, shifted.wrist)

    def test_invalid_target(self):
        for point in ((0, 0), (float("nan"), 0.3), (float("inf"), 0.3)):
            with self.assertRaises(ValueError):
                BallisticAim((0, 0)).plan(point)


if __name__ == "__main__":
    unittest.main()
