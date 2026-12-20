"""Independent checks of the first-throw evaluation criteria."""

import unittest

from ..physics import make_model
from .first_cases import freeze
from .first_review import stationary, summary
from .first_throw import flight_metrics


class FirstThrowTests(unittest.TestCase):
    def test_thresholds(self):
        def genuine(gap, error):
            return flight_metrics((0, 0), (gap, 0, 0.2), (error, 0))["genuine"]

        self.assertFalse(genuine(0.058, 0))
        self.assertFalse(genuine(0.060, 0.051))
        self.assertFalse(genuine(0.070, 0.08))
        self.assertTrue(genuine(0.060, 0.049))

    def test_stationary_controls(self):
        model = make_model()
        case = {"settings": {}, "target_m": [0.36, -0.04]}
        self.assertTrue(stationary(model, case, [0.36, -0.04, 0.2, 1, 0, 0, 0]))
        self.assertFalse(stationary(model, case, [0.28, -0.04, 0.2, 1, 0, 0, 0]))

    def test_no_grasp_counts_as_a_miss(self):
        rows = [
            {
                "id": "a",
                "mode": "aim",
                "hit": True,
                "genuine_hit": True,
                "rim_mm": 10,
                "outcome": "hit",
            },
            {
                "id": "a",
                "mode": "physics",
                "hit": False,
                "genuine_hit": False,
                "outcome": "failed_grasp",
            },
        ]
        metrics = summary(rows)
        self.assertEqual(metrics["hit"]["change_pp"], -100)
        self.assertEqual(metrics["physics"]["attempts"], 1)
        self.assertEqual(metrics["physics"]["crossings"], 0)
        self.assertIsNone(metrics["physics"]["median_mm"])

    def test_independent_cases(self):
        cases = freeze()["cases"]
        self.assertEqual(len(cases), 64)
        self.assertEqual(len({c["seed"] for c in cases}), 64)
        self.assertEqual(len({tuple(c["target_m"]) for c in cases}), 64)
        self.assertEqual(sum(c["pickup_check"] for c in cases), 16)
        self.assertEqual(sum(c["order"][0] == "physics" for c in cases), 32)
