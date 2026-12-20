"""Perspective checks for empty-arm survey only."""

from dataclasses import replace
import unittest

from .bench import survey_rim
from .bench_cup import CupObservation
from .station import Rim


class SurveyRimTests(unittest.TestCase):
    reference = Rim(center_px=(1610, 286), axes_px=(289, 175.5), angle_deg=26)
    near = CupObservation(
        "moved",
        (1460, 599),
        (352, 271),
        26,
        0.94,
        0.93,
        residual_px=1,
        image_shape=(1080, 1920),
    )

    def test_near_cup_preserves_original_metric_reference(self):
        self.assertFalse(self.reference.same_scale(self.near))
        found = survey_rim(self.reference, self.near)
        self.assertTrue(found.same_scale(self.near))
        self.assertEqual(self.reference.center_px, (1610, 286))

    def test_reject_unrelated_sizes_wrong_direction_and_weak_evidence(self):
        for change in [
            dict(status="ambiguous"),
            dict(confidence=0.4),
            dict(visible_fraction=0.5),
            dict(residual_px=4),
            dict(center_px=(1700, 210)),
            dict(center_px=(1830, 700)),
            dict(axes_px=(350, 190)),
            dict(axes_px=(500, 450)),
            dict(angle_deg=55),
        ]:
            with self.subTest(change=change):
                self.assertIsNone(
                    survey_rim(self.reference, replace(self.near, **change))
                )
