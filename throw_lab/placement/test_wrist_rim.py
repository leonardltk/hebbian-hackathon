"""Synthetic rim contracts, without private images, cameras or hardware imports."""

import unittest

import numpy as np

from .wrist_rim import detect_wrist_rim


def cup(center=(160, 137), radius=97, arc=None):
    rgb = np.full((240, 320, 3), 130, dtype=np.uint8)
    yy, xx = np.indices(rgb.shape[:2])
    distance = np.hypot(xx - center[0], yy - center[1])
    rgb[distance < radius] = (190, 183, 174)
    rim = abs(distance - radius) < 2
    if arc is not None:
        angle = np.degrees(np.arctan2(yy - center[1], xx - center[0])) % 360
        rim &= (angle >= arc[0]) & (angle <= arc[1])
    rgb[rim] = 245
    return rgb


def line(rgb, first, last, color=(30, 30, 30), width=3):
    yy, xx = np.indices(rgb.shape[:2])
    direction = np.subtract(last, first)
    relative = np.stack((xx - first[0], yy - first[1]), axis=-1)
    amount = np.clip(relative @ direction / (direction @ direction), 0, 1)
    projection = np.array(first) + amount[..., None] * direction
    distance = np.hypot(xx - projection[..., 0], yy - projection[..., 1])
    rgb[distance < width] = color


class WristRimTests(unittest.TestCase):
    def assert_observed_near(self, rgb, center, radius=97, tolerance=2.5):
        result = detect_wrist_rim(rgb)
        self.assertEqual(result.status, "observed", result)
        self.assertLess(np.linalg.norm(np.subtract(result.center, center)), tolerance)
        self.assertAlmostEqual(result.radius_px, radius, delta=tolerance)
        self.assertLess(result.residual_px, 1.7)
        self.assertGreater(result.supported_fraction, 0.34)
        return result

    def test_full_circle_fit(self):
        self.assert_observed_near(cup(), (160, 137))

    def test_translations_and_image_edge_clipping(self):
        for dx, dy in ((-100, 0), (100, 0), (0, -100), (0, 100), (-70, -45), (70, 45)):
            with self.subTest(offset=(dx, dy)):
                center = (160 + dx, 137 + dy)
                self.assert_observed_near(cup(center), center)

    def test_occupied_floor_does_not_hide_the_wrist_rim(self):
        rgb = cup()
        yy, xx = np.indices(rgb.shape[:2])
        for x in (137, 181):
            for y in (98, 122, 145, 167):
                rgb[((xx - x) / 20) ** 2 + ((yy - y) / 11) ** 2 < 1] = (56, 34, 29)
        self.assert_observed_near(rgb, (160, 137))

    def test_partial_visible_white_arc_can_support_a_center(self):
        self.assert_observed_near(cup(arc=(180, 350)), (160, 137))

    def test_short_arc_never_extrapolates_an_actionable_center(self):
        result = detect_wrist_rim(cup(arc=(200, 260)))
        self.assertNotEqual(result.status, "observed")
        self.assertIsNone(result.center)
        self.assertIsNone(result.radius_px)

    def test_two_white_rims_are_ambiguous(self):
        first = cup((75, 120), 75)
        second = cup((245, 120), 75)
        result = detect_wrist_rim(np.maximum(first, second))
        self.assertEqual(result.status, "ambiguous")
        self.assertIsNone(result.center)
        self.assertGreaterEqual(len(result.candidates), 2)

    def test_dark_cables_and_shadow_edges_are_not_white_lips(self):
        rgb = np.full((240, 320, 3), 190, dtype=np.uint8)
        yy, xx = np.indices(rgb.shape[:2])
        for center, radius in (((145, 90), 80), ((170, 75), 75), ((160, 50), 45)):
            distance = np.hypot(xx - center[0], yy - center[1])
            rgb[abs(distance - radius) < 3] = 35
        line(rgb, (20, 10), (310, 220))
        line(rgb, (45, 230), (290, 5))
        self.assertIsNone(detect_wrist_rim(rgb).center)

    def test_white_coil_with_crossing_cables_is_not_a_smooth_cup(self):
        rgb = cup((160, 120), 80)
        for y in range(45, 200, 18):
            line(rgb, (65, y), (250, y + 30), width=3)
        result = detect_wrist_rim(rgb)
        self.assertNotEqual(result.status, "observed")
        self.assertIsNone(result.center)

    def test_weak_contrast_does_not_reuse_an_earlier_result(self):
        found = detect_wrist_rim(cup())
        self.assertEqual(found.status, "observed")
        result = detect_wrist_rim(np.full((240, 320, 3), 190, dtype=np.uint8))
        self.assertEqual(result.status, "missing")
        self.assertIsNone(result.center)
        self.assertIsNone(result.radius_px)

    def test_deterministic_repeated_frame(self):
        first, second = detect_wrist_rim(cup()), detect_wrist_rim(cup())
        self.assertEqual(first, second)

    def test_radius_bounds_are_size_input_not_position_prior(self):
        self.assert_observed_near(cup((60, 137), 90), (60, 137), 90)
        rejected = detect_wrist_rim(cup(), radius_range=(40, 60))
        self.assertIsNone(rejected.center)

    def test_input_validation(self):
        for rgb in (
            np.zeros((240, 320, 3)),
            np.zeros((240, 320), dtype=np.uint8),
            np.zeros((0, 0, 3), dtype=np.uint8),
        ):
            with self.assertRaises(ValueError):
                detect_wrist_rim(rgb)
        for bounds in ((100, 50), (0, 100), (10, float("nan"))):
            with self.assertRaises(ValueError):
                detect_wrist_rim(cup(), radius_range=bounds)


if __name__ == "__main__":
    unittest.main()
