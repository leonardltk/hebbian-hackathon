"""Public synthetic tests; private recordings are not needed."""

import unittest

import numpy as np

from .bench_cup import CupObservation, detect_cup, detect_descent


def scene(centers=((220, 140),), *, occluded=False):
    """Draw upright burgundy cups, white rims, and cream interiors."""
    image = np.full((360, 720, 3), (60, 65, 75), dtype=np.uint8)
    yy, xx = np.indices(image.shape[:2])
    angle = np.deg2rad(25)
    for u, v in centers:
        wall = (abs(xx - u) < 85) & (yy >= v) & (yy < v + 150)
        image[wall] = (135, 74, 102)
        x = (xx - u) * np.cos(angle) + (yy - v) * np.sin(angle)
        y = -(xx - u) * np.sin(angle) + (yy - v) * np.cos(angle)
        image[(x / 95) ** 2 + (y / 59) ** 2 < 1] = (250, 250, 244)
        image[(x / 89) ** 2 + (y / 53) ** 2 < 1] = (225, 219, 207)
        if occluded:
            image[(xx > u - 50) & (xx < u + 60) & (yy < v)] = (55, 58, 65)
    return image


def pill_frame(y, *, x=220, color=(110, 83, 58)):
    image = scene()
    if y is not None:
        yy, xx = np.indices(image.shape[:2])
        image[((xx - x) / 10) ** 2 + ((yy - y) / 7) ** 2 < 1] = color
    return image


class CupDetectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nominal = scene()
        cls.cup = detect_cup(cls.nominal)

    def test_unseeded_actual_rim_not_wall_center(self):
        self.assertTrue(self.cup.usable, self.cup)
        np.testing.assert_allclose(self.cup.center_px, (220, 140), atol=2)
        np.testing.assert_allclose(self.cup.axes_px, (190, 118), atol=5)
        self.assertAlmostEqual(self.cup.angle_deg, 25, delta=3)
        self.assertGreater(self.cup.confidence, 0.8)

    def test_fresh_partial_rim_remains_localized(self):
        observed = detect_cup(scene(occluded=True), self.cup)
        self.assertTrue(observed.usable, observed)
        self.assertEqual(observed.status, "occluded")
        self.assertLess(observed.visible_fraction, self.cup.visible_fraction)
        np.testing.assert_allclose(observed.center_px, (220, 140), atol=3)

    def test_covered_image_never_reuses_previous_center(self):
        observed = detect_cup(np.zeros_like(self.nominal), self.cup)
        self.assertFalse(observed.usable)
        self.assertIsNone(observed.center_px)
        self.assertEqual(observed.status, "missing")

    def test_moved_cup_reports_new_measurement(self):
        observed = detect_cup(scene(((245, 155),)), self.cup, max_movement_px=12)
        self.assertEqual(observed.status, "moved", observed)
        self.assertGreater(observed.movement_px, 20)
        np.testing.assert_allclose(observed.center_px, (245, 155), atol=3)

    def test_bright_background_and_edge_cables_do_not_displace_rim(self):
        image = scene(((585, 140),))
        background = (image == np.array([60, 65, 75])).all(axis=2)
        image[background] = (230, 231, 226)
        yy, xx = np.indices(image.shape[:2])
        for start in (670, 690, 710):
            cable = abs(xx - (start + 0.16 * (yy - 140))) < 4
            edge = abs(xx - (start + 0.16 * (yy - 140) - 6)) < 2
            image[cable] = (240, 241, 239)
            image[edge] = (65, 68, 75)
        observed = detect_cup(image)
        self.assertTrue(observed.usable, observed)
        np.testing.assert_allclose(observed.center_px, (585, 140), atol=4)
        np.testing.assert_allclose(observed.axes_px, (190, 118), atol=6)

    def test_changing_arm_and_cable_occlusion_keep_measured_rim(self):
        yy, xx = np.indices(self.nominal.shape[:2])
        observations = []
        for thickness in (3, 5, 7):
            image = scene()
            image[abs(xx - (140 + 0.35 * yy)) < thickness] = (45, 48, 55)
            image[80:125, 110:155] = (235, 233, 224)
            observed = detect_cup(image)
            self.assertTrue(observed.usable, observed)
            np.testing.assert_allclose(observed.center_px, (220, 140), atol=4)
            np.testing.assert_allclose(observed.axes_px, (190, 118), atol=6)
            observations.append(observed.center_px)
        self.assertLess(np.ptp(observations, axis=0).max(), 3)

    def test_distorted_prior_does_not_override_fresh_lip(self):
        prior = CupObservation(
            "occluded", (238, 123), (180, 145), 50, image_shape=self.nominal.shape[:2]
        )
        observed = detect_cup(self.nominal, prior)
        self.assertTrue(observed.usable, observed)
        np.testing.assert_allclose(observed.center_px, (220, 140), atol=4)
        np.testing.assert_allclose(observed.axes_px, (190, 118), atol=6)

    def test_two_similar_cups_require_selection(self):
        observed = detect_cup(scene(((180, 140), (520, 140))))
        self.assertEqual(observed.status, "ambiguous", observed)
        self.assertIsNone(observed.center_px)

    def test_white_objects_without_burgundy_are_not_cups(self):
        image = self.nominal.copy()
        image[(image[:, :, 0] == 135)] = (130, 130, 130)
        self.assertFalse(detect_cup(image).usable)

    def test_rgb_contract_and_threshold_validation(self):
        for image in (
            np.zeros((100, 100), dtype=np.uint8),
            self.nominal.astype(float),
            np.zeros((10, 10, 3), dtype=np.uint8),
        ):
            with (
                self.subTest(shape=image.shape, dtype=image.dtype),
                self.assertRaises(ValueError),
            ):
                detect_cup(image)
        with self.assertRaises(ValueError):
            detect_cup(self.nominal, max_movement_px=float("nan"))

    def test_stationary_background_does_not_establish_descent(self):
        observed = detect_descent((self.nominal.copy() for _ in range(12)), self.cup)
        self.assertEqual(observed.status, "not_observed", observed)

    def test_new_brown_pill_descends_in_stream(self):
        frames = (pill_frame(y) for y in (None, None, None, 115, 130, 145, 160))
        observed = detect_descent(frames, self.cup)
        self.assertEqual(observed.status, "descent_observed", observed)
        self.assertGreater(observed.track_px[-1][2] - observed.track_px[0][2], 35)

    def test_upward_brown_motion_is_not_descent(self):
        observed = detect_descent(
            (pill_frame(y) for y in (None, None, None, 160, 145, 130, 115)), self.cup
        )
        self.assertEqual(observed.status, "not_observed", observed)

    def test_dark_arm_or_cable_is_not_a_brown_pill(self):
        observed = detect_descent(
            (
                pill_frame(y, color=(40, 42, 47))
                for y in (None, None, None, 115, 130, 145, 160)
            ),
            self.cup,
        )
        self.assertEqual(observed.status, "not_observed", observed)

    def test_static_brown_object_is_not_descent(self):
        observed = detect_descent((pill_frame(140) for _ in range(8)), self.cup)
        self.assertEqual(observed.status, "not_observed", observed)

    def test_target_motion_invalidates_descent_evidence(self):
        frames = [self.nominal] * 3 + [scene(((245, 155),))] * 4
        observed = detect_descent(iter(frames), self.cup)
        self.assertEqual(observed.status, "ambiguous", observed)

    def test_two_descending_objects_are_ambiguous(self):
        frames = [self.nominal] * 3
        for y in (115, 130, 145, 160):
            image = pill_frame(y, x=200)
            other = pill_frame(y, x=240)
            changed = (other != self.nominal).any(axis=2)
            image[changed] = other[changed]
            frames.append(image)
        observed = detect_descent(iter(frames), self.cup)
        self.assertEqual(observed.status, "ambiguous", observed)

    def test_large_brown_occluder_is_rejected(self):
        covered = self.nominal.copy()
        covered[80:210, 150:300] = (110, 83, 58)
        observed = detect_descent(iter([self.nominal] * 3 + [covered] * 4), self.cup)
        self.assertEqual(observed.status, "ambiguous", observed)

    def test_object_outside_opening_is_not_descent(self):
        observed = detect_descent(
            (pill_frame(y, x=100) for y in (None, None, None, 115, 130, 145, 160)),
            self.cup,
        )
        self.assertEqual(observed.status, "not_observed", observed)

    def test_size_change_and_unknown_cup_reject_sequence(self):
        observed = detect_descent(iter((self.nominal, self.nominal[:100])), self.cup)
        self.assertEqual(observed.status, "ambiguous")
        self.assertEqual(
            detect_descent(iter(()), CupObservation("missing")).status, "ambiguous"
        )


if __name__ == "__main__":
    unittest.main()
