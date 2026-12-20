"""Synthetic offline contracts. Private archived images are not test fixtures."""

import unittest

import numpy as np

from .bench_vision import (
    clear_pinch,
    compare_landing,
    compare_retention,
    count_cup_pills,
    detect_cup_interior,
    detect_purple_plate,
    detect_wrist_pill,
    pickup_choices,
    plate_pills,
    same_cup_view,
)


def ellipse(image, center, length=72, width=32, angle=90, color=(38, 20, 18)):
    yy, xx = np.indices(image.shape[:2])
    theta = np.radians(angle)
    x, y = xx - center[0], yy - center[1]
    long = x * np.cos(theta) + y * np.sin(theta)
    short = -x * np.sin(theta) + y * np.cos(theta)
    image[(long / (length / 2)) ** 2 + (short / (width / 2)) ** 2 <= 1] = color
    return image


def image():
    return np.full((240, 320, 3), 190, dtype=np.uint8)


def cup(pills=()):
    rgb = np.full((240, 320, 3), 110, dtype=np.uint8)
    yy, xx = np.indices(rgb.shape[:2])
    radius = np.hypot(xx - 160, yy - 122)
    rgb[radius < 86] = (190, 184, 176)
    rgb[(radius >= 84) & (radius < 88)] = 245
    for center in pills:
        ellipse(rgb, center, length=38, width=19, angle=155, color=(65, 38, 31))
    return rgb


class BenchVisionTests(unittest.TestCase):
    def test_axis_and_center_use_image_coordinates(self):
        for angle in (0, 45, 90, 163):
            with self.subTest(angle=angle):
                result = detect_wrist_pill(ellipse(image(), (160, 120), angle=angle))
                self.assertEqual(result.status, "observed")
                self.assertLess(
                    np.linalg.norm(np.subtract(result.selected.center, (160, 120))), 0.6
                )
                error = abs((result.selected.axis_deg - angle + 90) % 180 - 90)
                self.assertLess(error, 1)
                self.assertTrue(0 <= result.selected.axis_deg < 180)

    def test_lit_capsule_on_plate_needs_multiple_full_shape_votes(self):
        rgb = ellipse(image(), (168, 84), 155, 153, color=(120, 75, 110))
        ellipse(rgb, (118, 101), 62, 31, 88, color=(58, 33, 30))
        ellipse(rgb, (120, 105), 40, 23, 90, color=(40, 24, 23))
        result = plate_pills(detect_wrist_pill(rgb), detect_purple_plate(rgb))
        self.assertEqual(result.status, "observed")
        self.assertGreaterEqual(result.selected.threshold_votes, 2)
        self.assertLess(abs(result.selected.axis_deg - 88), 3)

    def test_only_disjoint_clutter_is_excluded_from_pickup(self):
        for x in (9, 268):
            with self.subTest(distractor_x=x):
                rgb = ellipse(image(), (140, 120), 150, 150, color=(120, 75, 110))
                ellipse(rgb, (135, 116))
                ellipse(rgb, (x, 120))
                full = detect_wrist_pill(rgb)
                self.assertEqual(full.status, "ambiguous")
                pickup = plate_pills(full, detect_purple_plate(rgb))
                self.assertEqual(pickup.status, "observed")
                self.assertEqual(len(pickup.candidates), 1)
                np.testing.assert_allclose(pickup.selected.center, (135, 116), atol=1)

    def test_two_on_plate_candidates_remain_ambiguous(self):
        rgb = ellipse(image(), (140, 120), 150, 150, color=(120, 75, 110))
        ellipse(rgb, (115, 120))
        ellipse(rgb, (165, 120))
        pickup = plate_pills(detect_wrist_pill(rgb), detect_purple_plate(rgb))
        self.assertEqual(pickup.status, "ambiguous")
        self.assertIsNone(pickup.selected)
        self.assertEqual(len(pickup.candidates), 2)

    def test_short_cloud_silhouette_is_a_survey_candidate_only(self):
        rgb = ellipse(image(), (152, 120), 150, 150, color=(120, 75, 110))
        ellipse(rgb, (152, 120), 50, 27)
        plate = detect_purple_plate(rgb)
        self.assertIsNone(detect_wrist_pill(rgb).selected)
        result = plate_pills(detect_wrist_pill(rgb, profile="survey"), plate)
        self.assertEqual(len(pickup_choices(result)), 1)
        self.assertAlmostEqual(result.selected.length_px, 51, places=1)

    def test_finger_clearance_with_two_capsules_and_a_cable(self):
        rgb = ellipse(image(), (160, 120), 180, 180, color=(120, 75, 110))
        ellipse(rgb, (126, 120), 58, 28)
        ellipse(rgb, (194, 120), 58, 28)
        rgb[:, 78:81] = [32, 32, 36]
        choices = pickup_choices(
            plate_pills(
                detect_wrist_pill(rgb, profile="survey"), detect_purple_plate(rgb)
            )
        )
        self.assertEqual(len(choices), 2)
        for candidate in choices:
            self.assertTrue(clear_pinch(rgb, candidate, choices))
        rgb[:, 101:105] = [32, 32, 36]
        self.assertFalse(clear_pinch(rgb, choices[0], choices))
        self.assertTrue(clear_pinch(rgb, choices[1], choices))

    def test_separate_silhouettes_can_still_obstruct_the_fingers(self):
        rgb = ellipse(image(), (160, 120), 160, 160, color=(120, 75, 110))
        ellipse(rgb, (141, 120), 58, 28)
        ellipse(rgb, (179, 120), 58, 28)
        choices = pickup_choices(
            plate_pills(
                detect_wrist_pill(rgb, profile="survey"), detect_purple_plate(rgb)
            )
        )
        self.assertEqual(len(choices), 2)
        for candidate in choices:
            self.assertFalse(clear_pinch(rgb, candidate, choices))

    def test_confirmation_requires_fresh_support_at_the_pill(self):
        for x in (100, 162, 235, 20):
            with self.subTest(plate_x=x):
                rgb = ellipse(image(), (x, 120), 140, 140, color=(120, 75, 110))
                ellipse(rgb, (100, 120))
                full = detect_wrist_pill(rgb)
                self.assertEqual(full.status, "observed")
                pickup = plate_pills(full, detect_purple_plate(rgb))
                if x == 100:
                    self.assertEqual(pickup.selected, full.selected)
                else:
                    self.assertIsNone(pickup.selected)
                    self.assertFalse(pickup.candidates)

    def test_plate_cannot_promote_a_one_vote_silhouette(self):
        rgb = ellipse(image(), (160, 120), 150, 150, color=(120, 75, 110))
        ellipse(rgb, (160, 120), color=(62, 42, 38))
        pickup = plate_pills(detect_wrist_pill(rgb), detect_purple_plate(rgb))
        self.assertEqual(pickup.candidates[0].threshold_votes, 1)
        self.assertEqual(pickup.status, "low_confidence")
        self.assertIsNone(pickup.selected)

    def test_multiple_objects_are_not_silently_selected(self):
        rgb = ellipse(image(), (80, 120))
        ellipse(rgb, (230, 120), angle=25)
        result = detect_wrist_pill(rgb)
        self.assertEqual(result.status, "ambiguous")
        self.assertIsNone(result.selected)
        self.assertEqual(len(result.candidates), 2)

    def test_clipped_pill_is_uncertain_and_not_selected(self):
        result = detect_wrist_pill(ellipse(image(), (160, 228)))
        self.assertEqual(result.status, "low_confidence")
        self.assertIsNone(result.selected)
        self.assertTrue(any(c.clipped for c in result.candidates))

    def test_roi_boundary_is_also_clipped(self):
        rgb = ellipse(image(), (160, 120))
        result = detect_wrist_pill(rgb, roi=(145, 30, 290, 230))
        self.assertNotEqual(result.status, "observed")
        with self.assertRaises(ValueError):
            detect_wrist_pill(rgb, roi=(-1, 0, 320, 240))

    def test_black_shadow_and_neutral_background_are_not_pills(self):
        self.assertEqual(detect_wrist_pill(image()).status, "missing")
        self.assertEqual(
            detect_wrist_pill(ellipse(image(), (160, 120), color=(15, 15, 15))).status,
            "missing",
        )

    def test_purple_plate_full_clipped_missing_and_multiple(self):
        full = ellipse(image(), (160, 100), length=140, width=130, color=(120, 75, 110))
        found = detect_purple_plate(full)
        self.assertEqual(found.status, "observed")
        self.assertIsNone(found.selected.axis_deg)
        clipped = ellipse(
            image(), (20, 120), length=140, width=130, color=(120, 75, 110)
        )
        self.assertEqual(detect_purple_plate(clipped).status, "low_confidence")
        self.assertEqual(detect_purple_plate(image()).status, "missing")
        two = ellipse(image(), (75, 120), length=90, width=80, color=(120, 75, 110))
        ellipse(two, (240, 120), length=90, width=80, color=(120, 75, 110))
        self.assertEqual(detect_purple_plate(two).status, "ambiguous")

    def test_retention_requires_independent_visual_detection(self):
        first = detect_wrist_pill(ellipse(image(), (150, 170)))
        current = detect_wrist_pill(ellipse(image(), (153, 168), angle=85))
        result = compare_retention(first, current, stage="carry")
        self.assertTrue(result.consistent)
        self.assertIsNone(result.support_separated)
        moved = detect_wrist_pill(ellipse(image(), (190, 150)))
        self.assertFalse(compare_retention(first, moved).consistent)
        self.assertIsNone(
            compare_retention(first, detect_wrist_pill(image())).consistent
        )

    def test_support_relative_motion_is_separate_evidence(self):
        pill = detect_wrist_pill(ellipse(image(), (150, 170)))
        before = detect_purple_plate(
            ellipse(image(), (150, 120), length=130, width=120, color=(120, 75, 110))
        )
        after = detect_purple_plate(
            ellipse(image(), (150, 90), length=130, width=120, color=(120, 75, 110))
        )
        evidence = compare_retention(
            pill, pill, reference_plate=before, current_plate=after
        )
        self.assertTrue(evidence.consistent)
        self.assertTrue(evidence.support_separated)
        self.assertAlmostEqual(evidence.support_separation_px, 30, delta=1)

    def test_white_cup_roi_is_visually_derived_and_counts_visible_pills(self):
        for centers in ((), ((130, 113),), ((130, 108), (175, 154))):
            with self.subTest(centers=centers):
                rgb = cup(centers)
                interior = detect_cup_interior(rgb)
                self.assertTrue(interior.visible)
                self.assertLess(
                    np.linalg.norm(np.subtract(interior.center, (160, 122))), 4
                )
                count = count_cup_pills(rgb, interior)
                self.assertEqual(count.status, "observed")
                self.assertEqual(count.count, len(centers))
                self.assertFalse(count.complete)

    def test_no_rim_is_unknown_not_empty(self):
        result = count_cup_pills(image())
        self.assertIsNone(result.count)
        self.assertEqual(result.status, "missing")

    def test_touching_or_partial_brown_objects_do_not_become_empty(self):
        rgb = cup()
        ellipse(rgb, (155, 120), length=65, width=38, color=(65, 38, 31))
        count = count_cup_pills(rgb)
        self.assertIsNone(count.count)
        self.assertEqual(count.status, "low_confidence")

    def test_landing_needs_prior_count_and_entry_for_opaque_cup(self):
        before = count_cup_pills(cup(((130, 108),)))
        after = count_cup_pills(cup(((130, 108), (175, 154))))
        self.assertIsNone(compare_landing(None, after, withdrawn=True).landed)
        self.assertIsNone(
            compare_landing(before, after, withdrawn=False, entry_observed=True).landed
        )
        self.assertIsNone(compare_landing(before, after, withdrawn=True).landed)
        evidence = compare_landing(before, after, withdrawn=True, entry_observed=True)
        self.assertTrue(evidence.landed)
        self.assertEqual(evidence.visible_count_change, 1)
        self.assertIsNone(
            compare_landing(before, before, withdrawn=True, entry_observed=True).landed
        )

    def test_two_pills_joined_by_a_lighter_shadow(self):
        rgb = cup()
        rgb[108:138, 145:156] = (75, 50, 46)
        for center in ((148, 109), (148, 135)):
            ellipse(rgb, center, 38, 19, 0, (40, 20, 18))
        before = count_cup_pills(rgb)
        self.assertEqual(before.count, 2)
        self.assertTrue(same_cup_view(before, count_cup_pills(rgb)))
        self.assertIsNone(
            compare_landing(before, before, withdrawn=True, entry_observed=True).landed
        )

    def test_splitting_existing_contents_is_not_a_new_arrival(self):
        rgb = cup()
        rgb[104:130, 140:180] = (60, 30, 25)
        before = count_cup_pills(rgb)
        # A thin highlight splits the same occupied area into two silhouettes.
        rgb[116:118, 140:180] = (190, 184, 176)
        after = count_cup_pills(rgb)
        self.assertEqual((before.count, after.count), (1, 2))
        self.assertTrue(same_cup_view(before, after))
        evidence = compare_landing(before, after, withdrawn=True, entry_observed=True)
        self.assertEqual(evidence.visible_count_change, 1)
        self.assertIsNone(evidence.landed)

    def test_unresolved_contents_can_be_stable_without_proving_an_arrival(self):
        rgb = ellipse(cup(), (140, 125), 54, 37, 0, (55, 32, 31))
        first = count_cup_pills(rgb)
        self.assertIsNone(first.count)
        self.assertTrue(same_cup_view(first, count_cup_pills(rgb)))
        self.assertFalse(same_cup_view(first, count_cup_pills(image())))
        self.assertIsNone(
            compare_landing(first, first, withdrawn=True, entry_observed=True).landed
        )
        after = count_cup_pills(ellipse(rgb, (192, 115), 38, 19, 90, (65, 38, 31)))
        self.assertFalse(same_cup_view(first, after))
        self.assertIsNone(compare_landing(first, after, withdrawn=True).landed)
        self.assertTrue(
            compare_landing(first, after, withdrawn=True, entry_observed=True).landed
        )

    def test_input_validation(self):
        for rgb in (
            np.zeros((240, 320, 3)),
            np.zeros((240, 320), dtype=np.uint8),
            np.zeros((0, 0, 3), dtype=np.uint8),
        ):
            with self.assertRaises(ValueError):
                detect_wrist_pill(rgb)
        with self.assertRaises(ValueError):
            detect_wrist_pill(image(), profile="unknown")


if __name__ == "__main__":
    unittest.main()
