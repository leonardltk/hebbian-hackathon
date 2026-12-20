"""Synthetic fixed-camera capsule selection and local cable clearance."""

import unittest
from dataclasses import replace

import numpy as np

from .bench_images import Support, workspace_pill, workspace_pills


class OverheadPairTests(unittest.TestCase):
    def setUp(self):
        self.plate = Support((140.0, 140.0), (200.0, 200.0), 30000)
        self.y, self.x = np.mgrid[:280, :280]

    def image(self, centers=()):
        rgb = np.full((280, 280, 3), [175, 119, 170], dtype=np.uint8)
        for u, v in centers:
            rgb[((self.x - u) / 38) ** 2 + ((self.y - v) / 18) ** 2 <= 1] = [
                128,
                86,
                110,
            ]
        return rgb

    def test_single_and_legacy_center(self):
        rgb = self.image([(140, 140)])
        result = workspace_pills(rgb, self.plate)
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 1)
        np.testing.assert_allclose(result[0], (140, 140), atol=1)
        self.assertEqual(workspace_pill(rgb, self.plate), result[0])

    def test_separate_pair_has_stable_coordinate_order(self):
        rgb = self.image([(140, 180), (140, 100)])
        expected = workspace_pills(rgb, self.plate)
        self.assertEqual(len(expected), 2)
        np.testing.assert_allclose(expected, ((140, 100), (140, 180)), atol=1)
        self.assertEqual(workspace_pill(rgb, self.plate), expected[0])
        self.assertEqual(workspace_pills(rgb.copy(), self.plate), expected)

    def test_empty_touching_clipped_and_third_capsules_are_ambiguous(self):
        for centers in (
            [],
            [(140, 122), (140, 158)],
            [(199, 140)],
            [(230, 140)],
            [(140, 90), (140, 140), (140, 190)],
        ):
            with self.subTest(centers=centers):
                rgb = self.image(centers)
                self.assertEqual(workspace_pills(rgb, self.plate), ())
                self.assertIsNone(workspace_pill(rgb, self.plate))

    def test_malformed_second_object_vetoes_good_capsule(self):
        rgb = self.image([(140, 100)])
        rgb[172:183, 125:155] = [128, 86, 110]
        self.assertEqual(workspace_pills(rgb, self.plate), ())

    def test_stationary_cable_away_from_single_or_pair_is_permitted(self):
        for centers in ([(140, 140)], [(140, 100), (140, 180)]):
            rgb = self.image(centers)
            # A cable in the support crop, clear of both pickup silhouettes.
            rgb[:, 60:65] = [45, 44, 46]
            self.assertEqual(len(workspace_pills(rgb, self.plate)), len(centers))

    def test_crossing_and_adjacent_cable_veto_all_candidates(self):
        for centers in ([(140, 140)], [(140, 100), (140, 180)]):
            for offset in (0, 22):
                with self.subTest(centers=centers, offset=offset):
                    rgb = self.image(centers)
                    y = centers[0][1] + offset
                    rgb[y : y + 4, :] = [45, 44, 46]
                    self.assertEqual(workspace_pills(rgb, self.plate), ())

    def test_fragmented_brown_clutter_vetoes_good_capsule(self):
        rgb = self.image([(140, 140)])
        for u in range(100, 181, 12):
            rgb[76:83, u : u + 6] = [128, 86, 110]
        self.assertEqual(workspace_pills(rgb, self.plate), ())

    def test_clipped_or_fragmented_plate_is_rejected(self):
        rgb = self.image([(140, 140)])
        for plate in (
            replace(self.plate, visible_area_px=5000),
            replace(self.plate, center_px=(20, 140)),
        ):
            self.assertEqual(workspace_pills(rgb, plate), ())


if __name__ == "__main__":
    unittest.main()
