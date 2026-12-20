"""Offline, synthetic images of the lab prop, purple lid and burgundy cup."""

import unittest

try:
    from cup_tracker.vision import cv, np
except ModuleNotFoundError as exc:
    if exc.name not in {"cv2", "numpy"}:
        raise
    raise unittest.SkipTest("Install cup_tracker/requirements.txt for vision") from exc

from lab.prop import USB_PROFILE, PropProfile, detect_prop

PURPLE = (145, 62, 105)
BROWN = (40, 70, 126)
BURGUNDY = (42, 35, 88)


def scene(center=(200, 120), desk=(147, 138, 125), lid=PURPLE):
    frame = np.full((240, 320, 3), desk, np.uint8)
    cv.ellipse(frame, (69, 100), (40, 35), 16, 0, 360, BURGUNDY, -1)
    cv.ellipse(frame, (69, 85), (40, 30), 16, 0, 360, (232, 233, 240), 4)
    cv.ellipse(frame, center, (63, 52), 10, 0, 360, lid, -1)
    return frame


def add_prop(frame, center=(190, 125), color=BROWN, axes=(14, 6)):
    cv.ellipse(frame, center, axes, 117, 0, 360, color, -1)
    return frame


def overhead(prop=True, lead=True):
    # Synthetic shapes at the observed approximate sizes and BGR colours.
    image = np.full((260, 420, 3), (193, 197, 197), np.uint8)
    cv.ellipse(image, (140, 130), (65, 59), 7, 0, 360, (145, 83, 155), -1)
    if prop:
        cv.ellipse(image, (134, 105), (23, 14), 91, 0, 360, (75, 67, 105), -1)
    if lead:
        # The defocused lead picks up purple over the lid and grey over the desk.
        lid = image[:, :, 0] == 145
        strip = np.zeros(lid.shape, np.uint8)
        cv.line(strip, (58, 245), (246, 57), 255, 8)
        image[strip > 0] = (111, 102, 105)
        image[(strip > 0) & lid] = (90, 48, 89)
    # The paper cup partly shares the prop hue. Its surround is different.
    cv.ellipse(image, (302, 121), (78, 95), 14, 0, 360, (76, 72, 106), -1)
    cv.ellipse(image, (307, 91), (72, 56), 14, 0, 360, (220, 228, 232), -1)
    return image


class TestProp(unittest.TestCase):
    def test_overhead_profile_counts_dark_lead_as_visual_occlusion_only(self):
        for lead in (False, True):
            result = detect_prop(overhead(lead=lead), USB_PROFILE)
            self.assertEqual(result.reason, "unique")
            self.assertEqual(result.dark_crossings, int(lead))
            np.testing.assert_allclose(result.prop.center_px, (134, 105), atol=1)
            np.testing.assert_allclose(result.prop.lid_center_px, (140, 130), atol=1)
            self.assertAlmostEqual(result.prop.angle_deg, 91, delta=2)
            self.assertAlmostEqual(result.prop.major_px, 46, delta=2)
            self.assertAlmostEqual(result.prop.minor_px, 28, delta=2)

    def test_overhead_lead_and_cup_alone_do_not_match(self):
        image = overhead(prop=False)
        result = detect_prop(image, USB_PROFILE)
        self.assertIsNone(result.prop)
        self.assertEqual(result.dark_crossings, 1)
        add_prop(image, center=(118, 120), color=BURGUNDY)
        self.assertIsNone(detect_prop(image, USB_PROFILE).prop)

    def test_compressed_overhead_keeps_prop_and_lead_separate(self):
        ok, data = cv.imencode(".jpg", overhead(), [cv.IMWRITE_JPEG_QUALITY, 80])
        self.assertTrue(ok)
        result = detect_prop(cv.imdecode(data, cv.IMREAD_COLOR), USB_PROFILE)
        self.assertEqual(len(result.candidates), 1)
        self.assertEqual(result.dark_crossings, 1)
        np.testing.assert_allclose(result.prop.center_px, (134, 105), atol=1)

    def test_center_lid_reference_and_axis(self):
        result = detect_prop(add_prop(scene()))
        self.assertEqual(result.reason, "unique")
        self.assertEqual(result.candidates, (result.prop,))
        prop = result.prop
        np.testing.assert_allclose(prop.center_px, (190, 125), atol=0.5)
        np.testing.assert_allclose(prop.lid_center_px, (200, 120), atol=0.5)
        np.testing.assert_allclose(prop.lid_box_px, (137, 68, 127, 105), atol=2)
        self.assertAlmostEqual(prop.major_px, 28, delta=1)
        self.assertAlmostEqual(prop.minor_px, 12, delta=1)
        self.assertAlmostEqual(prop.angle_deg, 117, delta=2)

    def test_compressed_scene_with_wood_and_an_off_lid_distractor(self):
        image = add_prop(add_prop(scene(desk=(54, 89, 135))), center=(69, 92))
        ok, data = cv.imencode(".jpg", image, [cv.IMWRITE_JPEG_QUALITY, 80])
        self.assertTrue(ok)
        prop = detect_prop(cv.imdecode(data, cv.IMREAD_COLOR)).prop
        self.assertIsNotNone(prop)
        np.testing.assert_allclose(prop.center_px, (190, 125), atol=1)
        self.assertAlmostEqual(prop.angle_deg, 117, delta=5)

    def test_keep_lid_reference_on_empty_lid(self):
        observation = detect_prop(scene())
        self.assertIsNone(observation.prop)
        self.assertEqual(len(observation.lids), 1)
        np.testing.assert_allclose(observation.lids[0].center_px, (200, 120), atol=1)

    def test_two_props_are_ambiguous(self):
        result = detect_prop(add_prop(add_prop(scene()), center=(225, 110)))
        self.assertIsNone(result.prop)
        self.assertEqual(result.reason, "ambiguous")
        self.assertEqual(len(result.candidates), 2)

    def test_touching_pair_must_not_be_treated_as_one(self):
        image = add_prop(add_prop(scene()), center=(204, 125))
        self.assertIsNone(detect_prop(image).prop)

    def test_reject_wrong_lid_cup_distractors_clipping_and_tiny_blobs(self):
        for image in (
            add_prop(scene(lid=BURGUNDY)),
            add_prop(scene(), color=BURGUNDY),
            add_prop(scene(), center=(69, 90)),
            add_prop(scene(center=(296, 120)), center=(280, 125)),
            add_prop(scene(), axes=(2, 1)),
            add_prop(scene(), axes=(38, 3)),
            add_prop(scene(), center=(262, 123)),
        ):
            self.assertIsNone(detect_prop(image).prop)

    def test_purple_must_surround_the_prop(self):
        image = scene()
        cv.circle(image, (190, 125), 21, (190, 190, 190), -1)
        self.assertIsNone(detect_prop(add_prop(image)).prop)

    def test_profile_and_input_validation(self):
        frame = add_prop(scene())
        self.assertIsNone(detect_prop(frame, PropProfile(min_minor_px=16)).prop)
        for image in (None, frame[:, :, 1], frame.astype(float), frame[:0]):
            with self.assertRaises(ValueError):
                detect_prop(image)
