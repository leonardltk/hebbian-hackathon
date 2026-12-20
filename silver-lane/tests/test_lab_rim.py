"""Synthetic wrist and USB images without room imagery or hardware."""

import unittest

try:
    from cup_tracker.vision import cv, np
except ModuleNotFoundError as exc:
    if exc.name not in {"cv2", "numpy"}:
        raise
    raise unittest.SkipTest("Install cup_tracker/requirements.txt for vision") from exc

from lab.rim import detect_rim


def desk():
    return np.full((240, 320, 3), (147, 138, 125), np.uint8)


def cup(frame, center=(105, 93), axes=(44, 32), angle=25, paper=(42, 35, 88)):
    x, y = center
    # A skewed sidewall puts the body centroid below the opening.
    cv.ellipse(frame, (x, y + 22), axes, angle, 0, 360, paper, -1)
    cv.ellipse(frame, center, axes, angle, 0, 360, (113, 109, 116), -1)
    cv.ellipse(frame, center, axes, angle, 0, 360, (230, 242, 245), 4)
    return frame


def usb_cup(frame, center, paper=(91, 94, 123)):
    """Approximate the external camera's muted paper and bright interior."""
    x, y = center
    cv.ellipse(frame, (x - 18, y + 59), (99, 72), 24, 0, 360, paper, -1)
    cv.ellipse(frame, center, (106, 74), 24, 0, 360, (213, 224, 229), -1)
    cv.ellipse(frame, center, (106, 74), 24, 0, 360, (232, 237, 241), 4)
    return cv.GaussianBlur(frame, (5, 5), 1.2)


def cream_cup(frame, center):
    """Two short sections of white rim blend into the light tabletop."""
    x, y = center
    cv.ellipse(frame, (x - 7, y + 59), (94, 77), 8, 0, 360, (91, 94, 123), -1)
    cv.ellipse(frame, center, (115, 93), 8, 0, 360, (204, 222, 229), -1)
    cv.ellipse(frame, center, (115, 93), 8, 0, 360, (221, 223, 224), 5)
    for start, end in ((5, 245), (255, 355)):
        cv.ellipse(frame, center, (115, 93), 8, start, end, (240, 242, 244), 5)
    return cv.GaussianBlur(frame, (5, 5), 1.1)


class TestRim(unittest.TestCase):
    def test_rotated_opening_not_body_center(self):
        frame = cup(desk())
        result = detect_rim(frame)
        self.assertEqual(result.reason, "unique")
        self.assertEqual(result.candidates, (result.rim,))
        rim = result.rim
        np.testing.assert_allclose(rim.center_px, (105, 93), atol=1)
        self.assertAlmostEqual(rim.major_px, 88, delta=7)
        self.assertAlmostEqual(rim.minor_px, 64, delta=7)
        self.assertAlmostEqual(rim.angle_deg, 25, delta=2)
        self.assertTrue(0 < rim.score <= 1)

    def test_hue_wrap_and_compression(self):
        frame = cup(desk(), angle=112, paper=(30, 34, 95))
        ok, data = cv.imencode(".jpg", frame, [cv.IMWRITE_JPEG_QUALITY, 80])
        self.assertTrue(ok)
        self.assertIsNotNone(detect_rim(cv.imdecode(data, cv.IMREAD_COLOR)).rim)

    def test_pale_interior_and_desk(self):
        # Approximate intensities measured in a partial view of a paper cup.
        # The entire ring and a strip of burgundy must still be visible.
        frame = np.full((240, 320, 3), 182, np.uint8)
        cv.ellipse(frame, (149, 122), (61, 59), 25, 0, 360, (42, 35, 88), -1)
        cv.ellipse(frame, (149, 112), (65, 63), 25, 0, 360, (160, 175, 182), -1)
        cv.ellipse(frame, (149, 112), (65, 63), 25, 0, 360, (198, 202, 205), 2)
        rim = detect_rim(cv.GaussianBlur(frame, (3, 3), 0.6)).rim
        self.assertIsNotNone(rim)
        np.testing.assert_allclose(rim.center_px, (149, 112), atol=1)

    def test_burgundy_above_a_different_cup(self):
        frame = cup(desk(), paper=(71, 87, 96))
        cv.rectangle(frame, (80, 0), (130, 16), (42, 35, 88), -1)
        self.assertIsNone(detect_rim(frame).rim)

    def test_usb_glare_and_distractor_clipped_on_right(self):
        frame = np.full((360, 600, 3), (216, 218, 221), np.uint8)
        clipped = usb_cup(frame, (635, 139))
        self.assertIsNone(detect_rim(clipped).rim)
        result = detect_rim(usb_cup(clipped, (176, 159)))
        self.assertEqual(result.reason, "unique")
        self.assertEqual(len(result.candidates), 1)
        np.testing.assert_allclose(result.rim.center_px, (176, 159), atol=1)
        self.assertAlmostEqual(result.rim.major_px, 212, delta=6)
        self.assertAlmostEqual(result.rim.minor_px, 148, delta=6)
        self.assertAlmostEqual(result.rim.angle_deg, 24, delta=2)

    def test_usb_rejects_tan_exterior_and_occluded_rim(self):
        frame = np.full((360, 600, 3), (216, 218, 221), np.uint8)
        tan = usb_cup(frame.copy(), (176, 159), paper=(92, 100, 113))
        self.assertIsNone(detect_rim(tan).rim)
        for color in ((245, 245, 245), (34, 34, 34)):
            occluded = usb_cup(frame.copy(), (176, 159))
            cv.rectangle(occluded, (155, 0), (192, 169), color, -1)
            self.assertIsNone(detect_rim(occluded).rim)

    def test_split_highlights_move_with_cup(self):
        desk = np.full((400, 720, 3), (221, 223, 224), np.uint8)
        for center in ((165, 170), (560, 209)):
            result = detect_rim(cream_cup(desk.copy(), center))
            self.assertEqual(result.reason, "unique")
            np.testing.assert_allclose(result.rim.center_px, center, atol=1)
            self.assertAlmostEqual(result.rim.angle_deg, 8, delta=2)
            self.assertAlmostEqual(result.rim.major_px, 230, delta=8)
            self.assertAlmostEqual(result.rim.minor_px, 186, delta=8)

    def test_split_highlights_do_not_override_exclusions(self):
        desk = np.full((400, 720, 3), (221, 223, 224), np.uint8)
        self.assertIsNone(detect_rim(cream_cup(desk.copy(), (96, 160))).rim)
        first = cream_cup(desk.copy(), (165, 170))
        both = detect_rim(cream_cup(first.copy(), (560, 209)))
        self.assertEqual(both.reason, "ambiguous")
        self.assertEqual(len(both.candidates), 2)
        self.assertIsNone(both.rim)
        cv.rectangle(first, (153, 0), (175, 201), (239, 239, 239), -1)
        self.assertIsNone(detect_rim(first).rim)

    def test_thin_cream_streak_does_not_pull_fit_away_from_opening(self):
        desk = np.full((400, 720, 3), (221, 223, 224), np.uint8)
        frame = cream_cup(desk, (165, 170))
        cv.rectangle(frame, (165, 39), (167, 85), (204, 222, 229), -1)
        result = detect_rim(frame)
        self.assertEqual(result.reason, "unique")
        np.testing.assert_allclose(result.rim.center_px, (165, 170), atol=1)

    def test_absent_sideways_cropped_or_wrong_paper(self):
        for frame in (
            desk(),
            cup(desk(), axes=(44, 9)),
            cup(desk(), center=(30, 72)),
            cup(desk(), center=(43, 100)),  # inner rim visible, outer lip clipped
            cup(desk(), paper=(115, 41, 35)),
        ):
            self.assertIsNone(detect_rim(frame).rim)

    def test_occlusion_and_bright_decal(self):
        for color in ((23, 26, 25), (235, 235, 235)):
            occluded = cup(desk())
            cv.rectangle(occluded, (96, 0), (117, 97), color, -1)
            self.assertIsNone(detect_rim(occluded).rim)
        decal = cup(desk())
        cv.ellipse(decal, (105, 93), (44, 32), 25, 0, 360, (230, 242, 245), -1)
        self.assertIsNone(detect_rim(decal).rim)

    def test_alternatives_never_select_best(self):
        frame = cup(cup(desk()), center=(233, 111), axes=(39, 33))
        result = detect_rim(frame)
        self.assertIsNone(result.rim)
        self.assertEqual(result.reason, "ambiguous")
        self.assertEqual(len(result.candidates), 2)

    def test_bad_input(self):
        for frame in (
            None,
            np.zeros((0, 0, 3), np.uint8),
            desk()[:, :, 1],
            desk().astype(float),
        ):
            with self.assertRaises(ValueError):
                detect_rim(frame)
