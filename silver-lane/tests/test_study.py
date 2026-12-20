"""Saved-frame geometry. No controller or network dependency."""

import sys
import unittest

try:
    from scripts.study_views import cv, foot_arc, max_gap, np, on_lid, ring, rings
except ModuleNotFoundError as exc:
    if exc.name not in {"numpy", "cv2"}:
        raise
    raise unittest.SkipTest("Optional OpenCV and NumPy needed for stills") from exc


def paper(center=(149, 94)):
    img = np.full((240, 320, 3), (148, 149, 143), np.uint8)
    cv.ellipse(img, center, (66, 53), 27, 0, 360, (79, 92, 87), -1)
    cv.ellipse(img, center, (66, 53), 27, 0, 360, (237, 236, 232), 2, cv.LINE_AA)
    return img


def tray(center=(130, 112), pills=((126, 93),)):
    img = np.full((240, 320, 3), 181, np.uint8)
    cv.ellipse(img, center, (65, 58), 9, 0, 360, (141, 83, 150), -1)
    cv.line(img, (223, 82), (123, 186), (82, 46, 79), 7)
    for xy in pills:
        cv.ellipse(img, xy, (20, 12), 93, 0, 360, (75, 63, 102), -1)
    cv.ellipse(img, (258, 195), (20, 12), 93, 0, 360, (75, 63, 102), -1)
    return img


class StillTests(unittest.TestCase):
    def test_auto_find_angled_and_multiple_rims(self):
        frame = np.full((390, 640, 3), 114, np.uint8)
        for p in [(170, 180), (470, 225)]:
            cv.ellipse(frame, p, (104, 72), 24, 0, 360, (233, 235, 230), 3, cv.LINE_AA)
        found = sorted(rings(frame), key=lambda fit: fit["ellipse"][0])
        self.assertEqual(len(found), 2)
        for r, xy in zip(found, [(170, 180), (470, 225)], strict=True):
            np.testing.assert_allclose(r["ellipse"], [*xy, 208, 144, 24], atol=2)
        self.assertEqual([], rings(np.full_like(frame, 115)))
        self.assertEqual([], rings(frame[:9, :9]))

    def test_pill_separate_from_cable_and_outside_lookalike(self):
        (obs,) = on_lid(tray())
        (pill,) = obs["pills"]
        np.testing.assert_allclose(obs["lid"]["ellipse"][:2], [130, 112], atol=1)
        np.testing.assert_allclose(pill["ellipse"][:2], [126, 93], atol=1)
        np.testing.assert_allclose(pill["span"], [41, 25], atol=2)

    def test_occlusion_and_ambiguity_do_not_invent_a_point(self):
        self.assertEqual([], on_lid(tray(center=(23, 111))))
        self.assertEqual([], on_lid(tray(pills=()))[0]["pills"])
        self.assertEqual(
            2, len(on_lid(tray(pills=((105, 108), (148, 108))))[0]["pills"])
        )
        frame = tray()
        cv.rectangle(frame, (117, 35), (290, 188), (205, 204, 202), -1)
        self.assertEqual([], on_lid(frame))

    def test_spun_lip_recovers_centre_and_angle(self):
        frame = paper()
        ok, jpg = cv.imencode(".jpg", frame, [cv.IMWRITE_JPEG_QUALITY, 70])
        self.assertTrue(ok)
        fit = ring(cv.imdecode(jpg, cv.IMREAD_COLOR), (151, 93, 136, 101, 30))
        self.assertEqual("continuous", fit["status"])
        np.testing.assert_allclose(fit["ellipse"], [149, 94, 132, 106, 27], atol=1)
        self.assertGreater(fit["sectors"], 110)
        self.assertLess(fit["p90"], 1)
        self.assertFalse(hasattr(sys.modules["scripts.study_views"], "RuaClient"))

    def test_clipped_rim_is_extrapolation_even_with_a_good_fit(self):
        fit = ring(paper((240, 200)), [242, 199, 136, 101, 30])
        self.assertEqual("clipped", fit["status"])
        self.assertGreaterEqual(fit["gap"], 75)
        self.assertLess(fit["p90"], 1)

    def test_gripper_over_opening(self):
        frame = paper()
        cv.rectangle(frame, (130, 95), (170, 237), (193, 193, 193), -1)
        fit = ring(frame, (149, 94, 132, 106, 27))
        self.assertEqual("interrupted", fit["status"])
        self.assertGreater(fit["gap"], 25)

    def test_contrast_and_limits(self):
        empty = np.full_like(paper(), 170)
        self.assertIsNone(ring(empty, (125, 110, 132, 106, 27)))
        self.assertIsNone(ring(paper((315, 225)), (315, 225, 132, 106, 27)))
        for invalid in [
            (2, 4, 3, 4, 0),
            (-1, 3, 66, 92, 4),
            (3, 4, 80, float("inf"), 42),
            (1, 2),
        ]:
            with self.assertRaises(ValueError):
                ring(empty, invalid)

    def test_lower_paper_edge_is_labelled_as_a_partial_fit(self):
        frame = np.full_like(paper(), 174)
        box = (74, 122, 123, 55)
        self.assertIsNone(foot_arc(frame,box))
        cv.ellipse(frame,(135,122),(62,44),0,0,360,(80,66,122),-1)
        lower=foot_arc(frame,box)
        self.assertEqual(lower["status"],"partial")
        np.testing.assert_allclose(lower["ellipse"][:4], [135,122,124,88], atol=4)
        self.assertEqual(lower["box"],list(box))
        self.assertTrue(all(y>=122 for x,y in lower["samples"]))
        with self.assertRaises(ValueError):
            foot_arc(frame,(-5,122,123,55))
        with self.assertRaises(ValueError):
            foot_arc(frame,(260,122,123,55))

    def test_gap_wrap(self):
        self.assertEqual(max_gap(np.array([0, 0, 1, 1, 1, 1, 0, 0])), 180)
        self.assertEqual(max_gap(np.zeros(10)), 360)
        self.assertEqual(max_gap(np.ones(10)), 0)
