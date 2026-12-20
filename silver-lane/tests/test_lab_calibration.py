"""Synthetic camera tests. No images, calibration files or robot access."""

import unittest
from itertools import product

try:
    from lab.calibration import Camera, fit_camera, np
except ModuleNotFoundError as exc:
    if exc.name not in {"cv2", "numpy"}:
        raise
    raise unittest.SkipTest("Install cup_tracker dependencies") from exc


K = np.array([[960, 0, 640], [0, 970, 360], [0, 0, 1]], dtype=float)
DISTORTION = [-0.18, 0.06, 0.001, -0.002, 0.01]
CENTRE = np.array([0.16, -0.30, 0.40])
CAMERA_FROM_WORLD = np.array([[1, 0, 0], [0, -0.8, -0.6], [0, 0.6, -0.8]])
POSE = np.eye(4)
POSE[:3, :3] = CAMERA_FROM_WORLD.T
POSE[:3, 3] = CENTRE
BOARD = np.array(list(product([0.04, 0.16, 0.28], [-0.1, 0.1], [0.0])))
RAISED = np.array([[0.105, -0.04, 0.075], [0.24, 0.06, 0.125]])
LANDMARKS = np.vstack([BOARD, RAISED])


def observations(points):
    # Independent Brown-Conrady forward model. Avoid a library round trip
    # concealing axis conventions, inversion errors or ignored distortion.
    x, y, z = CAMERA_FROM_WORLD @ (points - CENTRE).T
    u, v = x / z, y / z
    r2 = u**2 + v**2
    k1, k2, p1, p2, k3 = DISTORTION
    scale = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
    dx = 2 * p1 * u * v + p2 * (r2 + 2 * u**2)
    dy = p1 * (r2 + 2 * v**2) + 2 * p2 * u * v
    return np.column_stack((960 * (scale * u + dx) + 640, 970 * (scale * v + dy) + 360))


class CalibrationTests(unittest.TestCase):
    def test_known_pose_metric_backprojection_and_single_point(self):
        camera = Camera(K, POSE, DISTORTION)
        np.testing.assert_allclose(camera.project([0.16, 0, 0]), [640, 360])
        np.testing.assert_allclose(camera.project(LANDMARKS), observations(LANDMARKS))
        np.testing.assert_allclose(
            camera.backproject(observations(BOARD), 0), BOARD, atol=1e-9
        )
        xyz = RAISED[0]
        pixel = observations(RAISED)[0]
        np.testing.assert_allclose(camera.backproject(pixel, xyz[2]), xyz, atol=1e-9)
        self.assertGreater(
            np.linalg.norm(camera.backproject(pixel, 0)[:2] - xyz[:2]), 0.03
        )

    def test_pnp_with_board_and_nonplanar_landmarks(self):
        for points in (BOARD, LANDMARKS):
            with self.subTest(n=len(points)):
                camera = fit_camera(
                    points, observations(points), K, DISTORTION, max_error_px=0.01
                )
                np.testing.assert_allclose(camera.world_from_camera, POSE, atol=1e-6)
                report = camera.validate(RAISED, observations(RAISED))
                self.assertLess(report.rms_px, 1e-4)

    def test_bad_held_out_point_is_visible_even_at_low_rms(self):
        camera = fit_camera(BOARD, observations(BOARD), K, DISTORTION)
        pixels = observations(LANDMARKS)
        pixels[-1] += [3, 4]
        report = camera.validate(LANDMARKS, pixels)
        self.assertAlmostEqual(report.max_px, 5.0, places=4)
        self.assertAlmostEqual(report.rms_px, 5.0 / np.sqrt(len(pixels)), places=4)
        self.assertEqual(report.max_px, report.errors_px[-1])
        with self.assertRaisesRegex(ValueError, "Reprojection"):
            camera.validate(LANDMARKS, pixels, max_error_px=2)
        with self.assertRaisesRegex(ValueError, "Reprojection"):
            fit_camera(LANDMARKS, pixels, K, DISTORTION, max_error_px=0.1)

    def test_flat_fit_can_hide_wrong_focal_length(self):
        # A perfectly fronto-parallel board cannot separate focal length from
        # camera height. A raised check point reveals the scale error.
        down = np.diag([1.0, -1.0, -1.0, 1.0])
        down[:3, 3] = [0.16, 0, 0.5]
        reference = Camera(K, down)
        wrong = K.copy()
        wrong[0, 0] *= 1.2
        wrong[1, 1] *= 1.2
        camera = fit_camera(BOARD, reference.project(BOARD), wrong, max_error_px=1e-4)
        self.assertGreater(camera.validate(RAISED, reference.project(RAISED)).max_px, 5)

    def test_missing_or_degenerate_landmarks(self):
        uv = observations(BOARD)
        for points, pixels in (
            (BOARD[:3], uv[:3]),
            (BOARD, uv[:-1]),
            (BOARD, np.repeat(uv[:1], len(uv), 0)),
            (np.arange(18).reshape(-1, 3), uv),
            (BOARD, uv * np.nan),
        ):
            with self.subTest(points=points), self.assertRaises(ValueError):
                fit_camera(points, pixels, K)

    def test_invalid_lens_or_pose(self):
        for k, pose, d in (
            (-K, POSE, None),
            (K, POSE, [1, 2, 3]),
            (K, POSE, [0, 0, 0, np.inf]),
            (K, np.diag([1, 1, -1, 1]), None),
            (K, POSE * 2, None),
        ):
            with self.subTest(k=k, pose=pose), self.assertRaises(ValueError):
                Camera(k, pose, d)

    def test_intersection_and_validation_fail_closed(self):
        camera = Camera(K, POSE)
        with self.assertRaisesRegex(ValueError, "behind"):
            camera.project(CENTRE)
        with self.assertRaisesRegex(ValueError, "behind"):
            camera.backproject([640, 360], 0.5)
        horizontal = np.eye(4)
        horizontal[:3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
        with self.assertRaisesRegex(ValueError, "parallel"):
            Camera(K, horizontal).backproject([640, 360], 0.2)
        with self.assertRaises(ValueError):
            camera.validate(LANDMARKS, observations(BOARD))
        with self.assertRaises(ValueError):
            camera.validate(BOARD, observations(BOARD), max_error_px=np.nan)
