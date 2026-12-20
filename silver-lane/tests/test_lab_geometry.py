"""Offline checks against RUA's soft-finger model and recorded joint feedback."""

import unittest

try:
    from lab import geometry as geo
except ModuleNotFoundError as exc:
    if exc.name != "numpy":
        raise
    raise unittest.SkipTest(
        "Install cup_tracker/requirements.txt for geometry"
    ) from exc

import numpy as np

# Recorded before the supervised lift. No API keys, robot IDs or recording needed.
REST = [0.0898728281, -1.8143543650, 1.5421729188, 1.2657523108, -1.4385514409]
K = [[500, 0, 320], [0, 500, 240], [0, 0, 1]]  # synthetic, not a calibration


@unittest.skipUnless(geo.URDF.exists(), "Requires locally installed RUA SO-101 assets")
class Geometry(unittest.TestCase):
    def test_recorded_tool_pose(self):
        poses = geo.frames(REST)
        np.testing.assert_allclose(poses["base_link"], np.eye(4))
        tool = poses[geo.TOOL]
        np.testing.assert_allclose(
            tool[:3, 3], [0.17349901, -0.01146400, 0.01772769], atol=1e-8
        )
        np.testing.assert_allclose(tool[:3, 2], [0.5435, -0.049, -0.838], atol=5e-5)
        for pose in poses.values():
            np.testing.assert_allclose(
                pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-12
            )

    def test_one_finger_moves_and_gap_is_not_zero_at_zero_angle(self):
        at_zero = geo.jaw_tips(REST, 0)
        opened = geo.jaw_tips(REST, 0.21)
        np.testing.assert_allclose(at_zero[0], opened[0])
        self.assertAlmostEqual(geo.jaw_gap(0), 0.0099755, delta=0.00001)
        self.assertAlmostEqual(geo.jaw_gap(0.21), 0.027746, delta=0.00001)
        np.testing.assert_allclose(geo.jaw_center(REST, 0.21), np.mean(opened, axis=0))
        self.assertGreater(np.linalg.norm(np.subtract(opened[1], at_zero[1])), 0.017)

    def test_opening_uses_explicit_endpoints(self):
        # Recorded 1/7 opening under the bundled profile's nominal endpoints.
        # This compares model outputs only. Real pad spacing needs measurement.
        angle = geo.jaw_angle(1 / 7, closed_rad=0, open_rad=1.5)
        self.assertAlmostEqual(geo.jaw_gap(angle), 0.02811052, places=7)
        self.assertAlmostEqual(geo.clearance(REST, angle), 0.01308692, places=7)
        self.assertAlmostEqual(geo.jaw_angle(0.2, closed_rad=0.02, open_rad=1.52), 0.32)
        with self.assertRaises(ValueError):
            geo.jaw_angle(20, closed_rad=0.02, open_rad=1.52)

    def test_moving_finger_below_tool_and_fixed_finger(self):
        heights = geo.link_heights(REST, 0.21)
        self.assertAlmostEqual(heights[geo.MOVING], 0.01306057, places=7)
        self.assertAlmostEqual(heights[geo.FIXED], 0.01602501, places=7)
        self.assertAlmostEqual(
            geo.clearance(REST, 0.21, table_z=0.014), -0.00093943, places=7
        )

    def test_camera_can_be_lowest_part(self):
        # Same case as Hebbian's robot-geometry/tests/so101_assembly.rs.
        q = [0.0, -0.5, 1.5, -0.5, 1.5]
        camera = geo.frames(q)[geo.BOARD]
        corners = [
            camera @ [x, y, z, 1]
            for x in (-0.019, 0.019)
            for y in (-0.019, 0.019)
            for z in (-0.0062, 0.01605)
        ]
        self.assertAlmostEqual(
            geo.clearance(q, 0), min(p[2] for p in corners), places=9
        )

    def test_path_samples_intermediate_angles_and_endpoints(self):
        # The swinging pad dips closer to the surface mid-sweep.
        c = geo.path_clearance(REST, REST, 0, end_jaw_rad=0.5)
        self.assertLess(c, min(geo.clearance(REST, j) for j in [0, 0.5]))
        rolled = [*REST[:4], -1.8]
        self.assertAlmostEqual(
            geo.path_clearance(REST, rolled, 0.2), geo.clearance(rolled, 0.2)
        )
        self.assertAlmostEqual(
            geo.path_clearance(rolled, REST, 0.2), geo.clearance(rolled, 0.2)
        )

    def test_pinhole_and_plane_intersection(self):
        target = geo.frames(REST)[geo.TOOL][:3, 3]
        pixel = geo.project(REST, target, K)
        np.testing.assert_allclose(pixel, [306.4275, 309.7790], atol=0.0001)
        optical_offset = np.eye(4)
        optical_offset[2, 3] = 0.01
        for correction in (None, optical_offset):
            pixel = geo.project(REST, target, K, board_from_camera=correction)
            actual = geo.unproject(
                REST, pixel, K, target[2], board_from_camera=correction
            )
            np.testing.assert_allclose(actual, target, atol=1e-10)

    def test_reject_invalid_inputs_and_points_behind_camera(self):
        camera = geo.frames(REST)[geo.BOARD]
        with self.assertRaises(ValueError):
            geo.project(REST, camera[:3, 3] - camera[:3, 2], K)
        with self.assertRaises(ValueError):
            geo.unproject(REST, [320, 240], K, plane_z=1.0)
        with self.assertRaises(ValueError):
            geo.project(REST, [0, 0, 0], K, board_from_camera=np.zeros((4, 4)))
        with self.assertRaises(ValueError):
            geo.path_clearance(REST, REST, 0, step_deg=0)
        with self.assertRaises(ValueError):
            geo.clearance(REST, float("nan"))
        with self.assertRaises(ValueError):
            geo.frames(REST + [1])
