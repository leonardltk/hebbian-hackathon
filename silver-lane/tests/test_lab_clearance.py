"""Offline cup and table checks, including collisions missed by vertex tests."""

import unittest
from itertools import product
from math import degrees

try:
    from lab import geometry as geo
    from lab.clearance import Cup, _overlaps, check_path
except ModuleNotFoundError as exc:
    if exc.name != "numpy":
        raise
    raise unittest.SkipTest("Install cup_tracker/requirements.txt") from exc

import numpy as np

from tests.test_lab_geometry import REST


class CylinderTest(unittest.TestCase):
    def test_interior_edge_corner_and_tangency(self):
        box = np.array(list(product((-1, 1), (-1, 1), (0, 1))), dtype=float)
        self.assertTrue(_overlaps(box, (0, 0), 0.01, 0.5))
        self.assertTrue(_overlaps(box, (1.1, 0), 0.1, 0.5))
        self.assertFalse(_overlaps(box, (1.11, 0), 0.1, 0.5))
        self.assertFalse(_overlaps(box, (1.08, 1.08), 0.1, 0.5))
        self.assertTrue(_overlaps(box, (1.06, 1.06), 0.1, 0.5))
        self.assertTrue(_overlaps(box, (0, 0), 0.01, 0))
        self.assertFalse(_overlaps(box, (0, 0), 0.01, -0.01))

    def test_rim_cuts_oblique_box_edges(self):
        box = np.array(list(product((-1, 1), (-0.01, 0.01), (-0.01, 0.01))))
        box[:, [0, 2]] = box[:, [0, 2]] @ [[1, 1], [-1, 1]] / np.sqrt(2)
        box[:, 2] += 1
        # Both low corners on either side of Y are far from the cup axis.
        # The sloped part crosses the cylinder between its two ends.
        self.assertTrue(_overlaps(box, (0, 0), 0.05, 1))
        self.assertFalse(_overlaps(box, (0, 0), 0.05, 0.9))

    def test_invalid_measurements(self):
        for args in [
            ((0,), 1, 1),
            ((0, np.nan), 1, 1),
            ((0, 0), -1, 1),
            ((0, 0), 1, np.inf),
            ((0, 0), 1, 0),
        ]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                Cup(*args)


@unittest.skipUnless(geo.URDF.exists(), "Requires locally installed RUA SO-101 assets")
class SampledPathTest(unittest.TestCase):
    far = Cup((1, 1), 0.04, 0.1)

    def check(self, cup, start=REST, end=REST, jaw=0, **kwargs):
        options = {"table_z": 0, "floor_margin": 0, "cup_margin": 0}
        options.update(kwargs)
        return check_path(start, end, jaw, cup, **options)

    def test_floor_matches_full_mesh_and_rejects_margin_contact(self):
        height = self.check(self.far, table_z=0.005)
        self.assertAlmostEqual(height, geo.clearance(REST, 0, table_z=0.005))
        with self.assertRaisesRegex(ValueError, "Floor"):
            self.check(self.far, table_z=0.005, floor_margin=height)
        with self.assertRaisesRegex(ValueError, "Floor"):
            self.check(self.far, table_z=0.02)

    def test_pan_sweep_hits_cup_despite_clear_endpoints(self):
        cup = Cup(geo.jaw_center(REST, 0)[:2], 0.025, 0.045)
        a, b = ([pan, *REST[1:]] for pan in (-0.6, 0.7))
        for q in (a, b):
            self.check(cup, q, q, cup_margin=0.005)
        with self.assertRaisesRegex(ValueError, "Cup overlap"):
            self.check(cup, a, b, cup_margin=0.005)

    def test_jaw_endpoint_and_intermediate_cup_collision(self):
        tip = geo.jaw_tips(REST, 0.7)[1]
        cup = Cup(tip[:2], 0.003, tip[2] + 0.001)
        self.check(cup, jaw=0)
        self.check(cup, jaw=1.2)
        with self.assertRaisesRegex(ValueError, "moving_finger, sample 1/1"):
            self.check(cup, end_jaw_rad=0.7, step_deg=degrees(0.8))
        with self.assertRaisesRegex(ValueError, "moving_finger"):
            self.check(cup, end_jaw_rad=1.2)

    def test_jaw_sweep_floor_and_rim_inflation(self):
        self.check(self.far, jaw=0, floor_margin=0.013)
        self.check(self.far, jaw=0.5, floor_margin=0.013)
        with self.assertRaisesRegex(ValueError, "Floor"):
            self.check(self.far, end_jaw_rad=0.5, floor_margin=0.013)
        cup = Cup(geo.jaw_center(REST, 0)[:2], 0.025, 0.01)
        self.check(cup)
        with self.assertRaisesRegex(ValueError, "Cup overlap"):
            self.check(cup, cup_margin=0.005)

    def test_radial_inflation_at_same_effective_rim(self):
        xy = (0.173, 0.05)
        self.check(Cup(xy, 0.025, 0.045))
        with self.assertRaisesRegex(ValueError, "Cup overlap"):
            self.check(Cup(xy, 0.025, 0.04), cup_margin=0.005)

    def test_invalid_inputs(self):
        for key, value in {
            "step_deg": 0,
            "table_z": np.nan,
            "floor_margin": -0.001,
            "cup_margin": np.inf,
            "end_jaw_rad": np.nan,
            "start": REST[:-1],
        }.items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.check(self.far, **{key: value})
