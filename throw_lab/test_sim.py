"""Offline integration tests for physical release, feedback and paired trials."""

import copy
import unittest

try:
    import mujoco as mj
except ModuleNotFoundError as exc:
    if exc.name != "mujoco":
        raise
    raise unittest.SkipTest("Install the sim group to run MuJoCo tests") from exc

import numpy as np

from .learn import A, C, Learner, run_round
from .physics import CUP_RADIUS, RIM, Action, initial_state, make_model, throw


class ThrowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = make_model()

    def test_free_capsule_and_grasp(self):
        m = self.model
        d = initial_state(m, C)
        self.assertEqual(m.neq, 0)
        self.assertEqual(m.joint("free").type[0], mj.mjtJoint.mjJNT_FREE)
        self.assertGreater(d.qpos[8], RIM)
        touched = set()
        for a, b in d.contact.geom:
            if m.geom("pill").id in (a, b):
                other = b if a == m.geom("pill").id else a
                touched.add(m.mesh(m.geom_dataid[other]).name)
        self.assertEqual(touched, {"fixed_finger", "moving_finger"})

    def test_release_and_ballistic_flight(self):
        t = throw(self.model, C, Action(1.31, 0.42), record=True)
        self.assertGreater(t.release, t.opening + 0.04)
        self.assertFalse(t.hit)
        frames = np.array(t.frames)
        start = int(np.ceil(t.release * 100)) + 1
        flight = frames[start : start + 7, -7:-4]
        self.assertGreater(flight[-1, 2], RIM)
        self.assertGreater(np.linalg.norm(flight[-1, :2] - flight[0, :2]), 0.01)
        acceleration = np.diff(flight, n=2, axis=0) / 0.01**2
        np.testing.assert_allclose(
            acceleration, np.tile([0, 0, -9.81], (5, 1)), atol=0.03
        )

    def test_paired_adaptation(self):
        l = Learner()
        run_round(self.model, A, l, 0)
        modes = {
            mode: run_round(self.model, C, copy.deepcopy(l), 100, mode)
            for mode in ("learn", "fixed", "speed", "timing")
        }
        learned = modes["learn"]
        for mode, shots in modes.items():
            self.assertEqual(len(shots), 10)
            self.assertEqual(shots[0], learned[0])
            if mode in ("fixed", "timing"):
                self.assertTrue(all(t.speed == l.action.speed for t in shots))
            if mode in ("fixed", "speed"):
                self.assertTrue(all(t.opening == l.action.opening for t in shots))
        self.assertFalse(learned[0].hit)
        self.assertNotEqual(learned[1].speed, l.action.speed)
        self.assertNotEqual(learned[1].opening, l.action.opening)
        self.assertGreater(
            sum(t.hit for t in learned), sum(t.hit for t in modes["fixed"])
        )
        for trial in learned:
            if trial.hit:
                self.assertLess(
                    np.linalg.norm(np.array(trial.final[:2]) - C), CUP_RADIUS
                )
                self.assertLess(trial.final[2], RIM)
