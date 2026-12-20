"""Small real MuJoCo fixture checks without a server, renderer, or model call."""

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from ..trials.verify import lines
from .audit import check_cycles, check_jobs
from .render import fixture
from .sensors import TaskGeometry
from .simulation import MOUNT, Supported, Trial


class FixtureTests(unittest.TestCase):
    def plant(self, case):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        log = Trial(Path(temporary.name) / "trial", case)
        geo = TaskGeometry()
        plant = Supported(
            fixture(
                geo,
                (0.218, 0.010),
                multiple=case == "multiple",
                distractors=case == "distractors",
                occluded=case == "occluded",
            ),
            log,
        )
        log.plant = plant
        log.active = True
        plant.data.qpos[:6] = (*MOUNT.observe, MOUNT.release)
        plant.data.ctrl[:] = plant.data.qpos[:6]
        plant.data.mocap_pos[0] = [0.355, 0.078, 0]
        for i in range(2 if case in ("multiple", "distractors") else 1):
            offset = 6 + i * 7
            plant.data.qpos[offset : offset + 3] = [
                *log.initial_xy[i],
                geo.radius + (0 if case == "distractors" and i == 1 else geo.support_z),
            ]
            angle = 0.23765 - math.pi / 2
            plant.data.qpos[offset + 3 : offset + 7] = [
                math.cos(angle / 2),
                0,
                0,
                math.sin(angle / 2),
            ]
        mj.mj_forward(plant.model, plant.data)
        return plant, log

    def tick(self, plant, log, count):
        for _ in range(count):
            mj.mj_step(plant.model, plant.data)
            log.sample(plant, SimpleNamespace(powered=True))

    def test_two_independent_free_pills_settle_on_support(self):
        plant, log = self.plant("multiple")
        self.assertEqual(plant.model.nq, 20)
        self.assertEqual(plant.model.joint(7).name, "free_other")
        self.tick(plant, log, 400)
        self.assertTrue(np.asarray(log.support_truth)[-150:].all())
        for name in ("prop", "prop_other"):
            self.assertAlmostEqual(plant.model.body(name).mass[0], 0.003)
        np.testing.assert_allclose(
            plant.data.qpos[13:15], log.initial_xy[1], atol=0.0001
        )

    def test_disturbance_occurs_after_start_and_only_once(self):
        plant, log = self.plant("during_inference")
        original = plant.data.qpos[7]
        log.event("locate", "inference_start", task="pick_and_verify", local=False)
        self.tick(plant, log, 59)
        self.assertIsNone(log.injection)
        self.tick(plant, log, 3)
        log.event("locate", "inference_end", task="pick_and_verify", local=False)
        self.assertEqual(log.injection, "pill shifted during pick selection")
        self.assertAlmostEqual(plant.data.qpos[7], original - 0.018, places=5)
        self.tick(plant, log, 20)
        events = list(lines(log.path / "events.jsonl"))
        self.assertEqual(
            [e["event"] for e in events],
            ["inference_start", "disturbance", "inference_end"],
        )
        self.assertGreaterEqual(events[1]["simulation_s"], 0.060)

    def test_distractor_is_an_independent_pill_outside_the_support(self):
        plant, log = self.plant("distractors")
        self.tick(plant, log, 400)
        self.assertEqual(plant.model.nq, 20)
        self.assertTrue(all(log.other_rest_truth[-150:]))
        self.assertFalse(np.asarray(log.support_truth)[-150:, 1].any())
        np.testing.assert_allclose(plant.data.qpos[13:15], [0.130, -0.015], atol=0.0001)
        self.assertAlmostEqual(plant.data.qpos[15], TaskGeometry().radius, delta=0.0001)
        np.testing.assert_equal(
            plant.model.geom("pill_other").rgba, plant.model.geom("pill").rgba
        )

    def test_occluder_is_opaque_and_does_not_touch_the_pill(self):
        plant, log = self.plant("occluded")
        self.tick(plant, log, 400)
        obstacle = plant.model.geom("occluder")
        self.assertEqual(obstacle.rgba[3], 1)
        self.assertGreater(obstacle.pos[2] - obstacle.size[2], 0.012 + 2 * 0.0065)
        self.assertFalse(
            any(
                plant.pill in pair and obstacle.id in pair
                for pair in plant.data.contact.geom
            )
        )
        np.testing.assert_allclose(plant.data.qpos[6:8], log.initial_xy[0], atol=0.0001)

    def test_no_motion_stop_has_no_jobs_or_command_match(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(check_jobs(Path(directory), [], []), {})
            self.assertIsNone(check_cycles(np.asarray([]), []))


if __name__ == "__main__":
    unittest.main()
