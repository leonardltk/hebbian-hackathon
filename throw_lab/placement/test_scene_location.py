import unittest
from types import SimpleNamespace as Bag
from unittest.mock import AsyncMock, Mock

import numpy as np

from ..trials.vision import Unobserved
from .bench_evidence import BENCH_MODEL
from .scene_location import Point, View, Scene, corroborate, locate


class LocationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.scene = Scene(
            overhead=View(
                pill=Point(x=494, y=698),
                plate=Point(x=508, y=714),
                cup_rim=Point(x=758, y=558),
                jaw_gap=None,
            ),
            wrist=View(
                pill=None, plate=None, cup_rim=None, jaw_gap=Point(x=450, y=754)
            ),
            jaws="empty",
            arm_path="no_visible_obstruction",
            pill_support="purple_plate",
        )
        self.plate = Bag(center_px=(986, 775), size_px=(216, 208))
        self.rim = Bag(center_px=(1460, 599), axes_px=(352, 271))
        self.pills = [(949, 754)]

    def test_positions_are_per_view(self):
        result = corroborate(self.scene, self.rim, self.plate, self.pills)
        self.assertEqual(result["matched_pill_px"], (949, 754))
        self.assertAlmostEqual(result["cup_from_plate_px"][0], 480)
        self.assertLess(result["cup_from_plate_px"][1], 0)
        self.assertIsNone(self.scene.wrist.cup_rim)

    def test_disagreement_and_obstruction_stop(self):
        for fields in [
            dict(jaws="occupied"),
            dict(pill_support="uncertain"),
            dict(arm_path="obstructed"),
        ]:
            with self.assertRaises(Unobserved):
                corroborate(
                    self.scene.model_copy(update=fields),
                    self.rim,
                    self.plate,
                    self.pills,
                )
        for pills in [[], [(15, 15)], [(946, 753), (956, 759)]]:
            with self.assertRaises(Unobserved):
                corroborate(self.scene, self.rim, self.plate, pills)

    async def test_two_named_views_and_no_retries(self):
        client = Mock()
        parse = client.with_options.return_value.responses.parse = AsyncMock(
            return_value=Bag(
                status="completed",
                error=None,
                id="one",
                model=BENCH_MODEL,
                output_parsed=self.scene,
            )
        )
        driver = Bag(model=BENCH_MODEL, _client=client, requests=0)
        result = await locate(
            driver,
            np.zeros((1080, 1920, 3), dtype=np.uint8),
            np.zeros((240, 320, 3), dtype=np.uint8),
        )
        self.assertEqual(result[0], self.scene)
        self.assertEqual(driver.requests, 1)
        client.with_options.assert_called_once_with(max_retries=0)
        self.assertFalse(parse.call_args.kwargs["store"])
        content = parse.call_args.kwargs["input"][0]["content"]
        self.assertEqual(
            [c["text"] for c in content if c["type"] == "input_text"],
            ["overhead", "wrist"],
        )
        self.assertEqual(sum(c["type"] == "input_image" for c in content), 2)


class CameraRecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_discard_timeout_before_view_but_stop_during_recording(self):
        from .settled import SettledCloud

        client = Bag(
            camera_jpeg=AsyncMock(
                side_effect=[TimeoutError(), RuntimeError("new read")]
            )
        )
        cam = SettledCloud(client, None, "workspace", Mock())
        with self.assertRaisesRegex(RuntimeError, "new read"):
            await cam._read()
        self.assertIsNone(cam.latest)
        client.camera_jpeg = AsyncMock(side_effect=TimeoutError)
        cam.recording = []
        with self.assertRaisesRegex(Unobserved, "timed out"):
            await cam._read()
        client.camera_jpeg.assert_awaited_once()

    async def test_only_preflight_reacquires_after_scene_change(self):
        from .settled import SettledCloud, SceneChanged

        cam = SettledCloud(None, None, "workspace", Mock())
        cam._snapshot = AsyncMock(side_effect=[SceneChanged(), 42, SceneChanged()])
        self.assertEqual(await cam.snapshot("preflight"), 42)
        with self.assertRaises(SceneChanged):
            await cam.snapshot("carry_target")
