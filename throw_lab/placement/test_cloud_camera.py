"""Exercise the cloud camera handoff without a network or motion session."""

import asyncio
import base64
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Bag
from unittest.mock import AsyncMock, patch

from hebbian_rua.client.contract.server_api import ArmMode
from hebbian_rua.client.server_types import CameraJpeg
from PIL import Image

from ..trials.vision import Unobserved
from .bench_sdk import bench
from .cloud_camera import CloudCamera
from .journal import Journal


def jpeg(size):
    buf = io.BytesIO()
    Image.new("RGB", size, "white").save(buf, "JPEG")
    return buf.getvalue()


class CloudTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "check"
        self.ident = Bag(
            profile="so101", arm="arm", wrist="wrist", revision=3, robot_id="id"
        )
        self.client = AsyncMock()
        self.client.__aenter__.return_value = self.client
        self.client.describe_robot.return_value = Bag(
            robot="so101",
            arms=["arm"],
            cameras=[Bag(name=n, available=True) for n in ("wrist", "overhead")],
        )
        self.raw = jpeg((160, 90))
        self.client.camera_jpeg.return_value = CameraJpeg(self.raw, (12.0, 13.0), None)

    def observation(self, workspace=None, wrist=None):
        def frame(data, stamp):
            return Bag(
                jpeg_base64=base64.b64encode(data).decode(),
                captured_at_unix_ns=stamp,
                retrieved_between_unix_seconds=[12.0, 13.0],
            )

        arm = Bag(
            arm="arm",
            revision=3,
            mode=ArmMode.holding,
            gripper_opening=0.08,
            sampled_unix_nano=Bag(root="100"),
        )
        return Bag(
            root=Bag(
                status="observation_captured",
                state=Bag(robot="so101", arms=[arm]),
                cameras={
                    "wrist": frame(jpeg((64, 48)), wrist),
                    "overhead": frame(self.raw, workspace),
                },
            )
        )

    async def test_untimed_images_are_diagnostic_only(self):
        self.client.capture_observation.return_value = self.observation()
        station = Bag(
            identity=self.ident,
            rest_opening=0.13,
            model_dump=dict,
            registration=((0, 0, 0, 1),) * 20,
        )
        with (
            patch("throw_lab.placement.bench_sdk.credentials", return_value="unused"),
            patch("throw_lab.placement.bench_sdk.RuaClient", return_value=self.client),
        ):
            result = await bench(
                station, self.path, robot="id", selector=None, helper=None
            )
        self.assertFalse(result["preflight_passed"])
        self.assertFalse(result["enable_requested"])
        self.assertEqual(result["jobs"], 0)
        self.client.session.assert_not_called()
        self.assertEqual(result["last_observed_mode"], "holding")
        self.assertTrue(result["needs_operator_review"])
        self.assertIn("overhead", result["issue"])
        self.assertIn("wrist", result["issue"])
        self.assertIn("jaw", result["issue"])
        self.assertEqual(
            (self.path / "diagnostic-workspace.jpg").read_bytes(), self.raw
        )
        self.assertTrue((self.path / "diagnostic-wrist.jpg").exists())
        self.assertFalse((self.path / "start.json").exists())

    async def test_missing_header_uses_actual_paired_capture_times(self):
        self.client.capture_observation.side_effect = [
            self.observation("101", "102"),
            self.observation("103", "104"),
        ]
        async with (
            asyncio.timeout(2),
            CloudCamera(self.client, self.ident, None, Journal(self.path)) as camera,
        ):
            self.assertEqual(camera.latest.captured_at_unix_ns, 103)
            self.assertEqual(camera.index, 2)
            self.assertEqual(camera.latest.jpeg, self.raw)
        self.client.camera_jpeg.assert_awaited_once()
        self.assertEqual(
            self.client.capture_observation.await_args.args[0].arms[0], "arm"
        )

    async def test_live_stream_cannot_silently_change_clock(self):
        self.client.camera_jpeg.side_effect = [
            CameraJpeg(self.raw, (12.0, 13.0), 123),
            CameraJpeg(self.raw, (13.0, 14.0), None),
        ]
        with self.assertRaises(Unobserved):
            async with CloudCamera(self.client, self.ident, None, Journal(self.path)):
                self.fail("Timestamp disappeared")
        self.client.capture_observation.assert_not_awaited()

    async def test_paired_source_rejects_wrong_hardware_before_using_images(self):
        answer = self.observation("101", "102")
        answer.root.state.arms[0].revision += 1
        self.client.capture_observation.return_value = answer
        with self.assertRaisesRegex(Unobserved, "revision changed"):
            async with CloudCamera(self.client, self.ident, None, Journal(self.path)):
                self.fail("Wrong arm revision accepted")
        self.assertFalse(list(self.path.glob("*.jpg")))

    async def test_paired_workspace_timestamp_cannot_substitute_for_wrist_time(self):
        self.client.capture_observation.return_value = self.observation("101", None)
        with self.assertRaisesRegex(Unobserved, "capture times for wrist"):
            async with CloudCamera(self.client, self.ident, None, Journal(self.path)):
                self.fail("Missing wrist timestamp accepted")

    async def test_duplicate_and_reversed_paired_timestamps(self):
        self.client.capture_observation.side_effect = [
            self.observation("101", "102"),
            self.observation("101", "103"),
            self.observation("99", "104"),
        ]
        camera = CloudCamera(self.client, self.ident, None, Journal(self.path))
        with self.assertRaisesRegex(Unobserved, "backwards"):
            async with asyncio.timeout(2), camera:
                self.fail("Replayed image accepted")
        self.assertEqual(camera.index, 1)

    async def test_existing_timestamped_jpeg_stays_on_direct_route(self):
        self.client.camera_jpeg.side_effect = [
            CameraJpeg(self.raw, (12.0, 13.0), 101),
            CameraJpeg(self.raw, (13.0, 14.0), 102),
        ]
        async with (
            asyncio.timeout(2),
            CloudCamera(self.client, self.ident, None, Journal(self.path)) as camera,
        ):
            self.assertEqual(camera.latest.captured_at_unix_ns, 102)
            self.assertEqual(camera.index, 2)
        self.client.capture_observation.assert_not_awaited()

    async def test_inventory_throttle_retries_only_the_read(self):
        from hebbian_rua import HttpError

        error = HttpError("Too many requests")
        error.status = 429
        describe = self.client.describe_robot
        describe.side_effect = [error, describe.return_value]
        camera = CloudCamera(self.client, self.ident, None, Journal(self.path))
        with patch("asyncio.sleep", new_callable=AsyncMock) as sleep:
            await camera.discover()
        self.assertEqual(camera.name, "overhead")
        sleep.assert_awaited_once()
        self.assertGreaterEqual(sleep.await_args.args[0], 2)
        self.client.session.assert_not_called()

    async def test_local_receipts_cannot_advance_the_exposure_barrier(self):
        import json

        first = self.observation()
        third = self.observation()
        third.root.cameras["wrist"].jpeg_base64 = base64.b64encode(
            jpeg((80, 60))
        ).decode()
        self.client.capture_observation.side_effect = [first, first, third]
        camera = CloudCamera(self.client, self.ident, None, Journal(self.path))
        with (
            patch("asyncio.sleep", new_callable=AsyncMock),
            self.assertRaises(Unobserved),
        ):
            async with camera:
                self.fail("Local receipts authorized control")
        rows = [
            json.loads(line)
            for line in (self.path / "events.jsonl").read_text().splitlines()
        ]
        reads = [row for row in rows if row["event"] == "camera_receipt"]
        self.assertEqual(len(reads), 3)
        self.assertGreater(
            reads[-1]["received_at_unix_ns"], reads[0]["received_at_unix_ns"]
        )
        self.assertEqual(reads[-1]["distinct_images"], {"wrist": 2, "overhead": 1})
        self.assertEqual(camera.index, 0)
        self.assertIsNone(camera.latest)

    async def test_throttle_during_diagnostics_keeps_the_last_observation(self):
        from hebbian_rua import HttpError

        error = HttpError("Too many requests")
        error.status = 429
        self.client.capture_observation.side_effect = [
            self.observation(),
            error,
            error,
            error,
        ]
        camera = CloudCamera(self.client, self.ident, None, Journal(self.path))
        with (
            patch("asyncio.sleep", new_callable=AsyncMock),
            self.assertRaisesRegex(Unobserved, "capture times"),
        ):
            async with camera:
                self.fail("No valid capture time")
        self.assertIsNone(camera.latest)
        self.client.session.assert_not_called()
