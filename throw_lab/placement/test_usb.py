"""Offline USB camera timing tests. No RUA session or physical cameras."""

import asyncio
import unittest
from types import SimpleNamespace as Bag
from unittest.mock import Mock, patch

from ..trials.vision import Unobserved
from .bench_io import Packet
from .usb import UsbCamera, check_inputs


class UsbTests(unittest.IsolatedAsyncioTestCase):
    @patch("throw_lab.placement.usb.devices", return_value=[{"id": "a"}, {"id": "b"}])
    def test_roles_require_distinct_exact_devices(self, _):
        check_inputs("a", "b")
        check_inputs("a")
        for args in (("a", "a"), ("a", "unknown"), ("missing", None), ("a", "")):
            with self.assertRaises(SystemExit):
                check_inputs(*args)

    async def test_host_time_discards_buffered_frames_even_if_received_late(self):
        cam = UsbCamera("id", Mock(), role="wrist", preview=False)
        cam.reader = Bag(done=lambda: False)
        cam.latest = Packet(1, "id", 90, 110, 999999, b"old")

        async def advance():
            cam.latest = Packet(2, "id", 125, 130, 1000019, b"new")
            cam.changed.set()

        asyncio.create_task(advance())
        with patch(
            "throw_lab.placement.bench_io.time.monotonic_ns", side_effect=[100, 140]
        ):
            result = await cam.fresh()
        self.assertEqual(result.jpeg, b"new")

    async def test_swapped_camera_stops_stream(self):
        cam = UsbCamera("id", Mock(), role="wrist", preview=False)
        cam.process = Bag(stdout=asyncio.StreamReader())
        cam.process.stdout.feed_data(
            b'{"index":0,"device":"other","pts_ns":1,"host_ns":2,"unix_ns":3,"bytes":1}\nx'
        )
        with self.assertRaisesRegex(Unobserved, "selected device"):
            await cam._drain()


class WristTests(unittest.IsolatedAsyncioTestCase):
    def state(self, tick, jaw=0.1):
        from hebbian_rua.client.contract.server_api import ArmMode, ControllerKind

        return Bag(
            mode=ArmMode.holding,
            controller=ControllerKind.ik,
            arm="arm",
            revision=2,
            last_command=None,
            measured_joints=[0] * 5,
            gripper_opening=jaw,
            rest_pose=None,
            sampled_unix_nano=Bag(root=tick),
            active_command=None,
            active_trip=None,
            interlocks=[],
            fault=None,
            recovery_issue=None,
        )

    def observation(self, tick, color, jaw=0.1):
        import base64
        import io

        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (640, 480), color).save(buf, "JPEG")
        raw = Bag(
            jpeg_base64=base64.b64encode(buf.getvalue()), captured_at_unix_ns=None
        )
        return Bag(state=Bag(arms=[self.state(tick, jaw)]), cameras={"w": raw})

    @patch("throw_lab.placement.settled.asyncio.sleep")
    async def test_settled_wrist_rejects_repeats_changed_hold_motion_and_delay(
        self, sleep
    ):
        from unittest.mock import AsyncMock

        from .settled import SettledWrist

        rig = Bag(identity=Bag(wrist="w"), observation=AsyncMock())
        camera = SettledWrist(rig)
        before = self.state(10)
        rig.observation.side_effect = [
            self.observation(11, "black"),
            self.observation(12, "black"),
        ]
        with self.assertRaisesRegex(Unobserved, "Repeated"):
            await camera.wrist_frame(before)
        rig.observation.side_effect = [self.observation(11, "green", 0.7)]
        with self.assertRaisesRegex(Unobserved, "Arm changed"):
            await camera.wrist_frame(before)
        rig.observation.side_effect = [
            self.observation(11, "red"),
            self.observation(12, "blue"),
        ]
        with self.assertRaisesRegex(Unobserved, "view changed"):
            await camera.wrist_frame(before)
        rig.observation.side_effect = [self.observation(11, "white")]
        with (
            patch(
                "throw_lab.placement.settled.time.monotonic_ns",
                side_effect=[0, 3100000000, 4000000000],
            ),
            self.assertRaisesRegex(Unobserved, "Delayed"),
        ):
            await camera.wrist_frame(before)
        rig.observation.side_effect = [
            self.observation(11 + i, (120 + i,) * 3) for i in range(3)
        ]
        frame, meta = await camera.wrist_frame(before)
        self.assertEqual(len(meta["samples"]), 3)
        self.assertIsNone(meta["captured_at_unix_ns"])
        self.assertEqual(meta["samples"][-1]["received_monotonic_ns"], frame.stamp_ns)
        self.assertEqual(frame.images["wrist"].shape, (240, 320, 3))
        sleep.assert_any_await(3.1)

    async def test_local_pts_bracketed_by_matching_arm_samples(self):
        import base64
        from unittest.mock import AsyncMock

        from .bench_io import WristRig
        from .feedback import BenchFeedback, FeedbackUnavailable

        rig = WristRig(None, Bag(arm="arm", revision=2, wrist="w"))
        cam = rig.local_camera = UsbCamera("id", Mock(), role="wrist", preview=False)
        jpeg = base64.b64decode(self.observation(1, "blue").cameras["w"].jpeg_base64)
        cam.fresh = AsyncMock(
            side_effect=[Packet(i, "id", 100 + i, 110, 120, jpeg) for i in range(2)]
        )
        epoch = 1700000000000000000
        arm = Bag(
            state=AsyncMock(
                side_effect=[
                    self.state(epoch + i, 0.6 if i == 4 else 0.1) for i in range(1, 5)
                ]
            )
        )
        watch = BenchFeedback(
            arm,
            rig,
            Mock(),
            note=Mock(),
            confirm_session=AsyncMock(),
            review=AsyncMock(),
            validate=AsyncMock(),
        )
        state, frame = await watch.read("test", after_ns=epoch, camera=True)
        self.assertEqual(frame.stamp_ns, 100)
        self.assertEqual(state.sampled_unix_nano.root, epoch + 2)
        with self.assertRaisesRegex(FeedbackUnavailable, "changed"):
            await watch.read("test", camera=True)


class CloudTests(unittest.IsolatedAsyncioTestCase):
    @patch("throw_lab.placement.settled.SETTLE_SECONDS", 0)
    async def test_overhead_does_not_invent_capture_time(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import AsyncMock

        from .journal import Journal
        from .settled import SettledCloud
        from .test_cloud_camera import jpeg

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        cam = SettledCloud(None, None, "overhead", Journal(root / "test"))
        data = jpeg((160, 90))
        cam.fresh = AsyncMock(
            side_effect=[(i, 10 * i, 10 * i + 1, data) for i in range(1, 4)]
        )
        image = await cam.snapshot("test")
        self.assertEqual(image.shape, (1080, 1920, 3))
        self.assertIsNone(cam.last_exposure["captured_at_unix_ns"])
        self.assertEqual(cam.last_exposure["received_monotonic_ns"], 31)

    async def test_delayed_completion_discarded_before_use(self):
        from unittest.mock import AsyncMock
        from hebbian_rua.client.server_types import CameraJpeg
        from .settled import SettledCloud

        late = CameraJpeg(b"late", (1.0, 2.0), None)
        fresh = CameraJpeg(b"fresh", (1.0, 2.0), None)
        for recording in (None, []):
            client = Bag(
                camera_jpeg=AsyncMock(
                    side_effect=[
                        late,
                        fresh,
                        TimeoutError(),
                        TimeoutError(),
                        TimeoutError(),
                    ]
                )
            )
            cam = SettledCloud(client, None, "overhead", Mock())
            cam.recording = recording
            with (
                patch(
                    "throw_lab.placement.settled.time.monotonic_ns",
                    side_effect=[
                        0,
                        800000001,
                        900000000,
                        910000000,
                        920000000,
                        930000000,
                        940000000,
                    ],
                ),
                patch("throw_lab.placement.settled.asyncio.sleep"),
                self.assertRaisesRegex(Unobserved, "timed out"),
            ):
                await cam._read()
            if recording is None:
                self.assertEqual(cam.index, 1)
                self.assertEqual(cam.latest[3], b"fresh")
            else:
                self.assertEqual(client.camera_jpeg.await_count, 1)
                self.assertIsNone(cam.latest)
                self.assertEqual(recording, [])

    async def test_prompt_allows_camera_work_before_operator_reply(self):
        import os
        from .stationary import confirm_workspace

        for reply, expected in (("START", True), ("", False), ("RESET", False)):
            read, write = os.pipe()
            with (
                os.fdopen(read) as reader,
                os.fdopen(write, "w") as writer,
                patch("sys.stdin", reader),
                patch(
                    "builtins.input",
                    side_effect=AssertionError("Blocking terminal input"),
                ),
                patch("builtins.print"),
                patch("throw_lab.placement.stationary.asyncio.sleep") as pause,
            ):
                prompt = asyncio.create_task(confirm_workspace("offline"))
                loop = asyncio.get_running_loop()
                advanced = loop.create_future()
                loop.call_soon(advanced.set_result, True)
                await advanced
                self.assertFalse(prompt.done())
                writer.write(reply + "\n")
                writer.flush()
                self.assertEqual(await asyncio.wait_for(prompt, 1), expected)
                if expected:
                    pause.assert_awaited_once_with(3)
                else:
                    pause.assert_not_awaited()

    async def test_overhead_rejects_repeat_and_clock_switch(self):
        from unittest.mock import AsyncMock

        from hebbian_rua.client.server_types import CameraJpeg

        from .settled import SettledCloud

        frame = CameraJpeg(b"first", (1.0, 2.0), None)
        for follow in (frame, CameraJpeg(b"second", (2.0, 3.0), 1)):
            client = Bag(
                camera_jpeg=AsyncMock(
                    side_effect=[frame, CameraJpeg(b"middle", (1.0, 2.0), None), follow]
                )
            )
            cam = SettledCloud(client, None, "overhead", Mock())
            with self.assertRaises(Unobserved):
                await cam._read()

    @patch("throw_lab.placement.stationary.run_bench")
    def test_cloud_start_requires_explicit_flag(self, run):
        from .stationary import main

        with patch("sys.stderr"):
            for args in (
                ["--cloud"],
                ["--cloud", "--s"],
                ["--cloud", "--start", "--preflight"],
                ["--cloud", "--start", "--wrist", "id"],
            ):
                with self.assertRaises(SystemExit):
                    main(args)
        run.assert_not_called()
        main(["--cloud", "--preflight"])
        self.assertFalse(run.call_args.args[0].start)
