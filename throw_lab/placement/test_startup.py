"""Test the startup return without a controller or camera."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Bag
from unittest.mock import AsyncMock, Mock, patch

from hebbian_rua.client.contract.server_api import ArmMode, ControllerKind

from ..trials.vision import Unobserved
from .journal import Journal
from .startup import startup_reset


class StartupTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.station = Bag(
            identity=Bag(arm="arm", profile="station", revision=3),
            rest=(0.0,) * 5,
            rest_opening=0.13,
        )
        self.log = Journal(
            Path(self.enterContext(tempfile.TemporaryDirectory())) / "startup"
        )
        self.client = Mock(get_session=AsyncMock(return_value=None), state=AsyncMock())
        self.disable = AsyncMock()
        self.client.arm.return_value.disable = self.disable
        self.enterContext(patch("sys.stdin.isatty", return_value=True))
        self.answer = self.enterContext(patch("builtins.input", return_value="RESET"))
        self.enterContext(patch("builtins.print"))

    def sample(self, n, powered=False, command="stop"):
        return Bag(
            robot="station",
            arms=[
                Bag(
                    arm="arm",
                    revision=3,
                    controller=ControllerKind.ik,
                    mode=ArmMode.holding if powered else ArmMode.disabled,
                    active_command=None,
                    active_trip=None,
                    interlocks=[],
                    fault=None,
                    recovery_issue=None,
                    measured_joints=[0.1 if powered else 0.0] * 5,
                    gripper_opening=0.13,
                    rest_pose=self.station.rest if powered else None,
                    sampled_unix_nano=Bag(root=str(n)),
                    last_command=Bag(command_id=command, phase=Bag(kind="finished")),
                    model_dump=Mock(return_value={}),
                )
            ],
        )

    async def start(self, *states):
        self.client.state.side_effect = states
        await startup_reset(self.client, self.station, None, self.log)

    async def test_confirm_disabled_without_moving(self):
        await self.start(self.sample(1), self.sample(2))
        self.disable.assert_not_awaited()
        self.answer.assert_not_called()
        self.assertTrue((self.log.path / "reset-home.json").is_file())

    async def test_stop_on_fault_or_unknown_home(self):
        for key, value in [
            ("fault", "bus"),
            ("active_trip", True),
            ("rest_pose", [1.0] * 5),
            ("revision", 4),
        ]:
            first = self.sample(1, True)
            setattr(first.arms[0], key, value)
            with self.subTest(key=key), self.assertRaises(Unobserved):
                await self.start(first)
        self.disable.assert_not_awaited()

    async def test_ownership_and_hold_must_still_match(self):
        with self.assertRaises(Unobserved):
            await self.start(self.sample(1, True), self.sample(2, True, "other"))
        self.client.get_session.return_value = Bag(phase=Bag(state="active"))
        with self.assertRaises(Unobserved):
            await self.start()
        self.disable.assert_not_awaited()

    async def test_cancel(self):
        self.answer.return_value = ""
        with self.assertRaises(Unobserved):
            await self.start(self.sample(1, True))
        self.disable.assert_not_awaited()

    async def test_one_normal_return(self):
        self.disable.return_value = Bag(
            completed=True,
            record=Bag(
                command_id="return",
                phase=Bag(completion=Bag(finished_unix_nano="3")),
                model_dump=Mock(return_value={}),
            ),
        )
        await self.start(
            self.sample(1, True), self.sample(2, True), self.sample(4, command="return")
        )
        self.disable.assert_awaited_once_with(expected_revision=3)

    async def register_samples(self, states, answer="REGISTER", height=0.012):
        self.client.state.side_effect = states
        self.answer.side_effect = iter(
            [answer] if not isinstance(answer, list) else answer
        )
        self.register = AsyncMock()
        with (
            patch("throw_lab.placement.motion.Goals") as goals,
            patch("asyncio.sleep", new_callable=AsyncMock),
        ):
            goals.return_value.position.return_value = (0, 0, height)
            return await startup_reset(
                self.client, self.station, None, self.log, register=self.register
            )

    async def test_registered_return_uses_only_disabled_samples(self):
        self.disable.return_value = Bag(
            completed=True,
            record=Bag(
                command_id="return",
                phase=Bag(completion=Bag(finished_unix_nano="3")),
                model_dump=Mock(return_value={}),
            ),
        )
        states = [self.sample(1, True), self.sample(2, True)] + [
            self.sample(i, command="return") for i in range(4, 8)
        ]
        for state in states[2:]:
            state.arms[0].gripper_opening = 0.08
        final, moved = await self.register_samples(states, ["RESET", "REGISTER"])
        self.assertTrue(moved)
        self.assertEqual(final.mode, ArmMode.disabled)
        self.register.assert_awaited_once_with(states[-2].arms[0])
        self.disable.assert_awaited_once_with(expected_revision=3)

    async def test_changed_disabled_home_needs_confirmation_and_stability(self):
        for kind in ("cancel", "raised", "drift", "command", "powered", "late"):
            states = [self.sample(i) for i in range(1, 6)]
            for state in states:
                state.arms[0].gripper_opening = 0.08
            if kind == "drift":
                states[3].arms[0].measured_joints[0] = 0.02
            if kind == "command":
                states[2].arms[0].last_command.command_id = "new"
            if kind == "powered":
                states[2].arms[0].mode = ArmMode.holding
            if kind == "late":
                states[-1].arms[0].gripper_opening = 0.1
            with self.subTest(kind=kind), self.assertRaises(Unobserved):
                # Each launch writes to a separate evidence directory.
                self.log = Journal(self.log.path.parent / kind)
                await self.register_samples(
                    states,
                    "" if kind == "cancel" else "REGISTER",
                    0.3 if kind == "raised" else 0.012,
                )
            if kind != "late":
                self.register.assert_not_awaited()
            self.assertFalse((self.log.path / "reset-home.json").exists())
        self.disable.assert_not_awaited()

    async def test_never_resubmit_on_lost_reply(self):
        self.disable.side_effect = ConnectionError()
        with self.assertRaises(ConnectionError):
            await self.start(self.sample(1, True), self.sample(2, True))
        self.disable.assert_awaited_once()
        self.assertFalse((self.log.path / "reset-home.json").exists())


class ExternalCameraTests(unittest.IsolatedAsyncioTestCase):
    async def test_missing_feed_requires_explicit_selection_and_registered_view(self):
        from .bench_sdk import BenchSession

        bench = BenchSession.__new__(BenchSession)
        bench.workspace_name = "overhead"
        bench.external_workspace = None
        bench.usb_wrist = False
        bench.station = Bag(
            identity=Bag(
                robot_id="robot",
                serial="serial",
                arm="arm",
                wrist="wrist",
                wrist_id="id",
            )
        )
        check = AsyncMock()
        bench.rig = Bag(
            workspace=Bag(verify_external=check), required_cameras=("wrist", "overhead")
        )
        session = Bag(
            robot_id="robot",
            recording="r",
            clients=[Bag(disconnected_unix_nano=None)],
            devices=[
                Bag(kind="arm", name="arm", adapter_serial="serial"),
                Bag(kind="camera", name="wrist", camera_id="id"),
            ],
        )
        with self.assertRaises(Unobserved):
            await bench.match_recording(session)
        bench.external_workspace = "overhead"
        await bench.match_recording(session)
        check.assert_awaited_once_with(bench.rig, bench.station)
        check.side_effect = Unobserved("registration")
        with self.assertRaisesRegex(Unobserved, "registration"):
            await bench.match_recording(session)
        session.devices[1].camera_id = "different"
        with self.assertRaisesRegex(Unobserved, "Session ownership"):
            await bench.match_recording(session)

    async def test_landmarks_and_inventory_are_required(self):
        from .settled import SettledCloud

        ident = Bag(profile="robot", wrist="wrist")
        robot = Bag(robot="robot", cameras=[Bag(name="overhead", available=True)])
        client = Mock(describe_robot=AsyncMock(return_value=robot))
        cam = SettledCloud(client, ident, "overhead", Mock())
        rig = Mock(
            observation=AsyncMock(
                return_value=Bag(
                    cameras={
                        "overhead": Bag(jpeg_base64="YQ==", captured_at_unix_ns=None)
                    }
                )
            )
        )
        station = Bag(identity=ident, registration=())
        with (
            patch("throw_lab.placement.settled.calibrated_image"),
            patch(
                "throw_lab.placement.settled.registration_score", side_effect=[0.9, 0.7]
            ),
        ):
            await cam.verify_external(rig, station)
            with self.assertRaises(Unobserved):
                await cam.verify_external(rig, station)
            robot.cameras[0].available = False
            with self.assertRaises(Unobserved):
                await cam.verify_external(rig, station)
