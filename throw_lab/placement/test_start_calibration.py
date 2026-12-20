"""Check measured-start rehearsal and the handoff after it."""

import unittest
from pathlib import Path
from types import SimpleNamespace as Bag
from unittest.mock import AsyncMock, Mock, patch

from hebbian_rua.client.contract.server_api import ArmMode, ControllerKind

from ..trials.vision import Unobserved
from .bench_sdk import BenchSession


class StartCalibrationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.session = BenchSession.__new__(BenchSession)
        self.session.station = Bag(
            key="bench",
            rest=(0.0,) * 5,
            rest_opening=0.13,
            identity=Bag(robot_id="test", arm="arm", revision=4),
        )
        self.session.app = Bag(
            upright=Bag(
                joints_rad=(1.0,) * 5,
                jaw_normalized=0.13,
                matches=Mock(return_value=False),
            ),
            grasp_only=True,
            fixed=AsyncMock(return_value=Bag(center_px=(0, 0))),
            survey_seed=Mock(return_value=(0, 0)),
        )
        self.session.ctrl = Bag()
        self.session.previous_return = None
        self.session.startup_home = None
        self.session.unknown_command = None
        self.session.watch_plate = True
        self.session.watch = AsyncMock()
        self.session.log = Mock(path=Path("local"))
        self.session.needs_rehearsal = True
        self.state = Bag(
            mode=ArmMode.holding,
            measured_joints=(0.1, 0.2, 0.3, 0.4, 0.5),
            gripper_opening=0.13,
            rest_pose=(0.0,) * 5,
            arm="arm",
            controller=ControllerKind.ik,
            active_command=None,
            active_trip=None,
            fault=None,
            interlocks=[],
            recovery_issue=None,
            model_dump=Mock(return_value={}),
            last_command=Bag(command_id="hold", phase=Bag(kind="finished")),
            revision=4,
            sampled_unix_nano=Bag(root="200"),
        )
        self.session.view = AsyncMock(return_value=(self.state, None))
        self.session.watch.read.return_value = (self.state, None)
        self.enterContext(patch("throw_lab.placement.bench_sdk.save"))
        self.rehearse = self.enterContext(
            patch(
                "throw_lab.placement.rehearsal.rehearse_reset",
                new_callable=AsyncMock,
            )
        )
        self.rehearse.return_value = True

    async def test_preflight_rehearses_a_changed_hold_only(self):
        self.assertIs(await self.session.preflight(), self.state)
        self.rehearse.assert_awaited_once()
        self.assertFalse(self.session.needs_rehearsal)
        self.state.measured_joints = self.session.station.rest
        await self.session.preflight()
        self.rehearse.assert_awaited_once()
        self.assertFalse(self.session.needs_rehearsal)

    async def test_unknown_disabled_start_cannot_become_a_return_pose(self):
        self.state.mode = ArmMode.disabled
        with self.assertRaisesRegex(Unobserved, "verified rehearsal"):
            await self.session.run()
        self.rehearse.assert_not_awaited()

    async def test_unknown_return_or_loaded_jaw_prevents_rehearsal(self):
        self.state.rest_pose = (0.6,) * 5
        with self.assertRaisesRegex(Unobserved, "Saved rest"):
            await self.session.preflight()
        self.state.rest_pose = self.session.station.rest
        self.state.gripper_opening = 0.08
        with self.assertRaisesRegex(Unobserved, "empty-jaw"):
            await self.session.preflight()
        self.rehearse.assert_not_awaited()

    async def test_small_jaw_drift_outside_empty_reference_stops(self):
        self.state.gripper_opening = 0.11
        self.session.view.return_value = (
            Bag(**(vars(self.state) | {"gripper_opening": 0.10})),
            None,
        )
        with self.assertRaisesRegex(Unobserved, "changed"):
            await self.session.calibrate_hold(self.state)
        self.assertTrue(self.session.needs_rehearsal)

    async def test_new_hold_rehearses_exact_pose_before_handoff(self):
        self.assertIs(await self.session.calibrate_hold(self.state), self.state)
        self.assertEqual(self.rehearse.await_args.args[1].q, self.state.measured_joints)
        self.assertEqual(self.rehearse.await_args.args[1].jaw, 0.13)
        self.session.watch.check_idle.assert_awaited_once()
        self.session.view.assert_awaited_once_with("reset_recheck", 200, disabled=False)
        self.assertFalse(self.session.needs_rehearsal)

    async def test_failed_route_cannot_clear_rehearsal(self):
        self.rehearse.return_value = False
        with self.assertRaisesRegex(Unobserved, "rehearsal"):
            await self.session.calibrate_hold(self.state)
        self.assertTrue(self.session.needs_rehearsal)
        self.session.view.assert_not_awaited()

    async def test_changed_hold_invalidates_rehearsal(self):
        for field, value in (
            ("measured_joints", (1.0,) * 5),
            ("last_command", Bag(command_id="other")),
            ("rest_pose", (1.0,) * 5),
            ("revision", 5),
            ("gripper_opening", 0.08),
        ):
            with self.subTest(field=field):
                self.session.view.return_value = (
                    Bag(**(vars(self.state) | {field: value})),
                    None,
                )
                with self.assertRaisesRegex(Unobserved, "changed"):
                    await self.session.calibrate_hold(self.state)
                self.assertTrue(self.session.needs_rehearsal)
