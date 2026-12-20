"""Check reset gating with local doubles; these tests do not run the simulator."""

import json
import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from types import SimpleNamespace as Bag
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

from . import rehearsal
from .reset import Upright
from .station import Start


class ResetRehearsalChecks(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.output = Path(self.tmp.name) / "reset"
        self.station = Bag(
            key="station",
            identity=Bag(arm="physical-arm"),
            open=Bag(opening=0.8),
            close=Bag(opening=0.1),
            release=Bag(opening=0.9),
            locate=Bag(q=(0.0,) * 5),
        )
        self.start = Start(
            station_key="station",
            mode="disabled",
            command_id=None,
            q=(0.1, -0.3, 0.2, 0.4, 0.0),
            jaw=0.3,
            rest=None,
            revision=1,
        )
        self.upright = Upright(
            "physical-arm", 1, "reference", "1", (0.0,) * 5, 0.9, (0.0,) * 3, 0.2
        )
        self.initial = Bag(measured_joints=self.start.q, gripper_opening=self.start.jaw)
        self.final = Bag(
            measured_joints=self.upright.joints_rad, gripper_opening=self.start.jaw
        )
        self.plant = Bag(
            model=Bag(opt=Bag(gravity=np.zeros(3))),
            lock=Lock(),
            variation=Bag(),
            reset_prop=Mock(),
        )
        self.rig = Mock()
        self.ctrl = Bag(
            feedback=self.initial,
            observe=AsyncMock(),
            state=AsyncMock(side_effect=lambda: self.final),
            act=AsyncMock(side_effect=self.act),
            arm=Mock(),
            reconcile=False,
        )
        self.audit = {"matched_samples": 12}
        self.client = Mock()

    async def act(self, stage, action):
        self.log.counts["accepted"] += 1
        self.log.counts["verified"] += 1

    def controller(self, client, arm, rig, mount, log):
        self.log = log
        return self.ctrl

    @asynccontextmanager
    async def simulator(self, plant, output):
        yield self.client

    async def run_reset(self):
        with (
            patch.object(rehearsal, "fixture", return_value=Mock()),
            patch.object(rehearsal, "Supported", return_value=self.plant),
            patch.object(rehearsal, "RenderRig", return_value=self.rig),
            patch.object(rehearsal, "Controller", side_effect=self.controller),
            patch.object(rehearsal, "simulator", side_effect=self.simulator),
            patch.object(
                rehearsal.Trial,
                "verify",
                return_value=self.audit,
                side_effect=getattr(self, "audit_error", None),
            ),
        ):
            return await rehearsal.rehearse_reset(
                self.station, self.start, self.upright, self.output
            )

    async def test_direct_move_from_measured_start_preserves_jaw_without_parking(self):
        self.assertIs(await self.run_reset(), True)
        self.assertEqual(
            self.plant.initial_joints, (*self.start.q, 1.5 * self.start.jaw)
        )
        self.ctrl.act.assert_awaited_once_with("reset", self.upright.action())
        self.ctrl.arm.disable.assert_not_called()
        self.rig.close.assert_called_once()
        result = json.loads((self.output / "result.json").read_text())
        self.assertEqual(result["outcome"], "completed")
        self.assertEqual(result["physical_commands"], 0)
        self.assertIsNone(result["normal_return"])
        plan = json.loads((self.output / "plan.json").read_text())
        self.assertEqual(plan["observed_start"]["jaw"], self.start.jaw)
        self.assertEqual(len(plan["actions"]), 1)

    async def test_incorrect_initial_joints_or_jaw_prevent_any_move(self):
        for field, value in (("measured_joints", (1.0,) * 5), ("gripper_opening", 0.8)):
            with self.subTest(field=field):
                self.output = self.output.with_name(field)
                self.ctrl.feedback = Bag(
                    measured_joints=self.start.q, gripper_opening=self.start.jaw
                )
                setattr(self.ctrl.feedback, field, value)
                self.assertIs(await self.run_reset(), False)
                self.ctrl.act.assert_not_awaited()

    async def test_incorrect_final_joints_or_changed_jaw_fail(self):
        for field, value in (("measured_joints", (1.0,) * 5), ("gripper_opening", 0.8)):
            with self.subTest(field=field):
                self.output = self.output.with_name(field)
                self.final = Bag(
                    measured_joints=self.upright.joints_rad,
                    gripper_opening=self.start.jaw,
                )
                setattr(self.final, field, value)
                self.assertIs(await self.run_reset(), False)

    async def test_controller_failure_fails_and_closes_renderer(self):
        self.ctrl.act.side_effect = RuntimeError("controller unavailable")
        self.assertIs(await self.run_reset(), False)
        self.rig.close.assert_called_once()
        self.assertFalse(self.log.active)

    async def test_missing_trace_samples_fail(self):
        self.audit["matched_samples"] = 0
        self.assertIs(await self.run_reset(), False)

    async def test_missing_verified_job_fails(self):
        self.ctrl.act.side_effect = None
        self.assertIs(await self.run_reset(), False)

    async def test_trace_mismatch_fails(self):
        self.audit_error = ValueError("trace mismatch")
        self.assertIs(await self.run_reset(), False)
        result = json.loads((self.output / "result.json").read_text())
        self.assertIn("trace mismatch", result["issue"])

    async def test_wrong_station_or_arm_rejected_before_output_creation(self):
        self.station.key = "other"
        with self.assertRaisesRegex(ValueError, "different station"):
            await self.run_reset()
        self.assertFalse(self.output.exists())
        self.station.key = "station"
        self.station.identity.arm = "other"
        with self.assertRaisesRegex(ValueError, "different arm"):
            await self.run_reset()
        self.assertFalse(self.output.exists())

    async def test_existing_output_is_preserved(self):
        self.output.mkdir()
        marker = self.output / "keep.txt"
        marker.write_text("existing evidence")
        with self.assertRaises(FileExistsError):
            await self.run_reset()
        self.assertEqual(marker.read_text(), "existing evidence")
        self.ctrl.act.assert_not_awaited()
