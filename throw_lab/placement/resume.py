"""Continue one verified interrupted empty-hand cup survey. Never repeat the pickup."""

import json
import math

from hebbian_rua.client.contract.server_api import ArmState

from ..trials.vision import Unobserved
from .bench import BenchPlacement, wrist
from .bench_sdk import BenchSession
from .servo import CupMove, Fix
from .station import Pose, Start, Station
from .wrist_rim import detect_wrist_rim


class OccupiedPlacement(BenchPlacement):
    async def execute(self):
        frame = await self.ctrl.observe("resume_survey")
        self.original_opening = self.ctrl.feedback.gripper_opening
        initial = await self.fixed("survey_target")
        self.require(
            "Selected cup still registered",
            math.dist(initial.center_px, self.saved["rim_px"]) <= 12,
        )
        for i in range(2):
            if i:
                frame = await self.ctrl.observe("occupied_repeat", span_ns=160000000)
            fit = detect_wrist_rim(wrist(frame))
            self.require(
                "Occupied cup has fresh matching rim",
                fit.status == "observed"
                and math.dist(fit.center, self.station.wrist_rim_px) <= 8
                and abs(fit.radius_px - self.station.wrist_radius_px) <= 9,
            )
            self.survey_frame = frame
        q = tuple(self.ctrl.feedback.measured_joints)
        s = self.station
        move = CupMove.from_survey(
            self.ctrl.goals, s.withdraw_confirm, q, s.withdraw_confirm.held_q
        )
        self.fix = Fix(initial.center_px, move, fit.center, fit.radius_px, q)
        self.delivery_pose = move.goal(self.ctrl.goals, s.transfer_center)
        self.inspection_pose = Pose(
            q=self.last_goal, speed=s.withdraw_confirm.speed, held_tool_m=self.ctrl.tool
        )
        self.log.event(
            "resume_survey",
            "occupied_cup",
            operator_confirmed=True,
            stamp_ns=self.survey_frame.stamp_ns,
            delivery_q=self.delivery_pose.q,
        )
        await self.select(
            "survey_cup",
            {
                "empty_jaws": True,
                "selected_cup_visible": True,
                "fresh_registered_view": True,
                "occupied_cup_allowed": True,
                "action": "Confirm the repeated survey of the selected occupied cup before pickup. Occupancy count may remain unknown.",
            },
        )
        await self.leave_survey()
        return await self.place_from_survey(initial, self.ctrl.frame)


class SurveyContinuation(BenchSession):
    async def continue_once(self, source):
        if Station.load(source / "station.json").key != self.station.key:
            raise Unobserved("Wrong station")
        rows = list(map(json.loads, (source / "events.jsonl").read_text().splitlines()))
        report = json.loads((source / "result.json").read_text())
        if (
            report["final_stage"] != "survey_repeat"
            or report["jobs"] != report["verified_jobs"]
            or report["pick_verified"]
            or report["issue"] != "Check failed - Stable view inside cup before pickup"
            or any(e["stage"] == "close" for e in rows)
        ):
            raise Unobserved("No interrupted empty survey to continue")
        state = next(
            e["feedback"]
            for e in rows
            if e["event"] == "state" and e["stage"] == "inspection"
        )
        self.expected = Start.measured(self.station, ArmState.model_validate(state))
        self.prior_job = report["last_accepted_job"]
        if self.expected.mode != "holding" or not self.expected.rest:
            raise Unobserved("No saved hold")
        self.app = OccupiedPlacement(
            self.ctrl,
            self.app.camera,
            self.station,
            maps=self.app.maps,
            driver=self.app.tools.driver,
        )
        self.app.saved = next(e for e in rows if e["event"] == "registered")
        self.app.last_goal = next(
            e["action"]["goal"]["joints"]
            for e in rows
            if e["stage"] == self.app.saved["stage"] and e["event"] == "request"
        )
        self.log.event(
            "resume", "previous", source=source.name, last_job=self.prior_job
        )
        await self.run(self.expected)

    async def preflight(self):
        current = await self.client.get_session()
        if current and current.phase.state != "ended":
            raise Unobserved("Another session is active")
        run = await self.client.inspect_run(self.prior_job)
        if (
            run.phase.state != "completed"
            or run.steps[0][0].record.command_id != self.expected.command_id
        ):
            raise Unobserved("Cannot reconcile the survey")
        state = await self.ctrl.arm.state()
        if not self.expected.matches(self.station, state):
            raise Unobserved("The previous hold changed")
        fresh, _ = await self.view(
            "resumed_hold", int(state.sampled_unix_nano.root), disabled=False
        )
        self.preflight_ok = True
        self.needs_rehearsal = True
        return fresh
