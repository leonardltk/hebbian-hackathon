"""Explicit read-only preflight or one supervised standalone RUA placement."""

import asyncio
import base64
import json
import os
import subprocess
from contextlib import AsyncExitStack
from dataclasses import asdict
from pathlib import Path

from hebbian_rua import HttpError, RuaClient
from hebbian_rua.client.contract.server_api import ArmMode, HistoryQuery

from ..trials.jobs import ready
from ..trials.vision import Unobserved
from .bench import BenchPlacement
from .bench_cup import detect_cup
from .bench_evidence import BENCH_MODEL
from .bench_images import (
    BENCH,
    WRIST,
    calibrated_image,
    registration_score,
    support,
    workspace_pills,
)
from .bench_io import ExternalCamera, WristRig
from .cloud_camera import CloudCamera, MissingCaptureTime
from .continuous import wait_for_pill
from .controller import Controller
from .decisions import Outcome, SimpleDecisions
from .feedback import BenchFeedback, FeedbackUnavailable, command_id, http_issue
from .journal import Journal, save
from .react import AstraLoop
from .reset import Upright
from .station import Start, same_start

CLOUD = "https://api.hebbianrobotics.com/"


def credentials(use_cli):
    if use_cli:
        process = subprocess.run(
            ["rua", "auth", "token", "--api-url", CLOUD],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
            env={k: v for k, v in os.environ.items() if not k.startswith("OPENAI_")},
        )
        if process.returncode:
            raise RuntimeError("RUA CLI sign-in is unavailable")
        token = json.loads(process.stdout)["access_token"]
    else:
        token = os.environ.get("RUA_API_TOKEN")
    if not token or not token.strip():
        raise ValueError("Supply RUA_API_TOKEN or select the signed-in RUA CLI")
    return token


def reviewed_start(path, station):
    if not path:
        return None
    report = json.loads((path / "result.json").read_bytes())
    plan = json.loads((path / "plan.json").read_bytes())
    if (
        report.get("mode") != "empty_arm_rehearsal"
        or report.get("outcome") != "completed"
        or report.get("verified_jobs") != len(plan["actions"])
        or not report.get("matched_samples")
        or plan.get("station_key") != station.key
        or not plan.get("observed_start")
        or plan["actions"][0]
        != {
            "stage": "locate",
            "action": station.locate.action().model_dump(mode="json"),
        }
    ):
        raise ValueError("Rehearsal has no verified approach for this station")
    start = Start.model_validate(plan["observed_start"])
    if start.mode == "disabled" and report.get("normal_return") is not True:
        raise ValueError(
            "The disabled start requires a verified normal return in rehearsal"
        )
    return start


def match_session(session, ident, workspace=None, *, usb_wrist=False):
    active = [c for c in session.clients if c.disconnected_unix_nano is None]
    arms = [(d.name, d.adapter_serial) for d in session.devices if d.kind == "arm"]
    cameras = [
        (d.name, str(d.camera_id)) for d in session.devices if d.kind == "camera"
    ]
    if (
        str(session.robot_id) != ident.robot_id
        or not session.recording
        or len(active) != 1
        or arms != [(ident.arm, ident.serial)]
        or (not usb_wrist and (ident.wrist, ident.wrist_id) not in cameras)
        or (workspace and sum(name == workspace for name, _ in cameras) != 1)
    ):
        raise Unobserved("Session ownership, arm, camera or recording does not match")


class BenchSession:
    def __init__(
        self, client, camera, station, log, *, maps=None, driver=None, grasp_only=False
    ):
        self.client = client
        self.log = log
        self.station = station
        workspace = camera if isinstance(camera, CloudCamera) else None
        self.workspace_name = workspace.name if workspace else None
        self.external_workspace = None
        self.startup_home = None
        self.rig = WristRig(client, station.identity, workspace)
        self.usb_wrist = isinstance(
            getattr(camera, "wrist_camera", None), ExternalCamera
        )
        if getattr(camera, "settled_wrist", False) is True:
            from .settled import SettledWrist

            self.rig.local_camera = SettledWrist(self.rig)
            self.rig.clock_domain = "wrist_receipt_monotonic_ns"
        if self.usb_wrist:
            self.rig.required_cameras = ()
            self.rig.local_camera = camera.wrist_camera
            self.rig.clock_domain = "mac_host_pts_ns"
        if self.rig.local_camera:
            self.rig.overhead = camera
        self.ctrl = Controller(
            client, station.identity.arm, self.rig, station.mount, log
        )
        self.app = BenchPlacement(
            self.ctrl, camera, station, maps=maps, driver=driver, grasp_only=grasp_only
        )
        self.parked = False
        self.enabled = False
        self.enable_requested = False
        self.preflight_ok = False
        self.needs_rehearsal = False
        self.session_id = None
        self.return_after_ns = None
        self.return_job_id = None
        self.return_phase = None
        self.last_mode = None
        self.unknown_command = None
        self.connection = None
        self.watch_plate = False
        self.previous_return = None
        self.park_command = None
        self.confirm_raised = None
        self.return_kind = None
        self.parked_joints = None
        self.watch = BenchFeedback(
            self.ctrl.arm,
            self.rig,
            log,
            note=self.note_state,
            confirm_session=self.confirm_session,
            review=self.review_feedback,
            validate=self.validate_feedback,
        )
        self.ctrl.bench_feedback = self.watch

    async def match_recording(self, session):
        name = self.workspace_name
        if (
            self.external_workspace
            and self.external_workspace == name
            and not any(d.kind == "camera" and d.name == name for d in session.devices)
        ):
            # Browser feeds can be available to jobs without being part of
            # the recorded hardware composition. Verify both feeds directly.
            match_session(session, self.station.identity)
            if len(session.devices) != 2 or self.rig.required_cameras != (
                self.station.identity.wrist,
                name,
            ):
                raise Unobserved("Unexpected external camera configuration")
            await self.rig.workspace.verify_external(self.rig, self.station)
            return
        match_session(session, self.station.identity, name, usb_wrist=self.usb_wrist)

    async def confirm_session(self):
        """Check the original recording and client. Never acquire another session."""
        current = await self.client.get_session()
        if self.connection is None:
            if current and current.phase.state != "ended":
                raise FeedbackUnavailable(
                    "Another RUA session started during preflight"
                )
            return
        if (
            not current
            or current.phase.state != "active"
            or current.id != self.connection.id
            or current.recording != self.connection.recording
            or current.clients != self.connection.clients
            or current.devices != self.connection.devices
        ):
            raise FeedbackUnavailable(
                "RUA session, recording or client ownership changed"
            )
        await self.match_recording(current)
        self.log.event("recovery", "session_confirmed", session_id=current.id)

    async def review_feedback(self, stage, point, state, frame, reasons):
        if self.connection is None or stage == "parked":
            # Before handoff the full preflight and Astra start decision are
            # still required. After disable there is no next action to approve.
            return False
        if self.app.grasp_only:
            raise FeedbackUnavailable(
                "Active feedback gap in one-call mode. No automatic continuation."
            )
        await self.app.review_feedback(stage, point, state, frame, reasons)
        return True

    async def validate_feedback(self, stage, point, state, frame):
        await self.app.check_feedback_view(stage, point, state, frame)

    def note_state(self, state):
        self.last_mode = state.mode.value
        if state.last_command and state.last_command.phase.kind == "outcome_unknown":
            self.unknown_command = state.last_command.command_id

    async def view(self, stage, after_ns, *, disabled=True, command=None):
        with self.log.timed(stage, "capture"):
            state, frame = await self.watch.read(
                stage,
                after_ns=after_ns,
                camera=True,
                command=command,
                mode=ArmMode.disabled if disabled else ArmMode.holding,
                point="wrist",
            )
        if self.workspace_name or self.rig.local_camera:
            self.ctrl.frame = frame
        self.log.image(stage, frame)
        self.log.event(stage, "feedback", state=state.model_dump(mode="json"))
        self.note_state(state)
        return state, frame

    async def calibrate_hold(self, state):
        """Rehearse the measured hold without taking the physical session."""
        from .rehearsal import rehearse_reset

        start = Start.measured(self.station, state)
        self.log.event(
            "preflight", "reset_rehearsal", observed=start.model_dump(mode="json")
        )
        if not await rehearse_reset(
            self.station, start, self.app.upright, self.log.path / "reset-rehearsal"
        ):
            raise Unobserved("The upright reset failed its simulated rehearsal")
        await self.watch.check_idle()
        current, _ = await self.view(
            "reset_recheck", int(state.sampled_unix_nano.root), disabled=False
        )
        if not start.matches(self.station, current) or not SimpleDecisions.jaw_opened(
            self.station.rest_opening, current.gripper_opening
        ):
            raise Unobserved("The measured hold changed during the reset rehearsal")
        self.needs_rehearsal = False
        self.log.event("preflight", "reset_rehearsed", command_id=start.command_id)
        return current

    async def preflight(self):
        await self.watch.check_idle()
        initial, _ = await self.watch.read("preflight", mode=None, point="initial")
        self.note_state(initial)
        self.log.event(
            "preflight", "initial_feedback", state=initial.model_dump(mode="json")
        )
        disabled = initial.mode == ArmMode.disabled
        if self.startup_home:
            home, moved = self.startup_home
            if not Start.measured(self.station, home).matches(self.station, initial):
                raise FeedbackUnavailable("The arm changed after startup reset")
            if not self.app.upright:
                self.app.reset_verified = True
                self.app.reset_moved = moved
        if self.previous_return and (
            not disabled
            or command_id(initial) != self.previous_return["command"]
            or not SimpleDecisions.pose(
                self.previous_return["joints_rad"], initial.measured_joints
            )
        ):
            raise FeedbackUnavailable(
                "The previous normal return no longer matches RUA"
            )
        if not initial.sampled_unix_nano or (not disabled and not ready(initial)):
            raise Unobserved(
                "Expected an idle disabled arm or a measured stationary hold"
            )
        state, frame = await self.view(
            "preflight", int(initial.sampled_unix_nano.root), disabled=disabled
        )
        if command_id(state) != command_id(initial) or not SimpleDecisions.pose(
            initial.measured_joints, state.measured_joints
        ):
            raise Unobserved("The start pose changed during observation")
        if self.unknown_command:
            raise Unobserved(
                "Previous command outcome unknown. Inspect the run and the arm before another placement"
            )
        reset = self.app.upright
        known_start = same_start(self.station, state) or (
            reset and reset.matches(state)
        )
        self.needs_rehearsal = not (known_start and (disabled or reset is not None))
        if not SimpleDecisions.jaw_opened(
            self.station.rest_opening, state.gripper_opening
        ):
            raise Unobserved(
                "The measured jaw differs from the empty-jaw station reference"
            )
        if not disabled and (
            not state.rest_pose
            or not (
                SimpleDecisions.pose(self.station.rest, state.rest_pose)
                or (reset and SimpleDecisions.pose(reset.joints_rad, state.rest_pose))
            )
        ):
            raise Unobserved("Saved rest pose does not match the station")
        self.ctrl.stage = "preflight"
        rim = await self.app.fixed("preflight")
        seed = self.app.survey_seed(rim)
        self.log.event(
            "preflight",
            "proposed_survey",
            empty_jaw_seed_m=seed,
            center_px=rim.center_px,
        )
        if not (self.app.grasp_only and self.watch_plate):
            _, plate = self.app.inspect(frame)
            external = await self.app.camera.snapshot("plate_start")
            patch = support(external)
            self.app.require(
                "Purple support visible in at least one view",
                patch.fragment() or len(plate.candidates) == 1,
                center_px=patch.center_px,
                visible_area_px=patch.visible_area_px,
                size_px=patch.size_px,
            )
            self.app.note_support("preflight", patch)
            self.log.event(
                "preflight",
                "proposed_plate_search",
                empty_jaw_seed_m=self.app.plate_seed(patch.center_px),
                center_px=patch.center_px,
                partial=not patch.on_table(patch.center_px),
            )
        if self.needs_rehearsal and reset and not disabled:
            state = await self.calibrate_hold(state)
        save(
            self.log.path / "start.json",
            Start.measured(self.station, state).model_dump(),
        )
        self.preflight_ok = True
        self.log.event(
            "preflight",
            "ready",
            robot_id=self.station.identity.robot_id,
            arm=state.arm,
            mode=state.mode.value,
            rim_px=rim.center_px,
            revision=state.revision,
            requires_rehearsal=self.needs_rehearsal,
            expected_rest_rad=state.measured_joints if disabled else state.rest_pose,
        )
        return state

    async def acquire(self, stack, first):
        """Recheck the initial pose and image before each session request."""
        baseline = Start.measured(self.station, first)

        async def ready_to_start():
            return await self.app.authorize_start(first, watch_plate=self.watch_plate)

        async def refresh_idle():
            nonlocal first
            await self.watch.check_idle()
            first, self.ctrl.frame = await self.watch.read(
                "preflight", mode=first.mode, point="waiting_for_pill", camera=True
            )
            if not baseline.matches(self.station, first):
                raise FeedbackUnavailable(
                    "The start changed while waiting for the next pill"
                )

        while True:
            if self.app.tools.required_model:
                await wait_for_pill(ready_to_start, refresh_idle)
                if self.app.grasp_only:
                    await refresh_idle()
            if not baseline.matches(self.station, first):
                raise FeedbackUnavailable(
                    "The start changed while waiting for the next pill"
                )
            self.ctrl.stage = "session_start"
            self.log.event("session_start", "session_request", recording=True)
            try:
                session = await stack.enter_async_context(
                    self.client.session(
                        client="Supervised standalone stationary placement", record=True
                    )
                )
                return first, session
            except (ConnectionError, TimeoutError) as error:
                self.log.event(
                    "session_start",
                    "session_wait",
                    source="session_request",
                    reason=type(error).__name__,
                )
            except HttpError as error:
                reason = http_issue(error)
                self.log.event(
                    "session_start",
                    "session_refused",
                    status=error.status,
                    reason=reason,
                )
                if error.status not in (408, 502, 503, 504) and not (
                    error.status == 409
                    and reason
                    in (
                        "feedback_pending",
                        "controller_pending",
                        "recorder_unavailable",
                    )
                ):
                    raise
            # A lost response is inconclusive. Do not join an existing session.
            # No power or motion has been requested at this checkpoint.
            await asyncio.sleep(3)
            await self.watch.check_idle()
            first, _ = await self.watch.read(
                "session_start",
                mode=first.mode,
                camera=True,
                point="session_refused",
            )
            self.ctrl.stage = "preflight"

    async def run(self, rehearsed=None):
        first = await self.preflight()
        disabled = first.mode == ArmMode.disabled
        if self.needs_rehearsal and (
            not rehearsed or not rehearsed.matches(self.station, first)
        ):
            self.preflight_ok = False
            self.log.event(
                "preflight",
                "start_mismatch",
                observed=Start.measured(self.station, first).model_dump(mode="json"),
                reviewed=rehearsed.model_dump(mode="json") if rehearsed else None,
                enable_requested=False,
            )
            if (
                disabled
                and rehearsed
                and rehearsed.mode == "holding"
                and SimpleDecisions.pose(rehearsed.q, first.measured_joints)
            ):
                raise Unobserved(
                    "RUA reports disabled at the raised start. Enabling here would "
                    "replace the low return pose with the raised pose."
                )
            raise Unobserved("The current start does not match a verified rehearsal")
        expected_rest = first.measured_joints if disabled else first.rest_pose
        self.return_kind = (
            "low"
            if SimpleDecisions.pose(self.station.rest, expected_rest)
            else "upright"
        )
        if self.previous_return and self.return_kind != self.previous_return["kind"]:
            raise FeedbackUnavailable("The normal return changed between cycles")
        if self.return_kind == "upright":
            reset = self.app.upright
            if not reset or not SimpleDecisions.pose(reset.joints_rad, expected_rest):
                raise FeedbackUnavailable("Unrecognized return pose")
            if not self.previous_return:
                if not self.confirm_raised or not await self.confirm_raised(
                    reset.tool_m
                ):
                    raise Unobserved(
                        "Upright return and support were not confirmed at the bench"
                    )
                # The operator may have needed time to check the bench.
                await self.watch.check_idle()
                confirmed, _ = await self.view(
                    "return_confirmation",
                    int(first.sampled_unix_nano.root),
                    disabled=disabled,
                )
                if not Start.measured(self.station, first).matches(
                    self.station, confirmed
                ):
                    raise FeedbackUnavailable(
                        "Arm state changed during return confirmation"
                    )
                first = confirmed
            self.log.event(
                "preflight",
                "upright_return_confirmed",
                continued_cycle=bool(self.previous_return),
                normal_disable_only=True,
            )
        self.app.return_kind = self.return_kind
        self.log.event(
            "preflight",
            "return_reference",
            kind_of_return=self.return_kind,
            source="enable_pose" if disabled else "rua_saved_rest",
            expected_rest_rad=expected_rest,
            jaw_normalized=first.gripper_opening,
        )
        async with AsyncExitStack() as stack:
            first, session = await self.acquire(stack, first)
            if session.phase.state != "active":
                raise FeedbackUnavailable("RUA did not confirm an active session")
            await self.match_recording(session)
            self.connection = session
            self.session_id = session.model_dump(mode="json")["id"]
            save(self.log.path / "session.json", session.model_dump(mode="json"))
            try:
                self.ctrl.stage = "confirmed_start"
                start, _ = await self.view(
                    "confirmed_start",
                    int(first.sampled_unix_nano.root),
                    disabled=disabled,
                )
                if not Start.measured(self.station, first).matches(self.station, start):
                    raise Unobserved("The start state changed during the handoff")
                if self.app.grasp_only:
                    # Session acquisition can take time. Check the full view again
                    # before enable or the first command of an existing hold.
                    await self.app.authorize_start(start, watch_plate=False)
                if self.rig.local_camera:
                    await self.confirm_session()
                    start, _ = await self.watch.read(
                        "confirmed_start", mode=start.mode, point="before_submission"
                    )
                    if not Start.measured(self.station, first).matches(
                        self.station, start
                    ):
                        raise FeedbackUnavailable("Arm changed during workspace checks")
                if disabled:
                    self.ctrl.stage = "enable"
                    self.last_mode = None
                    self.log.event("enable", "power_request", revision=start.revision)
                    self.enable_requested = True
                    result = await self.ctrl.arm.enable(
                        expected_revision=start.revision
                    )
                    self.log.event(
                        "enable",
                        "power_outcome",
                        record=result.record.model_dump(mode="json"),
                    )
                    if not result.completed:
                        raise Unobserved("RUA did not complete enable")
                    self.log.last_id = result.record.command_id
                    self.log.hold_ns = int(
                        result.record.phase.completion.finished_unix_nano
                    )
                else:
                    self.log.event(
                        "handoff",
                        "existing_hold",
                        command_id=command_id(start),
                        rest_pose=start.rest_pose,
                    )
                    self.log.last_id = command_id(start)
                    self.log.hold_ns = int(start.sampled_unix_nano.root)
                self.enabled = True
                self.ctrl.stage = "handoff"
                hold, _ = await self.watch.read(
                    "handoff",
                    after_ns=self.log.hold_ns,
                    command=result.record if disabled else None,
                    point="stationary_start",
                )
                if (
                    command_id(hold) != self.log.last_id
                    or not hold.rest_pose
                    or not SimpleDecisions.pose(hold.rest_pose, expected_rest)
                    or not SimpleDecisions.pose(
                        start.measured_joints, hold.measured_joints
                    )
                    or not SimpleDecisions.jaw_opened(
                        start.gripper_opening, hold.gripper_opening
                    )
                ):
                    raise Unobserved(
                        "Measured hold or saved rest pose differs from startup"
                    )
                try:
                    await self.app.execute()
                except Unobserved as exc:
                    if not await self.app.return_empty(exc):
                        raise
                if not self.app.home_ready:
                    raise Unobserved("Return clearance pose was not verified")
                self.ctrl.stage = "park"
                state = await self.ctrl.state()
                if not state.rest_pose or tuple(state.rest_pose) != tuple(
                    hold.rest_pose
                ):
                    raise Unobserved("Saved rest pose changed")
                self.return_after_ns = str(state.sampled_unix_nano.root)
                self.last_mode = None
                self.log.event("park", "power_request", revision=state.revision)
                result = await self.ctrl.arm.disable(expected_revision=state.revision)
                self.log.event(
                    "park",
                    "power_outcome",
                    record=result.record.model_dump(mode="json"),
                )
                if not result.completed:
                    raise Unobserved("Normal return did not complete")
                final, _ = await self.view(
                    "parked",
                    int(result.record.phase.completion.finished_unix_nano),
                    command=result.record,
                )
                if (
                    command_id(final) != result.record.command_id
                    or not SimpleDecisions.pose(hold.rest_pose, final.measured_joints)
                    or not SimpleDecisions.jaw_opened(
                        self.app.original_opening, final.gripper_opening
                    )
                ):
                    raise Unobserved(
                        "Disabled state could not be matched to the return"
                    )
                self.parked = True
                self.park_command = command_id(final)
                self.parked_joints = tuple(final.measured_joints)
                self.enabled = False
                self.ctrl.stage = "parked"
            except (Exception, asyncio.CancelledError):
                await self.inspect()
                raise

    async def inspect_return(self):
        """Find RUA's separate rehome job, which the disable response can omit."""
        if not self.session_id or not self.return_after_ns:
            return
        try:
            async with asyncio.timeout(4):
                history = await self.client.search_history(
                    HistoryQuery(
                        robot_id=self.station.identity.robot_id,
                        session_ids=[self.session_id],
                        from_unix_nano=self.return_after_ns,
                    )
                )
                if (
                    history.truncated
                    or len(history.jobs) != 1
                    or history.jobs[0].session_id != self.session_id
                    or history.jobs[0].robot_id != self.station.identity.robot_id
                ):
                    self.log.event(
                        "inspection",
                        "return_unmatched",
                        matches=len(history.jobs),
                        truncated=history.truncated,
                    )
                    return
                job_id = history.jobs[0].run_id
                self.log.event("inspection", "return_candidate", job_id=job_id)
                run = await self.client.inspect_run(job_id)
                data = run.model_dump(mode="json")
                if data["id"] != job_id or data["requested_steps"] != [
                    {"arms": {self.station.identity.arm: {"kind": "rehome"}}}
                ]:
                    self.log.event("inspection", "return_unmatched", job_id=job_id)
                    return
                self.return_job_id = job_id
                self.return_phase = data["phase"]["state"]
                for step in data["steps"]:
                    for item in step:
                        if item["record"]["phase"]["kind"] == "outcome_unknown":
                            self.unknown_command = item["record"]["command_id"]
                self.log.event("inspection", "return_job", job_id=job_id, job=data)
        except Exception as exc:  # noqa: BLE001 - keep the original fault and preserve independent feedback.
            self.log.event(
                "inspection", "return_unavailable", error_type=type(exc).__name__
            )

    async def inspect(self):
        # Never repeat a job after an uncertain result or park through an
        # unverified grasp. A disconnect does not stop an accepted motion.
        self.log.event(
            self.ctrl.stage,
            "supervision_required",
            last_job_id=self.log.last_job_id,
            detail="No retry. Inspect the physical support and RUA state before recovery.",
        )
        if self.log.last_job_id:
            try:
                run = await asyncio.wait_for(
                    self.client.inspect_run(self.log.last_job_id), 2
                )
                self.log.event("inspection", "job", job=run.model_dump(mode="json"))
            except Exception as exc:  # noqa: BLE001 - still obtain current feedback if history is unavailable.
                self.log.event(
                    "inspection", "job_unavailable", error_type=type(exc).__name__
                )
        try:
            state = await asyncio.wait_for(self.ctrl.arm.state(), 2)
            self.note_state(state)
            self.log.event(
                "inspection", "state", feedback=state.model_dump(mode="json")
            )
            if state.mode == ArmMode.disabled:
                self.enabled = False
            elif ready(state):
                self.enabled = True
                if not self.rig.local_camera:
                    fresh, frame = await self.rig.read(
                        int(state.sampled_unix_nano.root)
                    )
                    self.log.image("inspection", frame)
                    self.log.event(
                        "inspection",
                        "observation",
                        matched=command_id(state) == command_id(fresh),
                    )
                self.log.event(
                    "inspection", "operator_review", stage_of_failure=self.ctrl.stage
                )
        except Exception as exc:  # noqa: BLE001 - inspection is best effort after a failed job.
            self.log.event("inspection", "unavailable", error_type=type(exc).__name__)
        await self.inspect_return()


def diagnose_untimed(log, station, observation):
    """Keep untimed views separate from all motion and placement evidence."""
    arm = observation.state.arms[0]
    jaw = arm.gripper_opening
    issues = []
    if jaw is None or not SimpleDecisions.jaw_opened(station.rest_opening, jaw):
        issues.append("Measured jaw opening differs from the empty-jaw reference.")
    for name, frame in observation.cameras.items():
        wrist = name == station.identity.wrist
        role = "wrist" if wrist else "workspace"
        filename = f"diagnostic-{role}.jpg"
        try:
            jpeg = base64.b64decode(frame.jpeg_base64, validate=True)
            image = calibrated_image(jpeg, WRIST if wrist else BENCH)
            (log.path / filename).write_bytes(jpeg)
            log.event(
                "setup",
                "diagnostic_image",
                camera=name,
                file=filename,
                captured_at_unix_ns=frame.captured_at_unix_ns,
                retrieved_between_unix_seconds=frame.retrieved_between_unix_seconds,
            )
            if wrist:
                continue
            score = registration_score(image, station.registration)
            rim = detect_cup(image)
            log.event(
                "setup",
                "diagnostic_workspace",
                registration_score=score,
                rim_status=rim.status,
                center_px=rim.center_px,
                axes_px=rim.axes_px,
            )
            if score < 0.85:
                issues.append("Fixed workspace landmarks do not match.")
            if not rim.usable or not station.rim.same_scale(rim):
                issues.append("Cup rim does not match the registered view.")
            centers = workspace_pills(image, support(image))
            log.event("setup", "diagnostic_capsules", centers_px=centers)
            if not centers:
                issues.append(
                    "Cannot verify one or two separate capsules on the plate."
                )
        except Unobserved as exc:
            issues.append(str(exc))
        except (OSError, ValueError) as exc:
            issues.append(f"Cannot check the {role} image ({type(exc).__name__}).")
    log.event(
        "setup",
        "diagnostic_feedback",
        mode=arm.mode.value,
        jaw_normalized=jaw,
        expected_jaw=station.rest_opening,
        issues=issues,
    )
    return issues


async def bench(
    station,
    output: Path,
    *,
    robot,
    selector,
    helper,
    cloud_cameras=True,
    usb_inputs=None,
    settled_cloud=False,
    external_workspace=None,
    execute=False,
    supervised=False,
    use_cli=False,
    maps=None,
    driver=None,
    grasp_only=False,
    rehearsal=None,
    resume_occupied=None,
    progress=None,
    preview=False,
    watch_plate=False,
    previous_return=None,
    upright_reference=None,
    confirm_raised=None,
    workspace=None,
):
    if external_workspace and (not settled_cloud or selector != external_workspace):
        raise ValueError(
            "External workspace needs the selected stationary cloud camera"
        )
    if settled_cloud or usb_inputs is not None:
        if (
            cloud_cameras != settled_cloud
            or (settled_cloud and usb_inputs is not None)
            or resume_occupied
            or previous_return
            or watch_plate
            or (execute and not grasp_only)
        ):
            raise ValueError("Select one camera source for a single new placement")
        if usb_inputs is not None:
            from .usb import check_inputs

            check_inputs(*usb_inputs)
    if not robot or robot != station.identity.robot_id:
        raise ValueError("The explicitly selected robot must match the station")
    if execute and not supervised:
        raise ValueError(
            "Execution requires a supervised handoff and workspace clearance"
        )
    if execute and (not isinstance(driver, AstraLoop) or driver.model != BENCH_MODEL):
        raise ValueError("The physical application requires the GPT-6.3 Astra API")
    if grasp_only and (
        not execute
        or resume_occupied
        or workspace is None
        or (previous_return and (not watch_plate or workspace.reference is None))
    ):
        raise ValueError(
            "One-call mode requires a supervised placement from a verified start"
        )
    if maps:
        maps.validate_for(station)
    rehearsed = reviewed_start(rehearsal, station)
    reset = (
        Upright.load(upright_reference, station, rehearsed)
        if upright_reference
        else None
    )
    mode = "supervised_bench" if execute else "read_only_bench"
    log = Journal(output, progress=progress)
    save(output / "station.json", station.model_dump())
    if reset:
        save(output / "upright-reference.json", asdict(reset))
    if maps:
        save(output / "registrations.json", maps.model_dump())
    log.event(
        "setup",
        "mode",
        mode=mode,
        grasp_only=grasp_only,
        supervised=supervised,
        robot_id=robot,
        external_selector=selector,
        camera_transport="settled_cloud"
        if settled_cloud
        else ("usb_with_settled_wrist" if usb_inputs[1] is None else "direct_usb")
        if usb_inputs
        else "rua_cloud"
        if cloud_cameras
        else "legacy_usb",
    )
    session = None
    diagnostic_mode = None
    issue = None
    cancelled = False
    try:
        token = credentials(use_cli)
        async with RuaClient(CLOUD, robot=robot, bearer_token=token) as client:
            startup_home = None
            if execute and not resume_occupied and previous_return is None:
                from .startup import startup_reset

                startup_home = await startup_reset(client, station, reset, log)
            if settled_cloud:
                from .settled import SettledCloud

                source = SettledCloud(
                    client,
                    station.identity,
                    selector,
                    log,
                    preview=helper if preview else None,
                )
            elif usb_inputs:
                from .usb import open_inputs

                source = open_inputs(usb_inputs, log, preview=preview)
            elif cloud_cameras:
                source = CloudCamera(
                    client,
                    station.identity,
                    selector,
                    log,
                    preview=helper if preview else None,
                )
            else:
                source = ExternalCamera(
                    helper, selector, log, preview=preview, wait_for_device=watch_plate
                )
            async with source as camera:
                from .resume import SurveyContinuation

                kind = SurveyContinuation if resume_occupied else BenchSession
                session = kind(
                    client,
                    camera,
                    station,
                    log,
                    maps=maps,
                    driver=driver,
                    grasp_only=grasp_only,
                )
                session.startup_home = startup_home
                session.external_workspace = external_workspace
                session.watch_plate = watch_plate
                session.previous_return = previous_return
                session.app.upright = reset
                session.app.workspace = workspace
                session.confirm_raised = confirm_raised
                if execute and resume_occupied:
                    await session.continue_once(resume_occupied)
                elif execute:
                    await session.run(rehearsed)
                else:
                    await session.preflight()
    except (Exception, asyncio.CancelledError) as exc:  # noqa: BLE001 - persist an operator verdict on all exits.
        # Avoid logging authenticated transport details or raw model exceptions.
        cancelled = isinstance(exc, asyncio.CancelledError)
        if isinstance(exc, MissingCaptureTime) and session is None:
            diagnostic_mode = exc.observation.state.arms[0].mode.value
            findings = diagnose_untimed(log, station, exc.observation)
            issue = "\n".join([str(exc), *findings])
        elif isinstance(exc, HttpError):
            issue = f"RUA HTTP {exc.status} ({http_issue(exc)})"
            log.event(
                session.ctrl.stage if session else "setup",
                "http_error",
                status=exc.status,
                reason=http_issue(exc),
            )
        else:
            issue = (
                str(exc)
                if isinstance(exc, (Unobserved, FeedbackUnavailable))
                else type(exc).__name__
            )
        log.event("supervision", "exception", reason=issue)
    report = (
        session.app.report()
        if session
        else {"outcome": Outcome.UNKNOWN, "final_stage": "setup"}
    )
    return log.finish(
        **report,
        mode=mode,
        cancelled=cancelled,
        watch_plate=watch_plate,
        park_command=session.park_command if session else None,
        parked_joints_rad=session.parked_joints if session else None,
        return_kind=session.return_kind if session else None,
        previous_return=previous_return,
        issue=issue or (session.app.aborted if session else None),
        task_issue=session.app.aborted if session else None,
        last_observed_mode=session.last_mode if session else diagnostic_mode,
        unknown_command=session.unknown_command if session else None,
        return_job_id=session.return_job_id if session else None,
        return_phase=session.return_phase if session else None,
        preflight_passed=bool(session and session.preflight_ok),
        requires_rehearsal=bool(session and session.needs_rehearsal),
        enable_requested=bool(session and session.enable_requested),
        parked=bool(session and session.parked),
        needs_operator_review=bool(
            diagnostic_mode is not None
            or session
            and (
                session.enabled
                or session.enable_requested
                or session.unknown_command
                or session.last_mode == "faulted"
            )
            and not session.parked
        ),
        last_accepted_job=log.last_job_id,
    )
