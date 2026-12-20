"""Read-only recovery for a bench session. Never submit or repeat an operation."""

import asyncio
import re
import time

from hebbian_rua import HttpError
from hebbian_rua.client.contract.server_api import ArmMode, ControllerKind

from ..trials.jobs import ready
from ..trials.vision import Unobserved
from .bench_io import ObservationGap
from .decisions import SimpleDecisions

# Per-read timeouts release stuck transports. Recovery itself has no deadline.
STALE = re.compile(r"No feedback for \d+\.\d s; the arm's state is not live")
READ_ERRORS = (TimeoutError, ConnectionError, HttpError)


class FeedbackUnavailable(RuntimeError):
    """No verified continuation. In particular, do not invoke empty-hand return."""


def command_id(state):
    return state.last_command.command_id if state.last_command else None


def stamp(state):
    return int(state.sampled_unix_nano.root) if state.sampled_unix_nano else 0


def read_error(exc):
    if isinstance(exc, HttpError):
        if exc.status not in (408, 502, 503, 504):
            raise exc
        return f"http_{exc.status}"
    if isinstance(exc, ObservationGap):
        return str(exc)
    return type(exc).__name__


def http_issue(error):
    """Log an allowlisted RUA category only. Response bodies can contain secrets."""
    for text, category in (
        ("Waiting for fresh feedback from the assigned controller", "feedback_pending"),
        ("Waiting for the current controller configuration", "controller_pending"),
        ("Recording is unavailable", "recorder_unavailable"),
        ("recorder could not start", "recorder_unavailable"),
        ("session did not start because it cannot be saved", "session_storage_failed"),
        ("Resolve the controller fault", "controller_fault"),
    ):
        if text in error.body:
            return category
    return "http_error"


def same_hold(before, now):
    return (
        before.mode == now.mode
        and before.revision == now.revision
        and command_id(before) == command_id(now)
        and before.rest_pose == now.rest_pose
        and SimpleDecisions.pose(before.measured_joints, now.measured_joints)
        and SimpleDecisions.jaw_opened(before.gripper_opening, now.gripper_opening)
    )


def state_detail(state):
    if state is None:
        return {}
    return {
        "mode": state.mode.value,
        "sample_ns": stamp(state) or None,
        "revision": state.revision,
        "command_id": command_id(state),
        "last_phase": state.last_command.phase.kind if state.last_command else None,
        "active_command": state.active_command.command_id
        if state.active_command
        else None,
        "trip": bool(state.active_trip),
        "interlocked": bool(state.interlocks),
        "recovery_issue": bool(state.recovery_issue),
    }


class BenchFeedback:
    """Track one station and one connection, across SDK and paired HTTP reads."""

    def __init__(self, arm, rig, log, *, note, confirm_session, review, validate):
        self.arm, self.rig, self.log = arm, rig, log
        self.note = note
        self.confirm_session = confirm_session
        self.review = review
        self.validate = validate
        self.latest = None
        self.last_frame = 0

    async def wait_job(self, stage, handle):
        """An interrupted completion waiter has no authority to restart the job."""
        try:
            return await asyncio.wait_for(handle.wait(), 30)
        except READ_ERRORS as exc:
            reason = read_error(exc)
        self.log.event(stage, "wait_interrupted", job_id=handle.id, reason=reason)
        while True:
            try:
                run = await asyncio.wait_for(handle.status(), 3)
            except READ_ERRORS as exc:
                self.log.event(
                    stage, "inspection_failed", source="run", reason=read_error(exc)
                )
            else:
                if run.id != handle.id:
                    raise FeedbackUnavailable("RUA returned a different accepted job")
                self.log.event(
                    stage, "job_status", job_id=handle.id, phase=run.phase.state
                )
                if run.phase.state not in ("preparing", "dispatch_intent", "running"):
                    # check_result validates completion and the admitted goal.
                    return run
            await asyncio.sleep(1)

    async def check_session(self, report):
        while True:
            try:
                await asyncio.wait_for(self.confirm_session(), 4)
                return
            except READ_ERRORS as exc:
                report(read_error(exc), None, "session")
                await asyncio.sleep(1)

    async def check_idle(self):
        def waiting(reason, _state, source):
            self.log.event("preflight", "session_wait", source=source, reason=reason)

        await self.check_session(waiting)

    def _classify(self, state, mode, command, after):
        """Distinguish the two server freshness messages from actual arm faults."""
        self.note(state)
        ident = self.rig.identity
        if (
            state.arm != ident.arm
            or state.revision != ident.revision
            or state.controller != ControllerKind.ik
        ):
            raise FeedbackUnavailable("RUA arm, revision or controller changed")
        if state.active_trip or state.interlocks or state.recovery_issue:
            raise FeedbackUnavailable("RUA reports a trip, interlock or recovery issue")
        last = state.last_command
        if last and last.phase.kind == "outcome_unknown":
            raise FeedbackUnavailable(
                "RUA reports an unknown command outcome. No retry."
            )
        if state.active_command and (
            not command or state.active_command.command_id != command.command_id
        ):
            raise FeedbackUnavailable("Unexpected active RUA command")
        if state.fault:
            if state.mode == ArmMode.faulted:
                if state.fault == "No feedback from the arm yet":
                    return "controller_unavailable"
                if STALE.fullmatch(state.fault):
                    return "controller_sample_expired"
            raise FeedbackUnavailable("RUA reports an arm fault")
        if not stamp(state):
            raise FeedbackUnavailable("RUA omitted the arm sample timestamp")
        # RUA publishes state separately from job completion. A cached frame
        # can still describe the command that has just finished.
        if stamp(state) <= after:
            return "sample_not_advanced"
        if state.active_command:
            return "awaiting_matching_hold"
        if mode is not None and state.mode != mode:
            raise FeedbackUnavailable("Unexpected change in RUA power or motion state")
        if not ready(state) and not (
            state.mode == ArmMode.disabled
            and len(state.measured_joints or ()) == 5
            and state.gripper_opening is not None
        ):
            raise FeedbackUnavailable("RUA did not report an idle arm")
        if command and command_id(state) != command.command_id:
            raise FeedbackUnavailable("Feedback does not match the completed command")
        if last and (
            last.phase.kind != "finished"
            or last.phase.completion.outcome != "completed"
        ):
            raise FeedbackUnavailable("The last RUA command did not complete normally")
        return None

    async def _poll(self, stage, *, after, mode, command, camera, report):
        local = getattr(self.rig, "local_camera", None)
        if camera and local:
            # An arm sample newer than the command must arrive before we
            # establish the Mac PTS barrier. Never compare the two epochs.
            before, _ = await self._poll(
                stage,
                after=after,
                mode=mode,
                command=command,
                camera=False,
                report=report,
            )
            frame, metadata = await local.wrist_frame(before)
            state = await self._confirm(
                stage, before, report, after=local.last_arm_sample
            )
            frame.check(self.rig.calibration, self.last_frame)
            self.last_frame = frame.stamp_ns
            self.log.event(
                stage,
                "wrist_evidence",
                clock=self.rig.clock_domain,
                before_ns=stamp(before),
                after_ns=stamp(state),
                **metadata,
            )
            return state, frame
        started = time.monotonic()
        while True:
            state = raw = None
            try:
                if camera:
                    state, raw = await asyncio.wait_for(self.rig.paired(), 3)
                else:
                    state = await asyncio.wait_for(self.arm.state(), 2)
            except READ_ERRORS as exc:
                reason = read_error(exc)
            else:
                reason = self._classify(state, mode, command, after)
                if reason is None and camera:
                    if not raw.captured_at_unix_ns:
                        raise FeedbackUnavailable(
                            "RUA did not timestamp the wrist image"
                        )
                    if int(raw.captured_at_unix_ns) <= max(after, self.last_frame):
                        reason = "wrist_not_advanced"
                if reason is None:
                    frame = self.rig.decode_frame(raw) if camera else None
                    if frame:
                        frame.check(self.rig.calibration, max(after, self.last_frame))
                        self.last_frame = frame.stamp_ns
                    return state, frame
            # A few duplicate reads are normal on the 10 Hz SDK state stream.
            if (
                reason
                not in (
                    "sample_not_advanced",
                    "awaiting_matching_hold",
                    "wrist_not_advanced",
                )
                or time.monotonic() - started >= 1
            ):
                report(reason, state, "observation" if camera else "state")
                await asyncio.sleep(0.25)
            else:
                await asyncio.sleep(0.04)

    async def read(
        self,
        stage,
        *,
        after_ns=0,
        mode=ArmMode.holding,
        command=None,
        camera=False,
        point="observe",
        interrupted=False,
    ):
        """A gap invalidates all cached evidence, including a pre-submit decision."""
        anchor = self.latest
        after = max(after_ns, stamp(anchor) if anchor else 0)
        if command:
            after = max(after, int(command.phase.completion.finished_unix_nano))
        started = time.monotonic()
        reasons = []
        interruptions = 0
        last_notice = started

        def report(reason, state, source):
            nonlocal interruptions, last_notice
            interruptions += 1
            if reason in reasons and time.monotonic() - last_notice < 15:
                return
            last_notice = time.monotonic()
            self.log.event(
                stage,
                "feedback_change" if reasons else "feedback_gap",
                point=point,
                reason=reason,
                source=source,
                after_ns=after,
                command=command.command_id if command else None,
                last_job_id=self.log.last_job_id,
                **state_detail(state),
            )
            if reason not in reasons:
                reasons.append(reason)

        if interrupted:
            report("job_wait_interrupted", None, "job")
            self.log.event(stage, "wait_reconciled", job_id=self.log.last_job_id)
        try:
            if point == "before_submission" and getattr(self.rig, "local_camera", None):
                await self.rig.overhead.fresh()
                if self.rig.clock_domain == "mac_host_pts_ns":
                    await self.rig.local_camera.fresh()
            state, frame = await self._poll(
                stage,
                after=after,
                mode=mode,
                command=command,
                camera=camera,
                report=report,
            )
            if anchor and not command and not same_hold(anchor, state):
                raise FeedbackUnavailable(
                    "The last RUA hold, jaw or saved rest pose changed"
                )
            if (
                anchor
                and command
                and anchor.mode == state.mode == ArmMode.holding
                and anchor.rest_pose != state.rest_pose
            ):
                raise FeedbackUnavailable(
                    "RUA changed the saved rest pose across the job"
                )
            if reasons:
                while True:
                    # A session change can never be corrected by reconnecting
                    # a client or reissuing the last command.
                    await self.check_session(report)
                    generation = interruptions
                    state = await self._confirm(stage, state, report)
                    state, frame = await self._pair(stage, state, report)
                    if generation != interruptions:
                        continue
                    self.log.image("feedback_recovered", frame)
                    self.log.event(
                        stage,
                        "feedback_restored",
                        point=point,
                        reasons=reasons,
                        wait_s=time.monotonic() - started,
                        state=state.model_dump(mode="json"),
                    )
                    reviewed = await self.review(stage, point, state, frame, reasons)
                    # Require fresh evidence after inference. If the stream
                    # dropped again, discard this decision and start over.
                    await self.check_session(report)
                    state = await self._confirm(stage, state, report)
                    if camera or reviewed:
                        state, frame = await self._pair(stage, state, report)
                    if generation == interruptions:
                        if reviewed:
                            self.log.image("feedback_confirmed", frame)
                            await self.validate(stage, point, state, frame)
                            await self.check_session(report)
                            state = await self._confirm(stage, state, report)
                            if generation != interruptions:
                                continue
                        break
                self.log.event(
                    stage,
                    "feedback_reconciled",
                    point=point,
                    reviewed=reviewed,
                    sample_ns=stamp(state),
                    elapsed_s=time.monotonic() - started,
                    resubmitted=False,
                )
            self.latest = state
            return state, frame
        except (Exception, asyncio.CancelledError) as exc:
            self.log.event(
                stage,
                "feedback_unresolved",
                point=point,
                reasons=reasons,
                elapsed_s=time.monotonic() - started,
                error_type=type(exc).__name__,
            )
            if isinstance(exc, Unobserved):
                raise FeedbackUnavailable(str(exc)) from exc
            raise

    async def _confirm(self, stage, state, report, *, after=0):
        fresh, _ = await self._poll(
            stage,
            after=max(stamp(state), after),
            mode=state.mode,
            command=None,
            camera=False,
            report=report,
        )
        if not same_hold(state, fresh):
            raise FeedbackUnavailable("RUA changed the stationary hold during recovery")
        return fresh

    async def _pair(self, stage, state, report):
        fresh, frame = await self._poll(
            stage,
            after=stamp(state),
            mode=state.mode,
            command=None,
            camera=True,
            report=report,
        )
        if not same_hold(state, fresh):
            raise FeedbackUnavailable(
                "RUA wrist observation does not match the recovered hold"
            )
        return fresh, frame
