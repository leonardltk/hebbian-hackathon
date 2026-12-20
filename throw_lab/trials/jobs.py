"""Validate RUA jobs and match their completion to fresh measured arm state."""

import asyncio
import itertools
import math
import time
from uuid import uuid4

from hebbian_rua import Job
from hebbian_rua.client.contract.server_api import (
    ArmMode,
    ControllerKind,
    JobGripper,
    JobMove,
    JobStep,
)


def close(a, b):
    return (
        a is not None and b is not None and math.isclose(a, b, abs_tol=1e-9, rel_tol=0)
    )


def same_joints(a, b):
    return (
        a is not None
        and b is not None
        and len(a) == len(b) == 5
        and all(close(x, y) for x, y in zip(a, b, strict=True))
    )


def check_plan(artifact, arm, action):
    """Refuse a structural change to the release or the commanded endpoint."""
    if artifact.compiled.arms != [arm] or len(artifact.compiled.steps) != 1:
        raise RuntimeError("Unexpected compiled arm or step count")
    step = artifact.compiled.steps[0]
    if step.kind != "single_arm" or step.arm != arm:
        raise RuntimeError("Expected one compiled SO-101 command")
    op = step.op
    if not close(op.max_joint_speed, action.max_joint_speed):
        raise RuntimeError("RUA changed the requested speed cap")
    if not isinstance(action, JobMove):
        if op.kind != "gripper" or not close(op.opening, action.gripper_opening):
            raise RuntimeError("RUA changed the requested jaw position")
        return
    expected = "continuous_move" if action.waypoints else "direct_move"
    if (
        op.kind != expected
        or op.goal.kind != "joints"
        or not same_joints(op.goal.joints, action.goal.joints)
        or op.gripper_opening != action.gripper_opening
    ):
        raise RuntimeError("RUA changed the move goal")
    if action.waypoints:
        if len(op.waypoints) != 1 or len(action.waypoints) != 1:
            raise RuntimeError("Expected a single release waypoint")
        actual, requested = op.waypoints[0], action.waypoints[0]
        if (
            actual.at.kind != "joints"
            or not same_joints(actual.at.joints, requested.at.joints)
            or not close(actual.gripper_opening, requested.gripper_opening)
        ):
            raise RuntimeError("RUA changed the release waypoint")


def check_result(result, arm, action, compilation_id, *, jaw_endpoints=(0.0, 1.5)):
    if result.phase.state != "completed":
        failure = getattr(result.phase, "failure", None)
        stops = getattr(failure, "stop_required_waypoint_indices", None)
        if stops is not None:
            indices = [index.root for index in stops]
            raise RuntimeError(
                f"RUA requires a stop at waypoints {indices}. Revalidate the swing before use."
            )
        raise RuntimeError(f"RUA run {result.id} did not complete: {result.phase}")
    if (
        not compilation_id
        or result.compilation_id != compilation_id
        or result.arms != [arm]
        or len(result.steps) != 1
        or len(result.steps[0]) != 1
        or result.steps[0][0].arm != arm
    ):
        raise RuntimeError("Completed run does not match the submitted job")
    rec = result.steps[0][0].record
    if rec.phase.kind != "finished" or rec.phase.completion.outcome != "completed":
        raise RuntimeError(f"Controller did not finish command {rec.command_id}")
    admitted = rec.command
    if not close(admitted.joint_speed, action.max_joint_speed):
        raise RuntimeError("Controller changed the speed cap")
    if isinstance(action, JobMove):
        if (
            admitted.kind != "move"
            or admitted.path_limited
            or admitted.pose_limited
            or not same_joints(admitted.destination_joints, action.goal.joints)
        ):
            raise RuntimeError("Controller limited or adjusted the requested goal")
        achieved = rec.phase.achieved
        if not achieved or not achieved.joints or len(achieved.joints) != 5:
            raise RuntimeError("Missing achieved joint measurements")
    else:
        # RUA maps normalized requests to that arm's calibrated endpoints.
        # The simulation profile and discovered hardware can differ.
        closed, opened = jaw_endpoints
        requested = action.gripper_opening
        angle = closed if requested == 0 else opened if requested == 1 else None
        if 0 < requested < 1 and closed is not None and opened is not None:
            angle = closed + requested * (opened - closed)
        if admitted.kind != "gripper" or not close(
            admitted.target_angle_radians, angle
        ):
            raise RuntimeError(
                "Jaw calibration is missing or differs from the admitted target"
            )
    return rec


def ready(state):
    return (
        state.mode == ArmMode.holding
        and state.controller == ControllerKind.ik
        and not state.active_command
        and not state.active_trip
        and not state.fault
        and not state.interlocks
        and not state.recovery_issue
        and state.measured_joints is not None
        and state.gripper_opening is not None
        and state.sampled_unix_nano is not None
    )


async def wait_held(arm, command):
    """The job response and the measured state arrive on different streams."""
    finished = int(command.phase.completion.finished_unix_nano)
    async with asyncio.timeout(2):
        while True:
            state = await arm.state()
            if (
                state.active_trip
                or state.interlocks
                or state.fault
                or state.recovery_issue
                or state.mode not in (ArmMode.holding, ArmMode.moving)
                or (
                    state.active_command
                    and state.active_command.command_id != command.command_id
                )
            ):
                raise RuntimeError(
                    f"Unexpected arm state after {command.command_id}: {state.mode}"
                )
            if (
                ready(state)
                and state.last_command
                and state.last_command.command_id == command.command_id
                and int(state.sampled_unix_nano.root) > finished
            ):
                return state
            await asyncio.sleep(0.02)


async def diagnose(client, arm, operation_id, handle, log):
    """Record what is known without assuming that a disconnect cancelled motion."""
    checks = {"arm": arm.state}
    if handle:
        checks["run"] = handle.status
    else:
        checks["operation"] = lambda: client.get_operation(operation_id)
    for name, read in checks.items():
        try:
            observation = await asyncio.wait_for(read(), 2)
        except Exception as exc:  # noqa: BLE001 - preserve the original failure on an unavailable transport
            log("inspection_failed", source=name, detail=type(exc).__name__)
        else:
            log("inspection", source=name, value=observation.model_dump(mode="json"))


def split_stops(action: JobMove, indices: list[int]):
    """Rebuild a rejected, unexecuted path for review. Never resubmit it here.

    At a required stop, finish the affected segment and settle. Preserve the
    absolute reference schedule as offsets from the new segments. A jaw event
    at the stop becomes its own job and requires explicit release revalidation.
    """
    if (
        not indices
        or sorted(set(indices)) != indices
        or any(
            type(i) is not int or not 0 <= i < len(action.waypoints) for i in indices
        )
    ):
        raise ValueError("Unexpected stop indices")
    times = [p.at_seconds for p in action.waypoints] + [action.at_seconds]
    if any(t is not None for t in times) and (
        None in times
        or any(not math.isfinite(t) for t in times)
        or any(b <= a for a, b in itertools.pairwise(times))
    ):
        raise ValueError("Cannot split an inconsistent reference schedule")
    offset = 0.0
    first = 0
    result = []

    def local(at):
        return None if at is None else at - offset

    for end in [*indices, len(action.waypoints)]:
        stop = action.waypoints[end] if end < len(action.waypoints) else None
        via = [
            p.model_copy(update={"at_seconds": local(p.at_seconds)})
            for p in action.waypoints[first:end]
        ]
        result.append(
            action.model_copy(
                update={
                    "goal": stop.at if stop else action.goal,
                    "at_seconds": local(times[end]),
                    "waypoints": via,
                    "gripper_opening": action.gripper_opening if first == 0 else None,
                }
            )
        )
        if stop and stop.gripper_opening is not None:
            result.append(
                JobGripper(
                    gripper_opening=stop.gripper_opening,
                    max_joint_speed=action.max_joint_speed,
                )
            )
        offset = times[end] or 0.0
        first = end + 1
    return result


async def run_checked(
    client,
    arm,
    stage,
    action,
    record,
    event,
    *,
    required_cameras=(),
    expected_revision=None,
    jaw_endpoints=(0.0, 1.5),
    purpose="Capsule throw",
    reconcile_wait=False,
    expected_command_id=None,
    min_sample_ns=None,
    feedback=None,
):
    """Compile, submit once, persist the run ID, and verify the resulting hold."""

    def log(kind, **fields):
        event(stage, kind, **fields)

    source = Job(steps=[JobStep(arms={arm.name: action})])
    started = time.monotonic()
    answer = await client.compile_job(source)
    log(
        "compilation",
        elapsed_s=time.monotonic() - started,
        plan=answer.model_dump(mode="json"),
    )
    if answer.kind != "compiled":
        raise RuntimeError(f"RUA rejected {stage}: {answer}")
    artifact = answer.artifact
    check_plan(artifact, arm.name, action)
    if feedback is None:
        state = await arm.state()
    else:
        state, _ = await feedback.read(stage, point="before_submission")
    if not ready(state):
        raise RuntimeError(f"Arm is not ready for {stage}")
    if min_sample_ns is not None and int(state.sampled_unix_nano.root) < min_sample_ns:
        raise RuntimeError(f"Feedback predates the observation for {stage}")
    if expected_revision is not None and state.revision != expected_revision:
        raise RuntimeError(f"Arm revision changed since the observation for {stage}")
    if expected_command_id is not None and (
        not state.last_command or state.last_command.command_id != expected_command_id
    ):
        raise RuntimeError(f"Last command changed since the observation for {stage}")
    operation_id = uuid4()
    log(
        "submission",
        operation_id=str(operation_id),
        revision=state.revision,
        compilation_id=artifact.compilation_id,
        sampled_ns=state.sampled_unix_nano.root,
    )
    handle = None
    try:
        started = time.monotonic()
        handle = await client.start_compiled_job_execution(
            artifact.compilation_id,
            expected_revisions={arm.name: state.revision},
            purpose=f"{purpose} - {stage}",
            operation_id=operation_id,
            required_cameras=required_cameras,
        )
        log("accepted", job_id=handle.id, elapsed_s=time.monotonic() - started)
        if feedback is not None:
            result = await feedback.wait_job(stage, handle)
        else:
            try:
                result = await asyncio.wait_for(handle.wait(), 30)
            except (TimeoutError, ConnectionError) as exc:
                if not reconcile_wait:
                    raise
                # A waiter can disconnect after acceptance. Never submit a second job.
                log("wait_interrupted", job_id=handle.id, reason=type(exc).__name__)
                result = await asyncio.wait_for(handle.status(), 2)
                log("inspection", source="run", value=result.model_dump(mode="json"))
        record(stage, result)
        if result.id != handle.id:
            raise RuntimeError("Unexpected job identity")
        failure = getattr(result.phase, "failure", None)
        stops = getattr(failure, "stop_required_waypoint_indices", None)
        if stops and isinstance(action, JobMove):
            indices = [index.root for index in stops]
            log("stop_required", job_id=result.id, waypoint_indices=indices)
            steps = split_stops(action, indices)
            # Only this one-step job failed. Prepare the replacement for review.
            # No job with modified release semantics is automatically submitted.
            revised = Job(steps=[JobStep(arms={arm.name: step}) for step in steps])
            preview = await client.compile_job(revised)
            log(
                "stop_preview",
                job_id=result.id,
                submitted=False,
                requires_release_review=True,
                plan=preview.model_dump(mode="json"),
            )
        command = check_result(
            result,
            arm.name,
            action,
            artifact.compilation_id,
            jaw_endpoints=jaw_endpoints,
        )
        wait_start = time.monotonic()
        if feedback is None:
            held = await wait_held(arm, command)
        else:
            held, _ = await feedback.read(
                stage,
                command=command,
                point="after_completion",
                interrupted=feedback.log.interrupted,
            )
        completion = command.phase.completion
        log(
            "verified",
            job_id=result.id,
            command_id=command.command_id,
            execution_s=(
                int(completion.finished_unix_nano) - int(command.accepted_unix_nano)
            )
            * 1e-9,
            verification_s=time.monotonic() - wait_start,
            held_ns=held.sampled_unix_nano.root,
            measured_joints=held.measured_joints,
            gripper_opening=held.gripper_opening,
        )
        return command
    except (Exception, asyncio.CancelledError) as exc:
        log(
            "interrupted",
            detail=type(exc).__name__
            if feedback is not None
            else f"{type(exc).__name__}: {exc}",
        )
        await diagnose(client, arm, operation_id, handle, log)
        raise
