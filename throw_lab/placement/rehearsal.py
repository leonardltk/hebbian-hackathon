"""Check saved policy proposals through the private RUA controller in MuJoCo.

This is an empty-arm motion rehearsal. Its images cannot establish physical
retention. It does not open a real camera or read any live SDK configuration.
"""

import json
from pathlib import Path

from hebbian_rua.client.contract.server_api import ArmMode, JobGripper, JobMove

from ..trials.server import simulator
from .controller import Controller
from .decisions import SimpleDecisions
from .journal import save
from .motion import Goals, Mount
from .render import RenderRig, fixture
from .reset import Upright
from .sensors import TaskGeometry
from .servo import CupMove, pickup_view
from .simulation import MOUNT, Supported, Trial
from .station import Start, Station


def actions(proposals, station, seed=None, plate_seed=None):
    if proposals["station_key"] != station.key:
        raise ValueError("Proposals belong to a different station")
    stages = [p["stage"] for p in proposals["actions"]]
    required = [
        "locate",
        "align_center",
        "open",
        "approach",
        "lower_grip",
        "close",
        "lift_check",
        "carry_clear",
        "transfer_center",
        "release",
        "withdraw_confirm",
        "restore",
        "return_clear",
        "return_hover",
    ]
    if stages not in (required, required[:2] + ["align_roll"] + required[2:]):
        raise ValueError("Expected one complete stationary placement replay")
    survey = station.withdraw_confirm
    delivery = station.transfer_center
    goals = Goals()
    plate_poses = {}
    if plate_seed is not None:
        grip = min(
            station.grasps,
            key=lambda g: abs(
                g.lower_grip.q[4]
                - next(
                    p["action"]["goal"]["joints"][4]
                    for p in proposals["actions"]
                    if p["stage"] == "lower_grip"
                )
            ),
        )
        plate_poses = {
            "align_center": station.align_center,
            "align_roll": grip.roll,
            "approach": grip.approach,
            "lower_grip": grip.lower_grip,
            "lift_check": grip.lift_check,
        }
    if seed is not None:
        change = CupMove.from_offset(goals, delivery, seed)
        survey = change.goal(goals, survey, survey=True)
        delivery = change.goal(goals, delivery)
    for proposal in proposals["actions"]:
        data = proposal["action"]
        op = JobMove if data["kind"] == "move" else JobGripper
        action = op.model_validate(data)
        if proposal["stage"] in plate_poses:
            ref = plate_poses[proposal["stage"]]
            if ref is None:
                raise ValueError("The selected grasp has no roll reference")
            action = pickup_view(
                goals, ref, tuple(plate_seed), action.goal.joints[4] - ref.q[4]
            ).action()
        if seed is not None and proposal["stage"] == "transfer_center":
            action = delivery.action()
        if seed is not None and proposal["stage"] == "withdraw_confirm":
            action = survey.action()
        yield proposal["stage"], action
        if proposal["stage"] == "locate":
            yield "survey_clear", station.return_clear.action()
            yield "survey_cup", survey.action()
            yield "survey_return", station.return_clear.action()
            yield "survey_hover", station.return_hover.action()


async def rehearse(
    station, proposals: Path, output: Path, *, start=None, seed=None, plate_seed=None
):
    plan = list(actions(json.loads(proposals.read_text()), station, seed, plate_seed))
    if start and start.station_key != station.key:
        raise ValueError("Start belongs to a different station")
    log = Trial(output, "empty_arm")
    geo = TaskGeometry()
    plant = Supported(fixture(geo, (0.65, 0.4)), log)
    q, jaw = (start.q, start.jaw) if start else (station.rest, station.rest_opening)
    plant.initial_joints = (*q, 1.5 * jaw)
    plant.model.opt.gravity[:] = 0
    mount = Mount(
        MOUNT.endpoints,
        1.5 * station.open.opening,
        1.5 * station.close.opening,
        1.5 * station.release.opening,
        station.locate.q,
    )
    rig = RenderRig(plant, geo)
    issue = None
    stage = "setup"
    measured = {}
    parked = None
    save(
        output / "plan.json",
        {
            "type": "empty_arm",
            "station_key": station.key,
            "estimated_survey_offset_m": seed,
            "estimated_plate_offset_m": plate_seed,
            "observed_start": start.model_dump() if start else None,
            "jaw_calibration": "Simulator endpoints with the same normalized requests",
            "actions": [
                {"stage": s, "action": a.model_dump(mode="json")} for s, a in plan
            ],
        },
    )
    try:
        async with simulator(plant, output / "controller") as client:
            plant.reset_prop((0.7, -0.4), plant.variation)
            ctrl = Controller(client, "arm", rig, mount, log)
            await ctrl.observe("start")
            if not SimpleDecisions.pose(q, ctrl.feedback.measured_joints):
                raise ValueError(
                    "The simulated plant did not start from the observed pose"
                )
            with plant.lock:
                log.active = True
            try:
                for stage, action in plan:
                    await ctrl.act(stage, action)
                    if ctrl.reconcile:
                        await ctrl.observe(stage + "_reobserved")
                        ctrl.reconcile = False
                    measured[stage] = ctrl.tool
                if start and start.mode == "disabled":
                    stage = "simulated_park"
                    state = await ctrl.state()
                    result = await ctrl.arm.disable(expected_revision=state.revision)
                    log.event(
                        stage,
                        "power_outcome",
                        record=result.record.model_dump(mode="json"),
                    )
                    final = await ctrl.arm.state()
                    parked = bool(
                        result.completed
                        and final.mode == ArmMode.disabled
                        and final.last_command
                        and final.last_command.command_id == result.record.command_id
                    )
                    log.event(
                        stage,
                        "power_feedback",
                        matched=parked,
                        state=final.model_dump(mode="json"),
                    )
                    if not parked:
                        raise ValueError(
                            "RUA did not verify the normal simulated return"
                        )
            except Exception as exc:  # noqa: BLE001 - mark every failed rehearsal incomplete.
                issue = f"{type(exc).__name__}: {exc}"
                log.event(stage, "exception", reason=issue)
            finally:
                with plant.lock:
                    log.active = False
    finally:
        rig.close()
    checks = log.verify()
    success = (
        issue is None and len(measured) == len(plan) and checks["matched_samples"] > 0
    )
    return log.finish(
        mode="empty_arm_rehearsal",
        outcome="completed" if success else "incomplete",
        physical_commands=0,
        issue=issue,
        final_stage=stage,
        requested_jobs=len(plan),
        normal_return=parked,
        matched_samples=checks["matched_samples"],
        measured_tools_m=measured,
        scope="Real local RUA motion planner, empty simulated fingers, standard simulated jaw endpoints. No grip or landing test.",
    )


async def rehearse_reset(
    station: Station, start: Start, upright: Upright, output: Path
) -> bool:
    """Verify one direct reset in the private empty-arm simulator.

    The jaw must retain its measured opening. This checks the local controller
    and simulated joints, not physical clearance, support, or camera evidence.
    The simulator never parks or disables the arm after the move.
    """
    if start.station_key != station.key:
        raise ValueError("Start belongs to a different station")
    if upright.arm != station.identity.arm:
        raise ValueError("Upright reference belongs to a different arm")
    action = upright.action()
    log = Trial(output, "empty_arm")
    stage = "setup"
    issue = None
    rig = None
    matched_samples = 0
    completed = False
    save(
        output / "plan.json",
        {
            "type": "empty_arm_reset",
            "station_key": station.key,
            "observed_start": start.model_dump(mode="json"),
            "jaw_calibration": "Simulator endpoints with the same normalized requests",
            "actions": [{"stage": "reset", "action": action.model_dump(mode="json")}],
        },
    )
    try:
        geo = TaskGeometry()
        plant = Supported(fixture(geo, (0.65, 0.4)), log)
        plant.initial_joints = (*start.q, 1.5 * start.jaw)
        plant.model.opt.gravity[:] = 0
        mount = Mount(
            MOUNT.endpoints,
            1.5 * station.open.opening,
            1.5 * station.close.opening,
            1.5 * station.release.opening,
            station.locate.q,
        )
        rig = RenderRig(plant, geo)
        async with simulator(plant, output / "controller") as client:
            plant.reset_prop((0.7, -0.4), plant.variation)
            ctrl = Controller(client, "arm", rig, mount, log)
            stage = "start"
            await ctrl.observe(stage)
            if not (
                SimpleDecisions.pose(start.q, ctrl.feedback.measured_joints)
                and SimpleDecisions.jaw_opened(start.jaw, ctrl.feedback.gripper_opening)
            ):
                raise ValueError("The simulated plant did not match the measured start")
            with plant.lock:
                log.active = True
            try:
                stage = "reset"
                await ctrl.act(stage, action)
                if ctrl.reconcile:
                    await ctrl.observe("reset_reobserved")
                    ctrl.reconcile = False
                final = await ctrl.state()
                completed = bool(
                    SimpleDecisions.pose(upright.joints_rad, final.measured_joints)
                    and SimpleDecisions.jaw_opened(start.jaw, final.gripper_opening)
                )
                log.event(
                    stage,
                    "reset_feedback",
                    matched=completed,
                    joints_rad=final.measured_joints,
                    jaw_normalized=final.gripper_opening,
                )
                if not completed:
                    raise ValueError("The simulated reset did not match its target")
            finally:
                with plant.lock:
                    log.active = False
        stage = "audit"
        checks = log.verify()
        matched_samples = checks["matched_samples"]
        completed = bool(
            completed
            and matched_samples > 0
            and log.counts["accepted"] == log.counts["verified"] == 1
        )
    except Exception as exc:  # noqa: BLE001 - failed checks never authorize a reset.
        issue = f"{type(exc).__name__}: {exc}"
        completed = False
        log.event(stage, "exception", reason=issue)
    finally:
        if rig is not None:
            rig.close()
    log.finish(
        mode="empty_arm_reset_rehearsal",
        outcome="completed" if completed else "incomplete",
        physical_commands=0,
        issue=issue,
        final_stage=stage,
        requested_jobs=1,
        normal_return=None,
        matched_samples=matched_samples,
        scope="Private local RUA planner and empty simulated fingers. No physical clearance, support, grip, or camera verification. No automatic park.",
    )
    return completed
