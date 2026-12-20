"""Supervised normal return before a fresh physical run."""

import asyncio
import sys

from hebbian_rua.client.contract.server_api import ArmMode, ControllerKind

from ..trials.jobs import ready
from ..trials.vision import Unobserved
from .decisions import SimpleDecisions
from .feedback import command_id, same_hold, stamp
from .journal import save
from .station import same_start


async def startup_reset(client, station, upright, log):
    ident = station.identity

    async def idle():
        session = await client.get_session()
        if session and session.phase.state != "ended":
            raise Unobserved("Another session owns the arm. Startup reset stopped.")

    async def read(after=0):
        async with asyncio.timeout(12):
            while True:
                robot = await client.state()
                if robot.robot != ident.profile or [a.arm for a in robot.arms] != [
                    ident.arm
                ]:
                    raise Unobserved("Wrong robot or arm for startup reset")
                state = robot.arms[0]
                if (
                    state.revision != ident.revision
                    or state.controller != ControllerKind.ik
                    or state.active_trip
                    or state.interlocks
                    or state.recovery_issue
                    or state.active_command
                    or (
                        state.last_command
                        and state.last_command.phase.kind == "outcome_unknown"
                    )
                ):
                    raise Unobserved("Arm changed or requires recovery before reset")
                if state.fault == "No feedback from the arm yet" or (
                    not state.fault and stamp(state) <= after
                ):
                    await asyncio.sleep(0.2)
                    continue
                if (
                    state.fault
                    or not state.measured_joints
                    or state.gripper_opening is None
                ):
                    raise Unobserved("Cannot verify arm feedback for reset")
                return state

    def at_home(state):
        return same_start(station, state) or (upright and upright.matches(state))

    await idle()
    first = await read()
    save(log.path / "reset-start.json", first.model_dump(mode="json"))
    if first.mode == ArmMode.disabled:
        if not at_home(first):
            raise Unobserved(
                "Arm disabled away from the registered start. Check pose and empty jaws."
            )
        final = await read(stamp(first))
        if not same_hold(first, final) or not at_home(final):
            raise Unobserved("Disabled start changed during reset check")
        moved = False
    else:
        if (
            not ready(first)
            or not first.rest_pose
            or not (
                SimpleDecisions.pose(station.rest, first.rest_pose)
                or (
                    upright
                    and SimpleDecisions.pose(upright.joints_rad, first.rest_pose)
                )
            )
        ):
            raise Unobserved(
                "Startup reset requires a stationary hold with a registered return pose"
            )
        if not sys.stdin.isatty():
            raise Unobserved("Powered reset requires an operator at the terminal")
        print("Reset opens the jaws, returns to the saved pose and turns off torque.")
        print(
            "Verify empty jaws, exclusive control, path clearance, support at power-off and local stop."
        )
        print("Saved joints (rad)", first.rest_pose, flush=True)
        if (
            input("Type RESET to return, or press Return to cancel > ").strip()
            != "RESET"
        ):
            raise Unobserved("Startup reset cancelled before motion")
        arm = client.arm(ident.arm)
        await idle()
        current = await read(stamp(first))
        if not ready(current) or not same_hold(first, current):
            raise Unobserved("Hold changed before reset")
        log.event("startup", "normal_disable_requested", revision=current.revision)
        result = await arm.disable(expected_revision=current.revision)
        save(log.path / "reset-command.json", result.record.model_dump(mode="json"))
        if not result.completed:
            raise Unobserved("Normal disable did not complete. Inspect the arm.")
        final = await read(int(result.record.phase.completion.finished_unix_nano))
        if (
            final.mode != ArmMode.disabled
            or command_id(final) != result.record.command_id
            or not SimpleDecisions.pose(first.rest_pose, final.measured_joints)
            or not at_home(final)
        ):
            raise Unobserved("Cannot match disabled feedback to the startup return")
        moved = True
    await idle()
    save(log.path / "reset-home.json", final.model_dump(mode="json"))
    log.event("startup", "home_verified", moved=moved, command_id=command_id(final))
    print("Startup reset verified. Arm disabled at home.", flush=True)
    return final, moved
