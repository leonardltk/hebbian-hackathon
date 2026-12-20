"""Read-only compilation and geometry preview for one Silver Lane joint segment."""

import asyncio
import uuid
from math import radians

from hebbian_rua.client.contract.server_api import (
    Job,
    JobCompiled,
    JobJointsGoal,
    JobMove,
    JobStep,
    PosePreviewCandidate,
)

from cup_tracker.feed import require
from silver_lane import ROBOT, ROLE

from .geometry import TOOL, frames, np

# Commissioned configuration on the verified arm. Recheck calibration after a change.
CONFIG = "a8220513f790bdbbd80453a5c0552293717b4bc6a14d91112558cceeb6b76de8"


def candidate(q, limits):
    t = frames(q)[TOOL]
    # Largest eigenvector of the symmetric attitude matrix, stable near 180°.
    r = t[:3, :3]
    delta = r - r.T
    attitude = np.zeros((4, 4))
    attitude[:3, :3] = r + r.T - np.eye(3) * np.trace(r)
    attitude[:3, 3] = attitude[3, :3] = delta[[2, 0, 1], [1, 2, 0]]
    attitude[3, 3] = np.trace(r)
    quat = np.linalg.eigh(attitude)[1][:, -1]
    return PosePreviewCandidate(
        id=str(uuid.uuid4()),
        pose=dict(
            position=t[:3, 3].tolist(),
            orientation={"kind": "quaternion", "quaternion": quat.tolist()},
            **limits,
        ),
    )


def same_request(actual, expected):
    """Allow only JSON round-trip noise in floats. Keep list order and every key."""
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, float):
        return abs(actual - expected) < 1e-12
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            same_request(actual[k], v) for k, v in expected.items()
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            same_request(x, y) for x, y in zip(actual, expected, strict=True)
        )
    return actual == expected


def check_artifact(result, source):
    require(isinstance(result, JobCompiled), "Compilation refused")
    artifact = result.artifact
    require(
        not artifact.diagnostics
        and same_request(
            artifact.source.model_dump(mode="json"), source.model_dump(mode="json")
        )
        and artifact.compiled.arms == [ROLE]
        and len(artifact.compiled.steps) == 1,
        "Unexpected compiled plan",
    )
    target = artifact.targets[ROLE]
    require(
        target.configuration_identity == CONFIG
        and target.control_mode == "planned_ik"
        and target.controller_group == ROBOT
        and target.joint_count == 5
        and target.has_gripper
        and target.jaw_closing_axis == "x",
        "Calibration changed",
    )
    return artifact


async def joint_preview(client, start, end, speed_deg):
    require(0 < speed_deg <= 10, "Choose a slow speed")
    start = np.asarray(start)
    end = np.asarray(end)
    limits = {
        "max_joint_speed": radians(speed_deg),
        "max_joint_acceleration": radians(18),
        "max_joint_jerk": radians(70),
    }
    travel = float(np.max(np.abs(end - start)))
    seconds = round(travel / limits["max_joint_speed"] + 0.85, 3)
    move = JobMove(
        goal=JobJointsGoal(joints=end.tolist()), at_seconds=seconds, **limits
    )
    source = Job(steps=[JobStep(arms={ROLE: move})])
    points = np.linspace(start, end, 5)[1:]
    candidates = [candidate(q, limits) for q in points]
    batch, result = await asyncio.wait_for(
        asyncio.gather(
            client.arm(ROLE).preview_poses(candidates),
            client.compile_job(source),
        ),
        10,
    )
    artifact = check_artifact(result, source)
    plan = artifact.model_dump(mode="json")
    bounds = np.array(plan["targets"][ROLE]["joint_limits"])
    require(
        np.all(np.minimum(start, end) >= bounds[:, 0])
        and np.all(np.maximum(start, end) <= bounds[:, 1]),
        "Outside live joint limits",
    )
    (step,) = plan["compiled"]["steps"]
    op = step["op"]
    require(
        step["kind"] == "single_arm"
        and step["arm"] == ROLE
        and step["controller_group"] == ROBOT
        and op["kind"] == "direct_move"
        and same_request(op["goal"], {"kind": "joints", "joints": end.tolist()})
        and op["gripper_opening"] is None
        and same_request(op["minimum_duration_seconds"], seconds)
        and same_request(op["max_joint_speed"], limits["max_joint_speed"])
        and same_request(
            op["trajectory_limits"],
            {
                "acceleration_limit": limits["max_joint_acceleration"],
                "jerk_limit": limits["max_joint_jerk"],
            },
        ),
        "Compiled operation changed",
    )
    for item, desired, request in zip(
        batch.model_dump(mode="json")["results"], points, candidates, strict=True
    ):
        require(item["id"] == request.id, "Mismatched pose preview")
        answer = item["answer"]["projection"]["outcome"]
        require(
            answer["kind"] == "projected"
            and answer["within_tolerance"]
            and not answer["reason"]
            and answer["pose"]["position_error_meters"] < 0.001
            and np.linalg.norm(answer["pose"]["joints"] - desired) < radians(1.5),
            "Controller could not preview the intended pose",
        )
    return artifact, seconds
