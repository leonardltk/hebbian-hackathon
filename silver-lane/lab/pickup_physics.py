"""Offline SO-101 tracking analysis. FK describes the rigid tool, not contact.

XYZ is forward, left, up in mm. Changes start at the last pre-move hold.
Setpoint changes use their own baseline because a hold can have tracking
error already. The requested destination is relative to the measured start.
"""

from math import degrees, isfinite

from .geometry import JOINTS, TOOL, frames, np


def _angles(values):
    if not isinstance(values, list) or len(values) != len(JOINTS) or not all(
        type(v) in (int, float) and isfinite(v) and abs(v) <= 2 * np.pi for v in values
    ):
        raise ValueError
    return np.asarray(values, dtype=float)


def _stamp(value):
    if type(value) not in (int, str) or not str(value).isdigit():
        raise ValueError
    if not 0 < int(value) < 10**19:
        raise ValueError
    return int(value)


def _xyz(q):
    return 1000 * frames(q)[TOOL][:3, 3]


def _compare(start, end, target):
    q0, c0 = start
    q1, c1 = end
    origin, measured, commanded = _xyz(q0), _xyz(q1), _xyz(c1)
    joints = {}
    for i, joint in enumerate(JOINTS):
        # Replace one setpoint by its measured angle, leaving all others fixed.
        # These nonlinear effects need not sum exactly to the full discrepancy.
        one = c1.copy()
        one[i] = q1[i]
        effect = _xyz(one) - commanded
        joints[joint] = {
            "measured_deg": degrees(q1[i] - q0[i]),
            "commanded_deg": degrees(c1[i] - c0[i]),
            "target_deg": degrees(target[i] - q0[i]),
            "initial_error_deg": degrees(q0[i] - c0[i]),
            "tracking_error_deg": degrees(q1[i] - c1[i]),
            "isolated_xyz_mm": effect.tolist(),
            "isolated_norm_mm": float(np.linalg.norm(effect)),
        }
    largest = max(joints, key=lambda name: joints[name]["isolated_norm_mm"])
    return {
        "measured_xyz_mm": (measured - origin).tolist(),
        "commanded_xyz_mm": (commanded - _xyz(c0)).tolist(),
        "target_xyz_mm": (_xyz(target) - origin).tolist(),
        "initial_error_xyz_mm": (origin - _xyz(c0)).tolist(),
        "tracking_error_xyz_mm": (measured - commanded).tolist(),
        "dominant_joint": largest if joints[largest]["isolated_norm_mm"] > 1e-9 else None,
        "joints": joints,
    }


def analyze(samples: list[dict]) -> dict:
    """Accept one saved sequence in pair order. Never infer completion from motion."""
    result = dict(
        samples=len(samples),
        duplicates=0,
        moving=0,
        held_after=0,
        command_id=None,
        comparison=None,
    )

    def report(status, reason):
        return dict(result, status=status, reason=reason)

    context = ("arm", "revision", "rest_pose", "controller")
    trouble = ("active_trip", "fault", "interlocks", "recovery_issue")
    previous, last_ns, start, move = None, 0, None, None
    accepted, outcome = None, None
    try:
        stamps = [_stamp(row["sampled_unix_nano"]) for row in samples]
        if any(a > b for a, b in zip(stamps, stamps[1:])):
            return report("invalid", "Reversed sample time")
        for ns, row in zip(stamps, samples):
            if ns == last_ns:
                if row != previous:
                    return report("invalid", "Conflicting duplicate sample")
                result["duplicates"] += 1
                continue
            if not isinstance(row["arm"], str) or not row["arm"]:
                raise ValueError
            if type(row["revision"]) is not int:
                raise ValueError
            if any(row[k] != samples[0][k] for k in context):
                return report("mixed", "Arm or controller context changed")
            if any(row[k] for k in trouble):
                return report("unknown", "Fault or interlock in trace")
            end = _angles(row["measured_joints"]), _angles(row["commanded_joints"])
            active = row["active_command"]
            record = row["last_command"]
            if row["mode"] == "holding" and active is None:
                if move is None:
                    if start is not None and record != previous["last_command"]:
                        return report("mixed", "Command changed without a moving sample")
                    start = end
                else:
                    phase = record["phase"]
                    finish = _stamp(phase["completion"]["finished_unix_nano"])
                    if (
                        record["command_id"] != result["command_id"]
                        or record["command"] != move
                        or _stamp(record["accepted_unix_nano"]) != accepted
                    ):
                        return report("mixed", "Hold belongs to another command")
                    if phase["kind"] != "finished" or not accepted <= finish <= ns:
                        return report("invalid", "Inconsistent completion time or phase")
                    if not result["held_after"] and finish < last_ns:
                        return report("invalid", "Completion predates moving sample")
                    if result["held_after"] and record != previous["last_command"]:
                        return report("mixed", "Completion changed between holds")
                    outcome = phase["completion"]["outcome"]
                    result["held_after"] += 1
            elif row["mode"] == "moving" and active:
                if result["held_after"]:
                    return report("mixed", "Motion resumed after hold")
                if move is None:
                    accepted = _stamp(active["accepted_unix_nano"])
                    if start is None or not last_ns < accepted <= ns:
                        return report("unknown", "Missing pre-command hold")
                    move = active["command"]
                    if move["kind"] != "move" or any(
                        move.get(k) is not None for k in ("path_limited", "pose_limited")
                    ):
                        return report("unknown", "Limited or unsupported command")
                    target = _angles(move["destination_joints"])
                    command_id = active["command_id"]
                    if not isinstance(command_id, str) or not command_id:
                        raise ValueError
                    result["command_id"] = command_id
                if (
                    active["command_id"] != result["command_id"]
                    or active["command"] != move
                    or _stamp(active["accepted_unix_nano"]) != accepted
                ):
                    return report("mixed", "Multiple move commands")
                result["moving"] += 1
            else:
                return report("unknown", "Unsupported mode or missing command")
            previous, last_ns = row, ns
    except (KeyError, TypeError, ValueError, OverflowError, AttributeError):
        return report("invalid", "Missing or malformed state")

    if not result["moving"]:
        return report("unknown", "No moving samples")
    result["comparison"] = _compare(start, end, target)
    if not result["held_after"]:
        return report("incomplete", "Last sample moving, endpoint unknown")
    if outcome in ("completed", "stopped"):
        return report(outcome, "Matching hold recorded")
    return report("unknown", "Unrecognized completion outcome")


def summary(result: dict) -> list[str]:
    """Brief display for humans. All measurements are historical."""
    lines = [f"{result['status']} · {result['reason']}"]
    data = result["comparison"]
    if data is None:
        return lines

    def xyz(key):
        return "(" + ", ".join(f"{n:+.2f}" for n in data[key]) + ")"

    lines.append(
        f"Tool Δ (forward, left, up) mm · measured FK {xyz('measured_xyz_mm')} · "
        f"setpoint Δ {xyz('commanded_xyz_mm')} · full request {xyz('target_xyz_mm')}"
    )
    name = data["dominant_joint"]
    if name:
        joint = data["joints"][name]
        lines.append(
            f"Largest isolated FK difference at last sample · {name} "
            f"{joint['isolated_norm_mm']:.2f} mm "
            f"(Z {joint['isolated_xyz_mm'][2]:+.2f} mm) · "
            f"measured Δ {joint['measured_deg']:+.2f}° · "
            f"setpoint Δ {joint['commanded_deg']:+.2f}° · "
            f"full request {joint['target_deg']:+.2f}°"
        )
    return lines
