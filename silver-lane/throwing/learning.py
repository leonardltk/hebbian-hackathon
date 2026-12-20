"""Bounded feedback for an axis-aligned box on a calibrated tabletop.

Coordinates are millimetres from the near edge down the lane (+x) and to
the thrower's left (+y). Positive shoulder pan turns the SO-101 right.
"""

import math
from statistics import median

from pydantic import BaseModel, ConfigDict, Field

DEFAULT_BOX = {"x": 431, "y": -23, "depth": 58, "width": 54}
THROW_LIMITS = {"speed": (0.35, 1.8), "release": (25.0, 68.0), "aim": (-12.0, 12.0)}


class Target(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid", strict=True)
    x: float = Field(ge=0, le=3000)
    y: float = Field(ge=-1500, le=1500)
    depth: float = Field(ge=10, le=600)
    width: float = Field(ge=10, le=600)


def clamp(n, lo, hi):
    return max(lo, min(hi, n))


def miss(point, box):
    dx, dy = [round(a - box[k], 1) for a, k in zip(point, ("x", "y"))]
    return {
        "dx": dx,
        "dy": dy,
        "error": round(math.hypot(dx, dy), 1),
        "hit": abs(dx) <= box["depth"] / 2 and abs(dy) <= box["width"] / 2,
    }


def describe(dx, dy):
    terms = []
    if abs(dx) >= 0.5:
        terms.append(f"{abs(dx):.0f} mm {'long' if dx > 0 else 'short'}")
    if abs(dy) >= 0.5:
        terms.append(f"{abs(dy):.0f} mm {'left' if dy > 0 else 'right'}")
    return ", ".join(terms) or "On centre"


def fit(rows):
    """Fit local range and lateral sensitivities with a regularized linear model.

    Each input unit is a typical adjustment, e.g. 0.2 rad/s. Estimate both
    landing coordinates jointly, including any cross-axis response. Fit
    differences from the local mean to remove the unknown mounting offset.
    """
    scales = (0.20, 4.0, 2.0)
    # Prior per normalized step. Shrink the estimate toward these sensitivities
    # on axes we haven't observed yet. Pan is clockwise in this arm's URDF.
    prior = [[8.0, 0.0], [7.0, 0.0], [0.0, -12.0]]
    features = [
        [t["plan"][k] / s for k, s in zip(THROW_LIMITS, scales)] + t["point"]
        for t in rows
    ]
    means = [sum(col) / len(features) for col in zip(*features)]
    centered = [[v - m for v, m in zip(f, means)] for f in features]
    reg = 3.0
    # Solve the three normal equations for both outputs via Gauss-Jordan.
    mat = [
        [
            sum(f[i] * f[j] for f in centered)
            + reg * (float(i == j) if j < 3 else prior[i][j - 3])
            for j in range(5)
        ]
        for i in range(3)
    ]
    for i in range(3):
        pivot = mat[i][i]  # positive definite thanks to ridge penalty
        mat[i] = [v / pivot for v in mat[i]]
        for j in range(3):
            if i != j:
                mat[j] = [v - mat[j][i] * u for v, u in zip(mat[j], mat[i])]
    return [row[3:] for row in mat], scales


def next_plan(state, policy="balanced"):
    """Only accepted throw observations may change the next swing."""
    rows = [
        r
        for r in state["records"]
        if r["plan"]["kind"] == "throw" and r["point"] is not None
    ][-24:]
    if state["drops"] > 0:
        return {
            "kind": "drop",
            "speed": 0.0,
            "aim": 0.0,
            "release": 0.0,
            "note": "Check the grip and release without a swing. Drops stay out of the score.",
        }
    speed_cap = state["cap"]
    initial = {
        "kind": "throw",
        "speed": min(speed_cap, 0.62),
        "release": 31.0,
        "aim": 0.0,
    }
    if not rows:
        return {
            **initial,
            "note": "Start with a gentle swing. Measure the miss before adjusting.",
        }
    box = state["target"]
    last = rows[-1]
    old = last["plan"]
    measured = miss(last["point"], box)
    dx, dy = measured["dx"], measured["dy"]
    changed = last["round"] != state["round"]
    note = ("New box. Last landing was " if changed else "") + describe(dx, dy)
    if (
        policy == "repeat"
        or measured["error"] <= min(box["depth"], box["width"]) * 0.14
    ):
        return {**old, "note": note + ". Repeat to check consistency."}

    jac, scales = fit(rows)
    # Robustify single-frame jitter using recent repeats of the same motion.
    repeats = [
        r for r in rows[-5:] if all(r["plan"][k] == old[k] for k in THROW_LIMITS)
    ]
    if len(repeats) > 1:
        dx, dy = [
            median(vals) - box[k]
            for vals, k in zip(zip(*(r["point"] for r in repeats)), ("x", "y"))
        ]
    # Damped least squares J^T (J J^T + lambda I)^-1 times the negative error.
    gain = {"gentle": 0.42, "balanced": 0.78, "decisive": 1.0}[policy]
    a = sum(x * x for x, _ in jac) + 22
    b = sum(x * y for x, y in jac)
    c = sum(y * y for _, y in jac) + 22
    det = a * c - b * b
    u, v = (b * dy - c * dx) / det, (b * dx - a * dy) / det
    plan = {"kind": "throw"}
    for (k, (lo, hi)), (x, y), step in zip(THROW_LIMITS.items(), jac, scales):
        if k == "speed":
            hi = speed_cap
        if k == "aim":
            hi = state.get("pan", hi)
            lo = -hi
        delta = step * clamp(gain * (x * u + y * v), -1, 1)
        plan[k] = clamp(round(old[k] + delta, 3 if k == "speed" else 1), lo, hi)
    changes = []
    for key, up, down, threshold in [
        ("speed", "faster", "slower", 0.015),
        ("release", "later release", "earlier release", 0.4),
        ("aim", "aim right", "aim left", 0.2),
    ]:
        delta = plan[key] - old[key]
        if abs(delta) >= threshold:
            changes.append(up if delta > 0 else down)
    if changes:
        action = ", ".join(changes).capitalize()
    elif not measured["hit"]:
        action = "Near the motion limits. Move the box closer or check calibration"
    else:
        action = "Repeat to check consistency"
    return {**plan, "note": note + ". " + action + "."}
