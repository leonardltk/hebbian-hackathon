"""Offline SO-101 kinematic practice lane. Never supplies poses to hardware."""

import json
from math import cos, radians, sin, sqrt
from pathlib import Path
from random import Random

ARM = json.loads((Path(__file__).parents[1] / "web/assets/arm.json").read_text())
JOINTS = [x["name"] for x in ARM[1:6]]
LIMITS = [x["limits"] for x in ARM[1:6]]
# Poses for rendering and simulated trials ONLY, in radians.
START = [0, -0.39, 0.36, 1.21, -1.54]
FINISH = [0, 0.47, -0.80, 0.15, -1.54]
RADIUS = 0.010
G = 9.81


def rotate(p, a):
    x, y, z = p
    return (cos(a) * x - sin(a) * y, sin(a) * x + cos(a) * y, z)


def tip(q):
    """Approximate centre of the capsule in metres from the stock arm's base."""
    p = (0.005, 0, -0.096)
    for joint, angle in reversed(list(zip(ARM[1:6], q))):
        x, y, z = rotate(p, angle)
        a, b, c = joint["rpy"]
        y, z = y * cos(a) - z * sin(a), z * cos(a) + y * sin(a)
        x, z = x * cos(b) + z * sin(b), -x * sin(b) + z * cos(b)
        p = tuple(t + d for t, d in zip(rotate((x, y, z), c), joint["xyz"]))
    return p


def mix(a, b, t):
    return [x + (y - x) * t for x, y in zip(a, b)]


def ease(t):
    u = max(0, min(1, t))
    return u * u * (3 - 2 * u)


def inverse_ease(fraction):
    a, b = 0.0, 1.0
    for _ in range(24):
        m = (a + b) / 2
        if ease(m) < fraction:
            a = m
        else:
            b = m
    return (a + b) / 2


def simulate(plan, trial):
    """One ballistic flight with reproducible jaw lag, aim bias and scatter.

    The simulator knows no target coordinates or history of measured landings.
    """
    rng = Random(73193 + trial * 529)
    drop = plan["kind"] == "drop"
    aim = radians(plan["aim"] - 3.7 + rng.gauss(0, 0.64))
    start = [aim, *START[1:]]
    finish = start if drop else [aim, *FINISH[1:]]
    duration = (
        0.58
        if drop
        else 1.5 * max(abs(a - b) for a, b in zip(start, finish)) / plan["speed"]
    )
    crossing = inverse_ease(plan["release"] / 100) * duration
    lag = max(0.018, rng.gauss(0.046, 0.008))
    release = crossing + lag

    def grip(t):
        return tip(mix(start, finish, ease(t / duration)))

    p = grip(release)
    transfer = rng.gauss(0.91, 0.017)
    v = [
        transfer * (b - a) / 0.002
        for a, b in zip(grip(release - 0.001), grip(release + 0.001))
    ]
    flight = (v[2] + sqrt(v[2] ** 2 + 2 * G * (p[2] - RADIUS))) / G
    landing = [round(1000 * (p[k] + v[k] * flight)) for k in range(2)]
    return {
        "start": start,
        "finish": finish,
        "duration": duration,
        "crossing": crossing,
        "release": release,
        "origin": p,
        "velocity": v,
        "flight": flight,
        "landing": landing,
    }
