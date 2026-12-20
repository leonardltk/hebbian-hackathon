"""Seeded paired experiments and an aiming policy that accepts measured XY only."""

import asyncio
from dataclasses import dataclass, replace

import numpy as np

from ..learn import A
from .application import Aim, Swing
from .plant import Conditions, Plant, Result, Variation

POLICIES = ("fixed", "geometry", "feedback", "transfer")
SCENARIOS = ("nominal", "varied", "stress")


@dataclass(frozen=True)
class Shot:
    mode: str
    attempt: int
    target: tuple[float, float]
    swing: Swing
    variation: Variation
    result: Result
    observed: tuple[float, float] | None
    updated: bool


def draws(seed, scenario, count):
    """Sample once so policy choices, replay and worker count cannot change noise."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario {scenario}")
    if scenario == "nominal":
        return Conditions(), [Variation()] * count, [Variation()] * count
    stress = scenario == "stress"
    settings, practice, moved = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)
    ]
    u = settings.uniform
    conditions = Conditions(
        mass=u(0.00225, 0.00375) if stress else u(0.00255, 0.00345),
        friction=u(0.7, 1.7) if stress else u(0.9, 1.5),
        pan_bias=u(-0.125, 0.125) if stress else u(-0.05, 0.05),
        wrist_bias=u(-0.05, 0.05) if stress else u(-0.035, 0.035),
        jaw_delay=u(-0.015, 0.060) if stress else u(-0.012, 0.012),
    )

    def sample(rng):
        lag = 0.020 if stress else 0.008
        shift = 0.0008 if stress else 0.0003
        depth = 0.001 if stress else 0.0005
        error = rng.normal(0, 0.009 if stress else 0.004, size=2)
        missing = rng.random() < (0.25 if stress else 0.1)
        return Variation(
            rng.uniform(-lag, lag),
            rng.uniform(-shift, shift),
            rng.uniform(-depth, depth),
            None if missing else tuple(map(float, error)),
        )

    return (
        conditions,
        [sample(practice) for _ in range(count)],
        [sample(moved) for _ in range(count)],
    )


async def play(
    plant, execute, target, practice, moved, speed, policies=POLICIES, *, staged=True
):
    """Start each policy from the same practice and play the paired disturbances."""
    if not 1 <= len(practice) <= 100 or len(moved) != len(practice):
        raise ValueError("Use 1 to 100 attempts per round")
    if not policies or not set(policies) <= set(POLICIES):
        raise ValueError("Choose at least one supported comparison")
    initial = Aim(plant.pivot, speed, staged=staged)
    learned = replace(initial)
    shots = []

    async def attempt(mode, number, aim, swing, xy, noise, adapt):
        result = await execute(mode, number, xy, swing, noise)
        observed = None
        if (
            result.outcome in ("hit", "miss", "wall_miss")
            and noise.observation_error is not None
        ):
            observed = tuple(
                p + e
                for p, e in zip(result.crossing, noise.observation_error, strict=True)
            )
        updated = adapt and aim.observe(swing, observed)
        shots.append(Shot(mode, number, xy, swing, noise, result, observed, updated))
        return updated

    for i, noise in enumerate(practice, 1):
        await attempt("practice", i, learned, learned.plan(A), A, noise, True)
    frozen = learned.plan(A)
    for mode in policies:
        aim = replace(initial if mode == "geometry" else learned)
        swing = frozen if mode in ("fixed", "feedback") else aim.plan(target)
        for i, noise in enumerate(moved, 1):
            if await attempt(
                mode, i, aim, swing, target, noise, mode in ("feedback", "transfer")
            ):
                swing = aim.plan(target)
    return shots


def run_experiment(
    model,
    target,
    seed=0,
    scenario="varied",
    count=10,
    speed=0.9,
    *,
    record=False,
    policies=POLICIES,
    staged=False,
):
    """Fast offline estimate retained for explicit --engine estimate comparisons."""
    conditions, practice, moved = draws(seed, scenario, count)
    plant = Plant(model, conditions)

    async def estimate(mode, number, xy, swing, noise):
        return plant.simulate(xy, swing, noise, record=record)

    return conditions, asyncio.run(
        play(plant, estimate, target, practice, moved, speed, policies, staged=staged)
    )
