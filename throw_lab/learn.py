"""Learn a local map from two throw settings to the measured position at the rim."""

from dataclasses import dataclass, field

import numpy as np

from .physics import Action, throw

A = (0.36, -0.04)
B = (0.325, 0.17)
C = (0.27, 0.23)
START_ACTION = Action(1.2, 0.28)
# A unit step is a comparable change in either control.
SCALE = np.array([0.4, 0.1])


@dataclass
class Learner:
    action: Action = START_ACTION
    samples: list = field(default_factory=list)

    def observe(self, trial, target, mode="learn"):
        if mode == "fixed":
            return
        u = np.array([trial.speed, trial.opening]) / SCALE
        p = np.array(trial.crossing)
        self.samples.append((u, p))
        # Count both one-factor probes in the first ten attempts.
        if len(self.samples) == 1:
            self.action = Action(START_ACTION.speed + 0.4, START_ACTION.opening)
            return
        if len(self.samples) == 2:
            self.action = Action(START_ACTION.speed, START_ACTION.opening + 0.1)
            return
        error = np.array(target) - p
        if trial.hit and np.linalg.norm(error) < 0.022:
            return
        # Fit displacement, not absolute position. Weight nearby settings more.
        x = np.array([a - u for a, _ in self.samples[:-1]])
        y = np.array([b - p for _, b in self.samples[:-1]])
        weights = 1 / (1 + np.sum(x * x, axis=1))
        slopes = np.linalg.solve(
            x.T @ (weights[:, None] * x) + 0.04 * np.eye(2),
            x.T @ (weights[:, None] * y),
        )
        if mode == "speed":
            slopes[1] = 0
        elif mode == "timing":
            slopes[0] = 0
        # Dampen poorly observed directions. Avoid large extrapolations.
        delta = np.linalg.solve(
            slopes @ slopes.T + 0.018**2 * np.eye(2), slopes @ error
        )
        step = delta / max(1, np.linalg.norm(delta) / 1.4)
        speed, opening = np.clip((u + step) * SCALE, [0.9, 0.20], [2.5, 0.60])
        self.action = Action(round(float(speed), 2), round(float(opening) * 50) / 50)


def run_round(model, target, learner, seed, mode="learn", record=False):
    rng = np.random.default_rng(seed)
    trials = []
    for _ in range(10):
        noise = (rng.uniform(-0.02, 0.02), rng.uniform(-0.008, 0.008))
        result = throw(model, target, learner.action, noise, record)
        learner.observe(result, target, mode)
        trials.append(result)
    return trials
