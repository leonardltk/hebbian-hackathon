"""Freeze paired first-throw setups independently of any candidate predictions."""

import argparse
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .experiment import draws

SEED = 69427135
BANDS = {
    "near": (0.255, 0.304),
    "middle": (0.314, 0.375),
    "long": (0.391, 0.449),
    "beyond_drop": (0.505, 0.515),
}
PIVOT_X = 0.0388353
PER_BAND = 16
SPEED = 0.90


def freeze():
    rng = np.random.default_rng(SEED)
    cases = []
    for name, (low, high) in BANDS.items():
        for i in range(PER_BAND):
            radius = float(rng.uniform(low, high))
            # Sample bearings within the application's tablet workspace.
            for _ in range(5000):
                angle = rng.uniform(-0.67, 0.80)
                target = [PIVOT_X + radius * math.cos(angle), radius * math.sin(angle)]
                if 0.220 <= target[0] <= 0.460 and -0.210 <= target[1] <= 0.300:
                    break
            else:
                raise ValueError("Failed to sample a target in the workspace")
            scenario = "varied" if i % 2 == 0 else "stress"
            seed = SEED + len(cases) + 1
            settings, _, moved = draws(seed, scenario, 1)
            noise = float(0.003 if scenario == "varied" else 0.006)
            observed = (np.asarray(target) + rng.normal(0, noise, 2)).tolist()
            variation = asdict(moved[0])
            # No learning, practice throw or post-shot observation goes into a plan.
            variation.pop("observation_error")
            cases.append({
                "id": f"{name}-{i + 1:02d}", "band": name, "seed": seed,
                "scenario": scenario, "target_m": target, "observed_m": observed,
                "settings": asdict(settings), "variation": variation,
                "pickup_check": i in (0, 5, 10, 15),
                "order": ["aim", "physics"] if i % 4 in (0, 1) else ["physics", "aim"],
            })
    return {
        "schema": 1,
        "seed": SEED,
        "requested_speed_rad_s": SPEED,
        "loading": "staged free-body placement during jaw closure",
        "primary": "settled hits / all attempts",
        "secondary": "settled hits after genuine free flight / all attempts",
        "genuine": "At separation, center distance exceeds 58 mm (45 mm opening radius + 13 mm enclosing radius). It decreases by at least 10 mm before the descending 93 mm crossing.",
        "retention": "Standard Flight score, 150 ms settled at the end of 1.5 s after separation",
        "distance": "Euclidean distance of descending 93 mm crossing to the actual cup center, conditional on a crossing",
        "population": "16 independent setups per radial band, equal varied and stress. Target observations have 3 or 6 mm Gaussian noise per axis.",
        "rule": "Identical fixtures, observations and requested speed. Fresh client, plant and policy per attempt. No retries. No training on these cases.",
        "pickup_subset": "Repeat flagged setups from a known free tabletop fixture as a separate check.",
        "cases": cases,
    }


def encoded(book):
    return (json.dumps(book, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    path = parser.parse_args().path
    path.parent.mkdir(parents=True, exist_ok=True)
    data = encoded(freeze())
    with path.open("xb") as stream:
        stream.write(data)
    print(hashlib.sha256(data).hexdigest(), path)


if __name__ == "__main__":
    main()
