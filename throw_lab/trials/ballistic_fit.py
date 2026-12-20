"""Independent local development fixtures for the first-throw release model."""

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..physics import make_model
from .ballistic import BallisticSwing, descending_flight
from .plant import Conditions, Plant


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/trials/ballistic-development/nominal.json"),
    )
    args = parser.parse_args()
    plant = Plant(make_model(), Conditions(jaw_delay=0.1))
    rows = []
    for lift, elbow, wrist, slope in [
        (-0.15, -0.85, 1.5, 0),
        (-0.15, -0.85, 1.2, 0),
        (-0.15, -0.85, 0.9, 0),
        (-0.15, -0.85, 0.6, 0),
        (-0.15, -0.85, 0.3, 0),
        (0.2, -0.85, 0.3, 0),
        (0.5, -0.85, 0.3, 0),
        (0.05, -0.85, 0.4, -0.35),
        (0.25, -0.85, 0.4, -0.35),
        (0.45, -0.85, 0.4, -0.35),
        (0.25, -0.85, 0.3, -0.6),
        (0.4, -0.85, 0.3, -0.6),
    ]:
        swing = BallisticSwing(
            0, wrist, 0.9, lift=lift, elbow=elbow, lift_slope=slope, windup=0.8
        )
        result = plant.simulate((1.5, 1.5), swing, record=True)
        row = {
            "swing": asdict(swing),
            "outcome": result.outcome,
            "crossing": result.crossing,
            "separation_s": result.separation_s,
        }
        if result.separation_s is not None and result.frames:
            positions = np.asarray(result.frames)[:, -1, :3].astype(float)
            times = np.arange(len(positions)) * 0.01
            i = int(np.searchsorted(times, result.separation_s))
            i = min(max(i, 1), len(positions) - 3)
            # Post-separation samples avoid including the last finger impulse.
            v = (positions[i + 2] - positions[i + 1]) / 0.01
            v[2] += 9.81 * 0.015
            p = positions[i]
            try:
                t, xy = descending_flight(p, v)
                row.update(
                    release=p.tolist(),
                    velocity=v.tolist(),
                    flight_s=t,
                    ballistic_crossing=xy,
                    radius=math.hypot(xy[0] - plant.pivot[0], xy[1] - plant.pivot[1]),
                )
            except ValueError:
                pass
        rows.append(row)
        print(json.dumps(row), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "simulation_only": True,
                "engine": "offline reference, 100ms controller jaw gate approximation",
                "pivot": plant.pivot,
                "rows": rows,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
