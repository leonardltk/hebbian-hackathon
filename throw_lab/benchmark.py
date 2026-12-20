"""Paired trials after moving the cup. Does each setting help?"""

import argparse
import copy
import csv
from pathlib import Path

import numpy as np

from .learn import A, B, C, Learner, run_round
from .physics import make_model


def benchmark(count, path, step, moved):
    model = make_model(step)
    modes = ["learn", "speed", "timing", "fixed"]
    summary = {k: [] for k in ["start", *modes]}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "seed",
                "mode",
                "attempt",
                "target_x_m",
                "target_y_m",
                "speed_rad_s",
                "open_s",
                "separation_s",
                "launch_m_s",
                "rim_x_m",
                "rim_y_m",
                "final_x_m",
                "final_y_m",
                "final_z_m",
                "hit",
            ]
        )
        for seed in range(count):
            learner = Learner()
            for label, runs in summary.items():
                if label == "start":
                    target = A
                    trials = run_round(model, A, learner, seed)
                else:
                    target = moved
                    trials = run_round(
                        model, moved, copy.deepcopy(learner), seed + 100, label
                    )
                runs.append([t.hit for t in trials])
                for i, t in enumerate(trials, 1):
                    writer.writerow(
                        [
                            seed,
                            label,
                            i,
                            *target,
                            t.speed,
                            t.opening,
                            t.release,
                            t.velocity,
                            *t.crossing,
                            *t.final,
                            int(t.hit),
                        ]
                    )
    for label, rows in summary.items():
        first = [row.index(True) + 1 for row in rows if any(row)]
        median = np.median(first) if first else None
        print(
            f"{label}: {np.sum(rows)}/{10 * count} in, {len(first)}/{count} rounds with a hit, median first hit among those rounds {median}"
        )
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--csv", type=Path, default=Path("artifacts/throws.csv"))
    parser.add_argument("--step", type=float, choices=[0.001, 0.0005], default=0.001)
    parser.add_argument("--target", choices=["B", "C"], default="B")
    args = parser.parse_args()
    if not 1 <= args.seeds <= 100:
        parser.error("Choose 1 to 100 seeds")
    benchmark(args.seeds, args.csv, args.step, B if args.target == "B" else C)
