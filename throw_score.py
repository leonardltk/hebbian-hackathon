"""Score saved observations. No camera, model, or robot connection."""

import argparse
import csv
import math
import sys
from itertools import groupby
from random import Random

FIELDS = ("round", "attempt", "target_x", "target_y", "land_x", "land_y", "outcome")


def demo(freeze_after_move=False):
    """Toy pixel model with a fixed bias and repeatable scatter."""
    rng = Random(42)
    aim = (320, 240)
    for name, target in [("demo-A", (320, 240)), ("demo-B", (420, 180))]:
        for trial in range(1, 11):
            landing = tuple(
                a + bias + rng.randint(-12, 12) for a, bias in zip(aim, (64, -40))
            )
            dx, dy = (p - t for p, t in zip(landing, target))
            outcome = "in" if abs(dx) <= 15 and abs(dy) <= 15 else "out"
            yield name, trial, *target, *landing, outcome
            if freeze_after_move and name == "demo-B":
                continue
            aim = (round(aim[0] - dx / 2), round(aim[1] - dy / 2))


def observations(stream):
    reader = csv.reader(stream, strict=True)
    if tuple(next(reader, [])) != FIELDS:
        raise ValueError("Expected header " + ",".join(FIELDS))
    for row in reader:
        if len(row) != len(FIELDS):
            raise ValueError(f"Line {reader.line_num} needs seven fields")
        name, trial, tx, ty, x, y, outcome = (v.strip() for v in row)
        if not name or outcome not in ("in", "out", "unknown"):
            raise ValueError(f"Invalid round or outcome on line {reader.line_num}")
        if bool(x) != bool(y):
            raise ValueError(f"Incomplete landing on line {reader.line_num}")
        coords = [float(v) for v in ([tx, ty, x, y] if x else [tx, ty])]
        if not all(math.isfinite(v) and v >= 0 for v in coords):
            raise ValueError(f"Invalid pixel coordinates on line {reader.line_num}")
        if not x:
            coords.extend([None, None])
        yield name, int(trial), *coords, outcome


def score(rows):
    seen = set()
    for name, group in groupby(rows, key=lambda row: row[0]):
        if name in seen:
            raise ValueError(f"Round {name} must be contiguous")
        seen.add(name)
        hits = unknown = 0
        first = None
        for count, (_, trial, tx, ty, x, y, outcome) in enumerate(group, 1):
            if trial != count or count > 10:
                raise ValueError(f"Round {name} needs consecutive attempts from 1 to 10")
            if outcome == "in":
                hits += 1
                first = first or trial
            unknown += outcome == "unknown"
            offset = "unmeasured" if x is None else f"dx={x-tx:+.1f} dy={y-ty:+.1f} px"
            yield f"{name} {trial:2}  {outcome:7}  {offset}"
        status = "complete" if count == 10 and not unknown else "pending"
        yield (
            f"{name} [{status}]  {hits}/{count} confirmed in, {unknown} unknown"
            f"  |  first confirmed hit: {first or 'none'}"
        )
    if not seen:
        raise ValueError("No attempts found")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="Run a synthetic replay")
    source.add_argument("--demo-csv", action="store_true", help="Print synthetic input")
    source.add_argument("--csv", metavar="FILE", help="Score saved observations")
    args = parser.parse_args()
    if args.demo_csv:
        writer = csv.writer(sys.stdout)
        writer.writerow(FIELDS)
        writer.writerows(demo())
        return
    try:
        if args.demo:
            print("SIMULATION - synthetic pixel feedback only")
            lines = list(score(demo()))
            baseline = list(score(demo(freeze_after_move=True)))
            lines.append("Frozen aim after move, same scatter: " + baseline[-1])
        else:
            with open(args.csv, encoding="utf-8-sig", newline="") as stream:
                lines = list(score(observations(stream)))
    except (ValueError, csv.Error, OSError) as exc:
        parser.error(str(exc))
    print(*lines, sep="\n")


if __name__ == "__main__":
    main()
