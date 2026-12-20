"""Deterministic task checks. The controller owns motion and actuator limits."""

import itertools
import math
from dataclasses import dataclass
from enum import StrEnum

from .sensors import TaskGeometry

XY = tuple[float, float]
XYZ = tuple[float, float, float]


class Outcome(StrEnum):
    PLACED = "placed"
    MISSED = "missed"
    FAILED_PICKUP = "pickup_failed"
    LOST = "lost_grasp"
    MOVED = "target_moved_after_commit"
    UNKNOWN = "unverified"


@dataclass(frozen=True)
class Sample:
    stamp_ns: int
    pill: XYZ
    cup: XY


@dataclass(frozen=True)
class Correction:
    calibration: str
    offset_m: XY = (0.0, 0.0)

    def __post_init__(self):
        if (
            not self.calibration
            or len(self.offset_m) != 2
            or not all(map(math.isfinite, self.offset_m))
        ):
            raise ValueError("Invalid calibration or offset")

    def apply(self, target: XY) -> XY:
        return target[0] + self.offset_m[0], target[1] + self.offset_m[1]

    def learn(self, outcome: Outcome, crossing_error: XY | None):
        # The final resting position can include a bounce or roll.
        if outcome != Outcome.MISSED or crossing_error is None:
            return self
        return Correction(
            self.calibration,
            tuple(
                a - 0.5 * e for a, e in zip(self.offset_m, crossing_error, strict=True)
            ),
        )


@dataclass(frozen=True)
class SimpleDecisions:
    geometry: TaskGeometry

    @staticmethod
    def pose(requested: tuple[float, ...], measured: tuple[float, ...]) -> bool:
        return len(requested) == len(measured) == 5 and all(
            abs(a - b) <= 0.045 for a, b in zip(requested, measured, strict=True)
        )

    @staticmethod
    def moved(previous: XY, current: XY) -> bool:
        return not math.dist(previous, current) <= 0.006

    @staticmethod
    def same_axis(observed_deg: float, reviewed_deg: float) -> bool:
        return abs(math.remainder(observed_deg - reviewed_deg, 180)) <= 12.0

    def aligned(self, pill: XYZ, plan: XY) -> bool:
        return (
            math.dist(pill[:2], plan) <= 0.004
            and abs(pill[2] - self.geometry.support_z - self.geometry.radius) <= 0.004
        )

    def retained(self, pill: XYZ, tool: XYZ) -> bool:
        return (
            pill[2] > self.geometry.support_z + self.geometry.radius + 0.020
            and math.dist(pill, tool) <= 0.013
        )

    @staticmethod
    def jaw_opened(requested: float, measured: float) -> bool:
        return abs(requested - measured) <= 0.025

    def at_release(self, pill: XYZ, goal: XY) -> bool:
        return (
            math.dist(pill[:2], goal) <= 0.014
            and pill[2] > self.geometry.rim_z + self.geometry.half_length
        )

    def landing(self, samples: list[Sample], committed: XY) -> Outcome:
        if any(self.moved(committed, s.cup) for s in samples):
            return Outcome.MOVED
        if len(samples) < 3 or samples[-1].stamp_ns - samples[0].stamp_ns < 150_000_000:
            return Outcome.UNKNOWN
        g = self.geometry
        if any(
            b.stamp_ns <= a.stamp_ns
            or math.dist(a.pill, b.pill)
            > min(0.003, 0.025 * (b.stamp_ns - a.stamp_ns) / 1e9)
            for a, b in itertools.pairwise(samples)
        ):
            return Outcome.UNKNOWN
        # The camera can underestimate the radial distance at the rim.
        # Require 1 mm of measured clearance before claiming containment.
        if all(
            math.dist(s.pill[:2], s.cup) + g.half_length + 0.001 < g.cup_radius
            and g.floor_z <= s.pill[2] <= g.floor_z + g.half_length + 0.004
            for s in samples
        ):
            return Outcome.PLACED
        if all(
            math.dist(s.pill[:2], s.cup) > g.floor_radius + g.half_length
            and 0 < s.pill[2] <= g.half_length + 0.004
            for s in samples
        ):
            return Outcome.MISSED
        return Outcome.UNKNOWN

    def crossing_error(self, track: list[Sample], committed: XY) -> XY | None:
        height = self.geometry.rim_z + self.geometry.half_length
        if any(
            self.moved(committed, s.cup) or not all(map(math.isfinite, s.pill))
            for s in track
        ):
            return None
        if any(
            not 0 < b.stamp_ns - a.stamp_ns <= 40_000_000
            for a, b in itertools.pairwise(track)
        ):
            return None
        for a, b in itertools.pairwise(track):
            if (
                a.pill[2] > height >= b.pill[2]
                and 0 < b.stamp_ns - a.stamp_ns <= 40_000_000
            ):
                f = (height - a.pill[2]) / (b.pill[2] - a.pill[2])
                return tuple(
                    a.pill[i] + f * (b.pill[i] - a.pill[i]) - committed[i]
                    for i in (0, 1)
                )
        return None
