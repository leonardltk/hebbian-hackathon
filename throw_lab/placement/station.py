"""Image-guided station references and optional measured planar registrations.

A demonstrated tool pose is a successful action at a particular image feature.
It is not a measurement of the object center in the base frame.
"""

import hashlib
import json
import math
from pathlib import Path
from typing import Annotated, Literal

import mujoco as mj
import numpy as np
from hebbian_rua.client.contract.server_api import JobGripper
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..trials.vision import Unobserved
from .decisions import XY, SimpleDecisions
from .motion import Mount, move

Joints = tuple[float, float, float, float, float]
Positive = Annotated[float, Field(gt=0)]
Opening = Annotated[float, Field(ge=0, le=1)]
Name = Annotated[str, Field(min_length=1)]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Identity(Record):
    robot_id: Name
    profile: Name
    arm: Name
    serial: Name
    wrist: Name
    wrist_id: Name
    revision: int


class Pose(Record):
    q: Joints
    speed: Positive
    held_tool_m: tuple[float, float, float]
    held_q: Joints | None = None

    def action(self, *, roll=0.0):
        return move((*self.q[:4], self.q[4] + roll), self.speed)


class Start(Record):
    station_key: Name
    mode: Literal["disabled", "holding"]
    command_id: Name | None
    q: Joints
    jaw: Opening
    rest: Joints | None
    revision: int

    @classmethod
    def measured(cls, station, state):
        return cls(
            station_key=station.key,
            mode=state.mode.value,
            command_id=state.last_command.command_id if state.last_command else None,
            q=state.measured_joints,
            jaw=state.gripper_opening,
            rest=state.rest_pose,
            revision=state.revision,
        )

    def matches(self, station, state):
        current = Start.measured(station, state)
        return (
            current.station_key == self.station_key
            and current.mode == self.mode
            and current.command_id == self.command_id
            and current.revision == self.revision
            and current.rest == self.rest
            and SimpleDecisions.pose(current.q, self.q)
            and SimpleDecisions.jaw_opened(self.jaw, current.jaw)
        )


class Jaw(Record):
    opening: Opening
    speed: Positive

    def action(self):
        return JobGripper(gripper_opening=self.opening, max_joint_speed=self.speed)


class Mark(Record):
    center_px: XY
    axis_deg: Annotated[float, Field(ge=0, lt=180)]
    length_px: Positive
    width_px: Positive

    @classmethod
    def measure(cls, candidate):
        if candidate is None or candidate.clipped:
            raise Unobserved("A complete pill silhouette is required")
        return cls(
            center_px=candidate.center,
            axis_deg=candidate.axis_deg,
            length_px=candidate.length_px,
            width_px=candidate.width_px,
        )

    def matches(self, other, *, tolerance_px=9.0, angle_deg=12.0):
        return (
            math.dist(self.center_px, other.center_px) <= tolerance_px
            and abs(math.remainder(self.axis_deg - other.axis_deg, 180)) <= angle_deg
            and 0.80 <= other.length_px / self.length_px <= 1.2
            and 0.75 <= other.width_px / self.width_px <= 1.25
        )


class Grasp(Record):
    centered: Mark
    aligned: Mark
    approached: Mark
    closing: Mark
    held: Mark
    roll: Pose | None
    approach: Pose
    lower_grip: Pose
    lift_check: Pose


class Rim(Record):
    center_px: XY
    axes_px: tuple[Positive, Positive]
    angle_deg: float

    def same_scale(self, other):
        return (
            all(
                abs(a / b - 1) <= 0.12
                for a, b in zip(other.axes_px, self.axes_px, strict=True)
            )
            and abs(math.remainder(self.angle_deg - other.angle_deg, 180)) <= 10
        )


class Station(Record):
    schema_version: Literal[1] = 1
    identity: Identity
    rest: Joints
    rest_opening: Opening
    endpoints_rad: tuple[float, float]
    locate: Pose
    align_center: Pose
    open: Jaw
    close: Jaw
    release: Jaw
    carry_clear: Pose
    transfer_center: Pose
    withdraw_confirm: Pose
    return_clear: Pose
    return_hover: Pose
    restore_speed: Positive
    grasps: Annotated[tuple[Grasp, ...], Field(min_length=1)]
    rim: Rim
    wrist_rim_px: XY
    wrist_radius_px: Positive
    plate_px: XY
    # A sparse descriptor of the fixed base and table in the external view.
    registration: tuple[tuple[int, int, int, int], ...]
    sources: tuple[Name, ...]

    @model_validator(mode="after")
    def validate_station(self):
        if not (
            self.endpoints_rad[0] < self.endpoints_rad[1]
            and self.close.opening < self.open.opening <= self.release.opening
            and len(self.sources) == len(self.grasps)
            and len(set(self.sources)) == len(self.sources)
            and len(self.registration) >= 20
        ):
            raise ValueError(
                "Incomplete station references or inconsistent jaw calibration"
            )
        return self

    @property
    def key(self):
        payload = json.dumps(self.model_dump(), sort_keys=True, allow_nan=False)
        return hashlib.sha256(payload.encode()).hexdigest()

    @property
    def mount(self):
        a, b = self.endpoints_rad

        def rad(jaw):
            return a + jaw.opening * (b - a)

        return Mount(
            (a, b), rad(self.open), rad(self.close), rad(self.release), self.locate.q
        )

    @classmethod
    def load(cls, path: Path):
        return cls.model_validate_json(path.read_bytes())

    def choose(self, observed: Mark, *, mapped=False, servo=False):
        # Axis has 180-degree symmetry. Actual wrist goals retain the demonstrated
        # finger ordering. Do not interpolate between distinct pickup postures.
        choices = [
            g
            for g in self.grasps
            if g.centered.matches(
                observed,
                tolerance_px=math.inf if mapped or servo else 8,
                angle_deg=90 if servo else 10,
            )
        ]
        if not choices:
            raise Unobserved("Pill pose has no matching calibrated grasp")
        best = min(
            choices,
            key=lambda g: abs(
                math.remainder(observed.axis_deg - g.centered.axis_deg, 180)
            ),
        )
        delta = math.remainder(best.centered.axis_deg - observed.axis_deg, 180)
        # A camera fixed to the wrist sees approximately one image degree per
        # degree of roll here. A subsequent observation must confirm alignment.
        return best, math.radians(delta)


class Correspondence(Record):
    pixel: XY
    base_xy_m: XY


class PlaneMap(Record):
    """Registration of one horizontal plane with separate check points."""

    fit: Annotated[tuple[Correspondence, ...], Field(min_length=4)]
    check: Annotated[tuple[Correspondence, ...], Field(min_length=2)]

    @model_validator(mode="after")
    def verified(self):
        pixels = [p.pixel for p in (*self.fit, *self.check)]
        if len(set(pixels)) != len(pixels):
            raise ValueError(
                "Calibration and independent check points must be distinct"
            )
        self.matrix()
        return self

    def matrix(self):
        # Center and scale the pixel coordinates for stable least squares.
        pixels = np.array([p.pixel for p in self.fit])
        center, spread = pixels.mean(0), pixels.std(0)
        if min(spread) < 1:
            raise ValueError("The calibration points do not span an image plane")
        uv = (pixels - center) / spread
        rows, values = [], []
        for (u, v), point in zip(uv, self.fit, strict=True):
            x, y = point.base_xy_m
            rows.extend(
                [[u, v, 1, 0, 0, 0, -x * u, -x * v], [0, 0, 0, u, v, 1, -y * u, -y * v]]
            )
            values.extend([x, y])
        solution, _, rank, spectrum = np.linalg.lstsq(rows, values, rcond=None)
        if rank != 8 or spectrum[-1] < 1e-7 * spectrum[0]:
            raise ValueError("Degenerate camera registration")
        normalize = np.array(
            [
                [1 / spread[0], 0, -center[0] / spread[0]],
                [0, 1 / spread[1], -center[1] / spread[1]],
                [0, 0, 1],
            ]
        )
        h = np.append(solution, 1).reshape(3, 3) @ normalize
        depth = np.c_[pixels, np.ones(len(pixels))] @ h[2]
        if min(depth) <= 0 or np.linalg.matrix_rank(h) < 3:
            raise ValueError("Camera registration is singular across the workspace")
        for point in (*self.fit, *self.check):
            predicted = self._apply(h, point.pixel)
            if math.dist(predicted, point.base_xy_m) > 0.002:
                raise ValueError("Registration check error exceeds 2 mm")
        return h

    @staticmethod
    def _apply(matrix, point):
        x, y, w = matrix @ np.array([*point, 1])
        if not w > 1e-8:
            raise ValueError("Invalid point in camera registration")
        return float(x / w), float(y / w)

    def project(self, pixel):
        # Inside a convex hull iff the rays to its vertices have no gap > pi.
        rays = sorted(
            math.atan2(p.pixel[1] - pixel[1], p.pixel[0] - pixel[0])
            for p in self.fit
            if p.pixel != tuple(pixel)
        )
        if tuple(pixel) not in {p.pixel for p in self.fit} and (
            not all(map(math.isfinite, pixel))
            or np.diff([*rays, rays[0] + math.tau]).max() > math.pi + 1e-9
        ):
            raise Unobserved("Observation is outside the measured calibration area")
        return self._apply(self.matrix(), pixel)

    def offset(self, observed, anchor):
        return tuple(
            a - b
            for a, b in zip(self.project(observed), self.project(anchor), strict=True)
        )


class Registrations(Record):
    station_key: Name
    wrist_at_align_center: PlaneMap | None = None
    bench_at_rim: PlaneMap | None = None
    # A weak local image derivative can seed a search. It never supplies a
    # release goal, a grasp coordinate, or a calibrated point on the table.
    survey_m_per_px: tuple[XY, XY] | None = None

    def validate_for(self, station):
        if self.station_key != station.key:
            raise ValueError("Registration belongs to a different station")
        if (
            self.survey_m_per_px is not None
            and np.linalg.matrix_rank(self.survey_m_per_px) != 2
        ):
            raise ValueError("The survey estimate must cover both image directions")
        if self.wrist_at_align_center:
            for grasp in station.grasps:
                self.wrist_at_align_center.project(grasp.centered.center_px)
        if self.bench_at_rim:
            self.bench_at_rim.project(station.rim.center_px)


def translate(goals, pose, offset_m: XY, roll=0.0, *, tilt_delta=0.0, fixed_roll=False):
    """Translate a demonstrated tool XY, keeping its height and optional pitch change."""
    if offset_m == (0, 0) and tilt_delta == 0:
        return pose.action(roll=roll)
    q = np.array(pose.q, dtype=float)
    q[4] += roll
    goal = np.array(goals.position(q)) + [*offset_m, 0]
    pan_factor = 0 if fixed_roll else 1
    tilt, yaw = q[1:4].sum() + tilt_delta, q[4] - pan_factor * q[0]
    jac = np.empty((3, goals.model.nv))
    for _ in range(12):
        error = np.r_[
            goal - goals.position(q),
            tilt - q[1:4].sum(),
            yaw - q[4] + pan_factor * q[0],
        ]
        if np.linalg.norm(error) < 1e-7:
            return move(tuple(map(float, q)), pose.speed)
        mj.mj_jacSite(goals.model, goals.data, jac, None, goals.tool.id)
        matrix = np.vstack([jac[:, :5], [0, 1, 1, 1, 0], [-pan_factor, 0, 0, 0, 1]])
        if np.linalg.cond(matrix) > 1e6:
            break
        q += np.linalg.solve(matrix, error)
    raise Unobserved("No position solution for this observation")


def same_start(station, state):
    return (
        state.arm == station.identity.arm
        and state.revision == station.identity.revision
        and state.measured_joints is not None
        and SimpleDecisions.pose(station.rest, state.measured_joints)
        and state.gripper_opening is not None
        and SimpleDecisions.jaw_opened(station.rest_opening, state.gripper_opening)
    )
