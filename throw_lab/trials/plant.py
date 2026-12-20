"""Run the reference through the pinned MuJoCo arm, jaw, capsule and cup."""

import copy
import math
from dataclasses import dataclass, field

import mujoco as mj
import numpy as np

from ..physics import CONTROL, CUP_RADIUS, PRELOAD, RADIUS, RIM, SEGMENT, START
from .motion import JAW, PROFILE, Swing, reference

OBSERVE_AFTER_SEPARATION = 1.5
MIN_DWELL = 0.150


@dataclass(frozen=True)
class Conditions:
    """Constant within a simulated setup. All values are SI units."""

    mass: float = 0.003
    friction: float = 1.2
    pan_bias: float = 0.0
    wrist_bias: float = 0.0
    jaw_delay: float = 0.0


@dataclass(frozen=True)
class Variation:
    """One attempt's perturbations, independent of the chosen policy."""

    lag: float = 0.0
    grip_x: float = 0.0
    grip_z: float = 0.0
    observation_error: tuple[float, float] | None = (0.0, 0.0)


@dataclass(frozen=True)
class Result:
    outcome: str
    waypoint_s: float | None
    separation_s: float | None
    velocity_m_s: float | None
    crossing: tuple[float, float] | None
    final: tuple[float, float, float]
    touched_wall: bool
    dwell_s: float
    peak_lead_rad: float
    peak_estimated_load_pct: float
    frames: list = field(repr=False)

    @property
    def hit(self):
        return self.outcome == "hit"


class Plant:
    """One isolated setup. Share its immutable model across paired attempts."""

    def __init__(self, template, conditions=Conditions()):
        self.conditions = conditions
        m = self.model = copy.copy(template)
        self.dt = m.opt.timestep
        if self.dt not in (0.001, 0.0005):
            raise ValueError("Use a 1 ms or 0.5 ms physics step")
        self.pill = m.geom("pill").id
        self.base = m.geom("bottom").id
        self.cup = m.body("target").id
        self.fingers = {
            i
            for i, mesh in enumerate(m.geom_dataid)
            if mesh >= 0 and m.mesh(mesh).name in ("fixed_finger", "moving_finger")
        }
        prop = m.body("prop").id
        if len(self.fingers) != 2 or m.geom_bodyid[self.pill] != prop:
            raise ValueError("Expected the soft gripper with a free capsule")
        if not (0 < conditions.mass <= 0.01 and 0 < conditions.friction <= 3.0):
            raise ValueError("Invalid capsule mass or sliding friction")
        m.body_inertia[prop] *= conditions.mass / m.body_mass[prop]
        m.body_mass[prop] = conditions.mass
        m.geom_friction[self.pill, 0] = conditions.friction
        mj.mj_setConst(m, mj.MjData(m))
        self.delay = float(m.numeric("command_delay_seconds").data[0])
        self.pivot = tuple(m.body("shoulder_link").pos[:2])

    def _grasp(self, target, swing, variation):
        m = self.model
        d = mj.MjData(m)
        d.mocap_pos[0] = (*target, 0)
        d.ctrl[:5] = swing.start
        d.ctrl[0] += self.conditions.pan_bias
        d.ctrl[3] += self.conditions.wrist_bias
        d.ctrl[5] = JAW["closed_position_radians"]
        d.qpos[:5] = d.ctrl[:5]
        d.qpos[5] = START[5]
        mj.mj_forward(m, d)
        tool = d.site("gripper_frame")
        offset = [-0.003 + variation.grip_x, 0, -0.009 + variation.grip_z]
        d.qpos[6:9] = tool.xpos + tool.xmat.reshape(3, 3) @ offset
        mj.mju_mat2Quat(d.qpos[9:], tool.xmat)
        mj.mj_step(m, d, nstep=round(PRELOAD / self.dt))
        # Approximate RUA's contact hold, one jaw tolerance past the obstruction.
        d.ctrl[5] = max(d.ctrl[5], d.qpos[5] - JAW["position_tolerance_radians"])
        return d

    def simulate(self, target, swing: Swing, variation=Variation(), *, record=False):
        m, dt, pill = self.model, self.dt, self.pill
        if len(target) != 2 or not all(math.isfinite(v) for v in target):
            raise ValueError("Expected two finite target coordinates in metres")
        d = self._grasp(target, swing, variation)
        initial = {
            int(b if a == pill else a) for a, b in d.contact.geom if pill in (a, b)
        }
        flight = Flight(self, d, target, record)
        if not self.fingers <= initial:
            return flight.result("failed_grasp")
        flight.waypoint, steps = reference(swing, float(d.ctrl[5]))
        period = round(CONTROL / dt)
        bus = round(self.delay / dt)
        jaw = round((self.delay + self.conditions.jaw_delay + variation.lag) / dt)
        if jaw < 0:
            raise ValueError("The simulated jaw delay cannot be negative")
        flight.jaw_delay = jaw * dt
        guard = PROFILE["tracking"]
        effort = PROFILE["effort"]
        slopes = np.asarray(effort["reported_load_percent_per_radian_of_lead"])
        load_limits = np.asarray(effort["joint_effort_limits"])
        sent = np.asarray([step.positions for step in steps])
        sent[:, 0] += self.conditions.pan_bias
        sent[:, 3] += self.conditions.wrist_bias
        if np.any(sent < m.jnt_range[:5, 0]) or np.any(sent > m.jnt_range[:5, 1]):
            return flight.result("joint_limit")
        speeds = np.abs(np.gradient(sent, CONTROL, axis=0))
        allowed = (
            guard["static_margin_radians"] + speeds * guard["following_lag_seconds"]
        )
        elapsed = len(steps) * CONTROL + max(bus, jaw) * dt + OBSERVE_AFTER_SEPARATION
        for i in range(round(elapsed / dt)):
            if 0 <= i - bus < len(steps) * period and (i - bus) % period == 0:
                d.ctrl[:5] = sent[(i - bus) // period]
            if 0 <= i - jaw < len(steps) * period and (i - jaw) % period == 0:
                d.ctrl[5] = steps[(i - jaw) // period].gripper_angle
            if i % period == 0:
                # Compare against sent references before bus delay, as the fixture does.
                index = min(i // period, len(steps) - 1)
                if not np.isfinite(d.qpos).all():
                    raise RuntimeError("Non-finite MuJoCo state")
                error = np.abs(sent[index] - d.qpos[:5])
                estimated_load = error * slopes
                flight.sample(error, estimated_load)
                if np.any(error > allowed[index]):
                    return flight.result("tracking_limit")
                if np.any(estimated_load > load_limits):
                    return flight.result("effort_limit")
                if np.any(d.qpos[:5] < m.jnt_range[:5, 0]) or np.any(
                    d.qpos[:5] > m.jnt_range[:5, 1]
                ):
                    return flight.result("joint_limit")
            mj.mj_step(m, d)
            flight.step()
            if flight.failure or (
                flight.final is not None and i >= len(steps) * period
            ):
                break
        return flight.result()


class Flight:
    """Measure the same contact, separation and capture criteria for both engines."""

    def __init__(self, plant, data, target, record):
        self.plant = plant
        self.data = data
        self.target = target
        self.record = record
        self.previous = data.qpos[6:9].copy()
        self.frames = []
        self.waypoint = self.separation = self.velocity = self.crossing = None
        self.last_contact = self.launch_speed = self.failure = None
        self.wall = False
        self.dwell = self.index = 0
        self.lead = self.load = 0.0
        self.jaw_delay = 0.0
        self.final = None

    @property
    def time(self):
        return self.index * self.plant.dt

    def sample(self, error, estimated_load):
        self.lead = max(self.lead, float(error.max()))
        self.load = max(self.load, float(estimated_load.max()))

    def step(self):
        """MuJoCo poses and contacts describe the beginning of each substep."""
        p, d = self.plant, self.data
        m, dt, pill = p.model, p.dt, p.pill
        t = self.time
        if self.final is not None:
            self.index += 1
            return
        if self.record and self.index % round(0.01 / dt) == 0:
            self.frames.append(np.column_stack((d.xpos[1:], d.xquat[1:])).astype("<f4"))
        self.index += 1
        if self.failure:
            return
        pos = d.xpos[-1]
        bottom = False
        if d.ncon:
            for a, b in d.contact.geom:
                if a != pill and b != pill:
                    self.failure = "arm_contact"
                    return
                other = b if a == pill else a
                if other in p.fingers:
                    if self.crossing is not None:
                        self.failure = "recontact"
                        return
                    self.last_contact = t + dt
                    self.launch_speed = float(np.linalg.norm(d.qvel[6:9]))
                elif other == p.base:
                    bottom = True
                elif m.geom_bodyid[other] == p.cup:
                    self.wall = True
                elif m.geom_bodyid[other] != 0:
                    self.failure = "arm_contact"
                    return
        if self.crossing is None:
            height = RIM + RADIUS + SEGMENT
            previous = self.previous
            if previous[2] > height >= pos[2]:
                if (
                    self.last_contact is None
                    or self.waypoint is None
                    or self.last_contact < self.waypoint + self.jaw_delay
                ):
                    self.failure = "early_drop"
                    return
                if self.last_contact > t:
                    self.failure = "still_gripped"
                    return
                self.separation, self.velocity = self.last_contact, self.launch_speed
                alpha = (previous[2] - height) / (previous[2] - pos[2])
                xy = previous[:2] + alpha * (pos[:2] - previous[:2])
                self.crossing = tuple(map(float, xy))
            previous[:] = pos
        if bottom and np.linalg.norm(d.qvel[6:9]) < 0.025:
            axis = d.geom_xmat[pill].reshape(3, 3)[:, 2] * SEGMENT
            radial = pos[:2] - self.target
            inside = (
                max(
                    np.linalg.norm(radial + axis[:2]), np.linalg.norm(radial - axis[:2])
                )
                + RADIUS
                <= CUP_RADIUS + 0.001
                and pos[2] + abs(axis[2]) + RADIUS < RIM
            )
            self.dwell = self.dwell + 1 if inside else 0
        else:
            self.dwell = 0
        # The score cannot depend on when the SDK publishes a completed job.
        if (
            self.separation is not None
            and self.time + 1e-9 >= self.separation + OBSERVE_AFTER_SEPARATION
        ):
            self.final = tuple(map(float, d.qpos[6:9]))

    def result(self, reason=None):
        dwell = self.dwell * self.plant.dt
        outcome = reason or self.failure
        if outcome is None:
            if self.crossing is None:
                outcome = "no_crossing"
            elif self.final is None:
                raise RuntimeError("Incomplete post-release observation window")
            elif dwell >= MIN_DWELL:
                outcome = "hit"
            else:
                outcome = "wall_miss" if self.wall else "miss"
        return Result(
            outcome,
            self.waypoint,
            self.separation,
            self.velocity,
            self.crossing,
            self.final
            if self.final is not None
            else tuple(map(float, self.data.qpos[6:9])),
            self.wall,
            dwell,
            self.lead,
            self.load,
            self.frames,
        )
