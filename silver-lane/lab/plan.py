"""Offline, sampled grasp candidates for a raised lid and a stationary cup.

Use metres, radians and world XY. Measure heights above the table. Fields
ending in _z use world coordinates. A candidate does not check self-collision,
the controller trajectory, camera calibration, grip force or physical clearance.
"""

from dataclasses import dataclass, replace
from math import ceil, cos, dist, hypot, isfinite, pi, radians, sin

from . import clearance, ik
from . import geometry as geo
from .geometry import np


@dataclass(frozen=True)
class Scene:
    table_z: float
    lid_xy: tuple[float, float]
    lid_outer_radius: float
    lid_inner_radius: float
    lid_surface_height: float
    lid_rim_height: float
    prop_xy: tuple[float, float]
    prop_major: float
    prop_minor: float
    prop_height: float
    prop_yaw: float  # Major axis measured CCW from world +X
    cup: clearance.Cup
    cup_inner_radius: float
    margin: float

    @property
    def radius(self):
        """Sphere bounding the held prop in any orientation about its centre."""
        return hypot(self.prop_major, self.prop_minor, self.prop_height) / 2

    @property
    def pick_z(self):
        return self.table_z + self.lid_surface_height + self.prop_height / 2


@dataclass(frozen=True)
class Jaws:
    closed_rad: float
    open_rad: float
    contact_rad: float  # Measured for this prop, not a force setting
    pregrasp_rad: float

    def opening(self, angle):
        return (angle - self.closed_rad) / (self.open_rad - self.closed_rad)


@dataclass(frozen=True)
class Step:
    stage: str
    q: tuple[float, ...]
    jaw_rad: float
    opening: float
    tool_z: float
    min_table_clearance: float

    @property
    def jaw_only(self):
        return self.stage in ("pregrasp", "close", "release")


class Plan:
    """Preview all geometry offline. Advance only on externally verified evidence."""

    def __init__(self, start, steps, scene, jaws, limits):
        self.start = start
        self.steps = tuple(steps)
        self._scene, self._jaws = scene, jaws
        self._lo, self._hi = np.array(limits).T
        self._cursor = 0

    def next_step(
        self,
        measured_q,
        measured_jaw_rad,
        *,
        pose_verified,
        closure_verified=False,
        lift_verified=False,
        drop_verified=False,
    ):
        """Check feedback for the preceding step before returning one candidate.

        Caller verifies a fresh settled pose, actual closure, visible retention
        after the test lift and finally an empty jaw with the prop in the cup.
        A failed check leaves the cursor unchanged.
        """
        previous = self.steps[self._cursor - 1] if self._cursor else self.start
        q = geo._array(measured_q, (5,))
        if (
            pose_verified is not True
            or not self._jaws.closed_rad <= measured_jaw_rad <= self._jaws.open_rad
            or np.any(q < self._lo)
            or np.any(q > self._hi)
            or np.max(abs(q - previous.q)) > radians(0.5)
            or abs(measured_jaw_rad - previous.jaw_rad) > radians(0.5)
        ):
            raise ValueError("Verify the settled pose and measured jaw angle")
        expected = geo.jaw_tips(previous.q, previous.jaw_rad)
        actual = geo.jaw_tips(q, measured_jaw_rad)
        if (
            max(dist(a, b) for a, b in zip(expected, actual, strict=True))
            >= self._scene.margin
        ):
            raise ValueError("Measured fingertips exceed the position margin")
        if self._cursor == len(self.steps):
            if drop_verified is not True:
                raise ValueError("Verify an empty gripper and the prop inside the cup")
            return None
        step = self.steps[self._cursor]
        if step.stage in ("test_lift", "lift", "transfer", "release"):
            if closure_verified is not True:
                raise ValueError("Verify closure on the prop")
            if step.stage != "test_lift" and lift_verified is not True:
                raise ValueError("Verify the lifted prop remains in the jaws")
        if not np.array_equal(q, previous.q) or measured_jaw_rad != previous.jaw_rad:
            measured = replace(previous, q=tuple(q), jaw_rad=measured_jaw_rad)
            # Preserve the measured pose during a grip change, or the measured
            # grip during an arm move. Recheck from that measured starting pose.
            if step.jaw_only:
                step = replace(
                    step, q=tuple(q), tool_z=float(geo.frames(q)[geo.TOOL][2, 3])
                )
            else:
                step = replace(
                    step,
                    jaw_rad=measured_jaw_rad,
                    opening=self._jaws.opening(measured_jaw_rad),
                )
            minimum = _segment(self._scene, measured, step.q, step.jaw_rad, step.stage)
            step = replace(step, min_table_clearance=minimum)
        self._cursor += 1
        return step


def _validate(s, jaws, test_lift, height, pitch):
    for point in (s.prop_xy, s.lid_xy):
        geo._array(point, (2,))
    values = (
        s.lid_outer_radius,
        s.lid_inner_radius,
        s.lid_surface_height,
        s.lid_rim_height,
        s.prop_major,
        s.prop_minor,
        s.prop_height,
        s.cup_inner_radius,
        s.margin,
        test_lift,
        height,
        pitch,
    )
    if not all(isfinite(v) and v > 0 for v in values) or not all(
        map(isfinite, (s.table_z, s.prop_yaw))
    ):
        raise ValueError("Expected finite measurements and positive dimensions")
    if (
        s.prop_minor > s.prop_major
        or s.lid_inner_radius >= s.lid_outer_radius
        or s.lid_surface_height >= s.lid_rim_height
        or s.cup_inner_radius > s.cup.radius
        or pitch > pi / 2
        or test_lift <= s.margin
    ):
        raise ValueError("Inconsistent scene or lift dimensions")
    if (
        dist(s.prop_xy, s.lid_xy) + hypot(s.prop_major, s.prop_minor) / 2 + s.margin
        >= s.lid_inner_radius
    ):
        raise ValueError("Prop may touch the raised lid rim")
    if dist(s.cup.xy, s.lid_xy) <= s.lid_outer_radius + s.cup.radius + s.margin:
        raise ValueError("Cup and lid overlap")
    if (
        min(s.cup_inner_radius, height - max(s.cup.height, s.lid_rim_height))
        <= s.radius + s.margin
    ):
        raise ValueError("Insufficient cup opening or transport clearance")
    lo, hi, touch, wide = (
        jaws.closed_rad,
        jaws.open_rad,
        jaws.contact_rad,
        jaws.pregrasp_rad,
    )
    bound = geo._model().find("joint[@name='gripper']/limit")
    if (
        not float(bound.get("lower"))
        <= lo
        < touch
        < wide
        <= hi
        <= float(bound.get("upper"))
    ):
        raise ValueError("Check calibrated jaw endpoints and openings")
    if (
        geo.jaw_gap(lo) >= s.prop_minor - s.margin
        or abs(geo.jaw_gap(touch) - s.prop_minor) > s.margin / 2
        or geo.jaw_gap(wide) <= s.prop_minor + 2 * s.margin
    ):
        raise ValueError("Jaw gap does not bracket the measured prop width")


def _intrudes(z, excess, top):
    # Bound all mesh edges crossing the horizontal plane. If convex excess
    # <= slope*(z-top) at every vertex for some nonnegative slope, then
    # excess <= 0 at every point of every face below the plane.
    above = z > top
    slope = np.max(excess[above] / (z[above] - top), initial=0)
    return np.any(excess[~above] >= slope * (z[~above] - top))


def _check_lid(s, q, angle, stage):
    """Check the support, the annular lip and the fingers straddling the prop."""
    poses = geo.frames(q, angle)
    top = s.table_z + s.lid_rim_height + s.margin
    floor = s.table_z + s.lid_surface_height + s.margin
    prop_top = floor + s.prop_height
    inner = s.lid_inner_radius - s.margin
    axis = np.array([-sin(s.prop_yaw), cos(s.prop_yaw)])
    if axis @ poses[geo.TOOL][:2, 0] < 0:
        axis *= -1
    for link, name, vertices, box in clearance._parts():
        t = poses[link]
        corners = box @ t[:3, :3].T + t[:3, 3]
        if stage in ("descend", "align", "close") and corners[:, 2].min() <= prop_top:
            if name in ("fixed_finger", "moving_finger"):
                points = vertices @ t[:3, :3].T + t[:3, 3]
                side = axis if name == "fixed_finger" else -axis
                # Keep a gap on descent. Only alignment and closure may enter
                # the measured contact band around the two intended faces.
                gap = s.margin if stage == "descend" else -s.margin
                excess = s.prop_minor / 2 + gap - (points[:, :2] - s.prop_xy) @ side
                if _intrudes(points[:, 2], excess, prop_top):
                    raise ValueError(f"{name} may displace the prop during {stage}")
            elif clearance._overlaps(corners, s.prop_xy, s.radius + s.margin, prop_top):
                raise ValueError(f"{name} may hit the prop")
        if not clearance._overlaps(
            corners, s.lid_xy, s.lid_outer_radius + s.margin, top
        ):
            continue
        points = vertices @ t[:3, :3].T + t[:3, 3]
        z = points[:, 2]
        if z.min() > top:
            continue
        if z.min() <= floor:
            raise ValueError(f"{name} may touch the lid surface")
        r = np.linalg.norm(points[:, :2] - s.lid_xy, axis=1)
        if _intrudes(z, r - inner, top):
            raise ValueError(f"{name} may touch the lid rim")


def _segment(s, previous, q, angle, stage):
    options = {
        "table_z": s.table_z,
        "floor_margin": s.margin,
        "cup_margin": s.margin,
        "end_jaw_rad": angle,
        "step_deg": 0.5,
    }
    start = previous.q
    lowest = clearance.check_path(start, q, previous.jaw_rad, s.cup, **options)
    if stage in ("pregrasp", "approach"):
        keepout = clearance.Cup(
            s.prop_xy,
            hypot(s.prop_major, s.prop_minor) / 2,
            s.lid_surface_height + s.prop_height,
        )
        clearance.check_path(start, q, previous.jaw_rad, keepout, **options)
    a = np.array([*start, previous.jaw_rad])
    b = np.array([*q, angle])
    count = max(1, ceil(np.max(abs(a - b)) / radians(0.5)))
    for sample in np.linspace(a, b, count + 1):
        _check_lid(s, sample[:5], sample[5], stage)
        if stage in ("test_lift", "lift"):
            center = geo.jaw_center(sample[:5], sample[5])
            near_lid = center[2] - s.radius <= s.table_z + s.lid_rim_height + s.margin
            if near_lid and (
                center[2] < s.pick_z - 1e-5
                or dist(center[:2], s.prop_xy) >= s.margin
                or geo.frames(sample[:5])[geo.TOOL][2, 2] > -0.99999
            ):
                raise ValueError("Lift must clear the raised rim before tilting")
        if stage in ("transfer", "release"):
            center = geo.jaw_center(sample[:5], sample[5])
            if center[2] - s.radius <= s.table_z + s.cup.height + s.margin:
                raise ValueError("Payload may touch the cup rim")
            if (
                stage == "release"
                and dist(center[:2], s.cup.xy) + s.radius + s.margin
                >= s.cup_inner_radius
            ):
                raise ValueError("Opening moves the payload outside the cup")
    return lowest


def build_plan(
    scene,
    jaws,
    start_q,
    start_jaw_rad,
    limits,
    *,
    test_lift,
    transport_height,
    transport_pitch,
):
    """Build one offline candidate or raise. No SDK, network or motion commands."""
    s = scene
    _validate(s, jaws, test_lift, transport_height, transport_pitch)
    q0 = geo._array(start_q, (5,))
    lo, hi = geo._array(limits, (5, 2)).T
    if np.any(q0 < lo) or np.any(q0 > hi) or np.any(lo >= hi):
        raise ValueError("Start pose outside measured joint limits")
    if not jaws.closed_rad <= start_jaw_rad <= jaws.open_rad:
        raise ValueError("Start opening outside calibrated jaw endpoints")
    lift_z = s.pick_z + test_lift
    hover_z = max(
        lift_z + test_lift, s.table_z + s.lid_rim_height + s.radius + 2 * s.margin
    )
    high_z = s.table_z + transport_height
    if hover_z >= high_z:
        raise ValueError("Test lift and hover must fit below transport height")
    wide, touch = jaws.pregrasp_rad, jaws.contact_rad

    def step(stage, q, jaw, clearance_m):
        return Step(
            stage,
            tuple(map(float, q)),
            jaw,
            jaws.opening(jaw),
            float(geo.frames(q)[geo.TOOL][2, 3]),
            clearance_m,
        )

    start = step(
        "start", q0, start_jaw_rad, geo.clearance(q0, start_jaw_rad, s.table_z)
    )

    def candidate(yaw):
        route = [start]
        # Check reachability at the destination before subdividing the route.
        ik.solve(
            [*s.cup.xy, high_z],
            q0,
            limits,
            contact_rad=touch,
            pitch=transport_pitch,
            jaw_yaw=yaw,
        )

        def add(stage, q, jaw):
            last = route[-1]
            n = max(1, ceil(np.max(abs(q - np.asarray(last.q))) / radians(8)))
            if n > 3 and stage != "approach":
                raise ValueError("Discontinuous IK branch")
            for point in np.linspace(last.q, q, n + 1)[1:]:
                minimum = _segment(s, route[-1], point, jaw, stage)
                route.append(step(stage, point, jaw, minimum))

        def aim(stage, xy, z, pitch, jaw, reference):
            q = ik.solve(
                [*xy, z],
                route[-1].q,
                limits,
                contact_rad=reference,
                pitch=pitch,
                jaw_yaw=yaw,
            )
            add(stage, q, jaw)
            return q

        if abs(start_jaw_rad - wide) > 1e-9:
            add("pregrasp", q0, wide)
        aim("approach", s.prop_xy, hover_z, pi / 2, wide, wide)
        for z in np.linspace(hover_z, s.pick_z, ceil((hover_z - s.pick_z) / 0.004) + 1)[
            1:
        ]:
            aim("descend", s.prop_xy, z, pi / 2, wide, wide)
        # The fixed pad does not move. Shift from the wide midpoint to the
        # contact midpoint only after descending symmetrically around the prop.
        pick = aim("align", s.prop_xy, s.pick_z, pi / 2, wide, touch)
        if any(
            abs(p[2] - s.pick_z) + s.margin >= s.prop_height / 2
            for p in geo.jaw_tips(pick, touch)
        ):
            raise ValueError("Contact pads do not fit within prop thickness")
        add("close", pick, touch)
        aim("test_lift", s.prop_xy, lift_z, pi / 2, touch, touch)
        aim("lift", s.prop_xy, hover_z, pi / 2, touch, touch)
        n = max(
            ceil((high_z - hover_z) / 0.012),
            ceil((pi / 2 - transport_pitch) / radians(5)),
        )
        for t in np.linspace(0, 1, n + 1)[1:]:
            aim(
                "lift",
                s.prop_xy,
                hover_z + t * (high_z - hover_z),
                pi / 2 + t * (transport_pitch - pi / 2),
                touch,
                touch,
            )
        n = ceil(dist(s.prop_xy, s.cup.xy) / 0.012)
        for xy in np.linspace(s.prop_xy, s.cup.xy, n + 1)[1:]:
            end = aim("transfer", xy, high_z, transport_pitch, touch, touch)
        add("release", end, wide)
        return Plan(start, route[1:], s, jaws, limits)

    failures = []
    for yaw in (s.prop_yaw + pi / 2, s.prop_yaw - pi / 2):
        try:
            return candidate(yaw)
        except ValueError as exc:
            failures.append(str(exc))
    raise ValueError("Both jaw directions refused: " + " / ".join(failures))
