"""Offline sampled clearance for the moving SO-101 assembly, in metres and radians.

Each rigid collision part fits inside its link-aligned box. This overestimate
can reject a clear pose. Samples do not bound motion between them, payloads,
soft finger deformation, cables, the fixed base or controller tracking error.
"""

from dataclasses import dataclass
from functools import cache
from itertools import combinations, product
from math import ceil, isfinite, radians

from . import geometry as geo

# isort: split
import numpy as np

_EPS = 1e-9  # roundoff allowance in metres, separate from physical margins
_CORNERS = np.array(list(product((0, 1), repeat=3)), dtype=bool)
_EDGES = np.array(
    [(a, b) for a, b in combinations(range(8), 2) if (a ^ b) in (1, 2, 4)]
)


@dataclass(frozen=True)
class Cup:
    """Solid cylinder from the table to the rim, using the widest outer radius."""

    xy: tuple[float, float]
    radius: float
    height: float

    def __post_init__(self):
        object.__setattr__(self, "xy", tuple(geo._array(self.xy, (2,))))
        if not all(isfinite(v) and v > 0 for v in (self.radius, self.height)):
            raise ValueError("Expected positive finite cup radius and height")


@cache
def _parts():
    parts = []
    for link, meshes in geo._collisions().items():
        for name, points in meshes:
            box = np.where(_CORNERS, points.max(axis=0), points.min(axis=0))
            parts.append((link, name or link, points, box))
    if not parts:
        raise ValueError("Missing collision geometry")
    return parts


def _overlaps(box, centre, radius, rim_z):
    """Test a box against the solid cylinder, extending it down through the floor."""
    below = box[:, 2] <= rim_z + _EPS
    if not below.any():
        return False
    # The clipped polytope has surviving corners and new vertices on cut edges.
    i, j = _EDGES[below[_EDGES[:, 0]] != below[_EDGES[:, 1]]].T
    delta = box[j] - box[i]
    t = (rim_z + _EPS - box[i, 2]) / delta[:, 2]
    cuts = box[i, :2] + t[:, None] * delta[:, :2]
    xy = np.vstack((box[below, :2], cuts)) - centre

    # A closest point of the projected hull is either a vertex or on an
    # edge. Test all vertex rays and pair normals, including both signs.
    # Accept separation only if the whole hull lies beyond a tangent line.
    a, b = np.triu_indices(len(xy), k=1)
    normals = (xy[a] - xy[b])[:, ::-1] * [-1, 1]
    axes = np.vstack((xy, normals))
    projection = axes @ xy.T
    bound = (radius + _EPS) * np.linalg.norm(axes, axis=1)
    return not np.any(
        (projection.min(axis=1) > bound) | (projection.max(axis=1) < -bound)
    )


def check_path(
    q0,
    q1,
    jaw_rad,
    cup,
    *,
    table_z,
    floor_margin,
    cup_margin,
    end_jaw_rad=None,
    step_deg=1.0,
):
    """Return minimum sampled moving mesh height above the table, before margins.

    Raise ValueError on contact with either margin. Cup margin inflates the
    radius and rim height. Interpolate all six angles together, endpoints
    included. Check each segment separately if the jaw changes before or
    after arm motion. Joint limits and the controller path need separate checks.
    """
    if not isinstance(cup, Cup):
        raise TypeError("Expected a Cup")
    if not all(isfinite(x) and x >= 0 for x in (floor_margin, cup_margin)):
        raise ValueError("Expected finite non-negative margins")
    radius = cup.radius + cup_margin
    rim_z = table_z + cup.height + cup_margin
    if not all(map(isfinite, (table_z, rim_z, radius))):
        raise ValueError("Expected finite table and inflated cup dimensions")
    if not isfinite(step_deg) or radians(step_deg) <= 0:
        raise ValueError("Expected a positive finite sample step in degrees")

    start = geo._array([*geo._array(q0, (5,)), jaw_rad], (6,))
    end = geo._array(
        [*geo._array(q1, (5,)), jaw_rad if end_jaw_rad is None else end_jaw_rad], (6,)
    )
    intervals = max(1, ceil(abs(end - start).max() / radians(step_deg)))
    lowest = float("inf")
    for i, q in enumerate(np.linspace(start, end, intervals + 1)):
        poses = geo.frames(q[:5], q[5])
        for link, name, points, box in _parts():
            pose = poses[link]
            height = float((points @ pose[2, :3]).min() + pose[2, 3]) - table_z
            if not isfinite(height) or height <= floor_margin + _EPS:
                raise ValueError(
                    f"Floor clearance {height:.6f} m at {name}, sample {i}/{intervals}"
                )
            lowest = min(lowest, height)
            if height <= rim_z - table_z + _EPS:
                world = box @ pose[:3, :3].T + pose[:3, 3]
                if _overlaps(world, cup.xy, radius, rim_z):
                    raise ValueError(f"Cup overlap at {name}, sample {i}/{intervals}")
    return lowest
