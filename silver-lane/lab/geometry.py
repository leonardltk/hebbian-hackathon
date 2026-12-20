"""Offline SO-101 soft-gripper-camera geometry, in metres and radians.

World axes are base forward, left, up. Supply five measured arm joint angles
and the calibrated gripper *angle*, never a normalized opening. This model
assumes rigid TPU, an ideal table plane and exact joint positions. It cannot
establish contact, object clearance, self-collision freedom or safe motion.
"""

import sys
import xml.etree.ElementTree as ET
from functools import cache
from itertools import product
from math import ceil, cos, isfinite, radians, sin
from pathlib import Path

_TOOLS = Path(__file__).resolve().parents[1] / ".rua-tools"
if (_TOOLS / "tracking").is_dir():
    sys.path.insert(0, str(_TOOLS / "tracking"))

import numpy as np

_ROBOT = _TOOLS / "rua" / "robots" / "so101"
_FILE = "robot-soft-gripper-camera.urdf"
URDF = _ROBOT / _FILE if (_ROBOT / _FILE).is_file() else _ROBOT / "model" / _FILE
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
TOOL = "gripper_frame_link"
BOARD = "wrist_camera_board_link"
FIXED = "gripper_link"
MOVING = "moving_jaw_so101_v1_link"


def _array(value, shape):
    a = np.asarray(value, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"Expected finite numbers of shape {shape}")
    return a


def _vector(text):
    return _array(text.split(), (3,))


def _origin(element):
    t = np.eye(4)
    origin = element.find("origin")
    if origin is not None:
        a, b, c = _vector(origin.get("rpy", "0 0 0"))
        t[:3, :3] = (
            np.array([[cos(c), -sin(c), 0], [sin(c), cos(c), 0], [0, 0, 1]])
            @ np.array([[cos(b), 0, sin(b)], [0, 1, 0], [-sin(b), 0, cos(b)]])
            @ np.array([[1, 0, 0], [0, cos(a), -sin(a)], [0, sin(a), cos(a)]])
        )
        t[:3, 3] = _vector(origin.get("xyz", "0 0 0"))
    return t


@cache
def _model():
    return ET.parse(URDF).getroot()


@cache
def _chain():
    joints = {j.get("name"): j for j in _model().findall("joint")}
    driven = (*JOINTS, "gripper")
    order = [*driven, *(name for name in joints if name not in driven)]
    chain = []
    for name in order:
        joint = joints[name]
        if name in driven:
            if joint.get("type") != "revolute" or not np.array_equal(
                _vector(joint.find("axis").get("xyz")), [0, 0, 1]
            ):
                raise ValueError(f"Unexpected axis or type for {name}")
        elif joint.get("type") != "fixed":
            raise ValueError(f"Unsupported driven joint {name}")
        chain.append(
            (
                joint.find("parent").get("link"),
                joint.find("child").get("link"),
                _origin(joint),
            )
        )
    return chain


def frames(q, jaw_rad=0.0):
    """Map URDF link names to 4×4 world-from-link transforms."""
    angles = _array([*_array(q, (5,)), jaw_rad], (6,))
    poses = {"base_link": np.eye(4)}
    for i, (parent, child, origin) in enumerate(_chain()):
        t = poses[parent] @ origin
        if i < len(angles):
            c, s = cos(angles[i]), sin(angles[i])
            t[:, :2] = t[:, :2] @ [[c, -s], [s, c]]
        poses[child] = t
    return poses


def _vertices(shape):
    if shape.tag == "box":
        return np.array(list(product((-0.5, 0.5), repeat=3))) * _vector(
            shape.get("size")
        )
    if shape.tag != "mesh":
        raise ValueError(f"Unsupported collision geometry {shape.tag}")
    # Binary STL has an 80-byte header, a triangle count, then 50-byte records.
    path = URDF.parent / shape.get("filename")
    record = np.dtype(
        [("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")]
    )
    with path.open("rb") as f:
        f.seek(80)
        count = int.from_bytes(f.read(4), "little")
        triangles = np.fromfile(f, dtype=record)
    points = triangles["vertices"].reshape(-1, 3)
    if not count or len(triangles) != count or not np.isfinite(points).all():
        raise ValueError(f"Invalid collision mesh {path.name}")
    return np.unique(points, axis=0) * _vector(shape.get("scale", "1 1 1"))


@cache
def _collisions():
    geometry = {}
    for link in _model().findall("link"):
        name = link.get("name")
        if name == "base_link":
            continue
        for collision in link.findall("collision"):
            t = _origin(collision)
            shape = collision.find("geometry")[0]
            points = _vertices(shape) @ t[:3, :3].T + t[:3, 3]
            geometry.setdefault(name, []).append(
                (Path(shape.get("filename", "")).stem, points)
            )
    return geometry


def link_heights(q, jaw_rad):
    """Minimum world Z per moving link, including the wrist camera and mount."""
    poses = frames(q, jaw_rad)
    return {
        name: float(
            min((points @ poses[name][2, :3]).min() for _, points in parts)
            + poses[name][2, 3]
        )
        for name, parts in _collisions().items()
    }


def clearance(q, jaw_rad, table_z=0.0):
    """Lowest moving collision surface above the plane. Negative means penetration."""
    if not isfinite(table_z):
        raise ValueError("Expected finite table height")
    return min(link_heights(q, jaw_rad).values()) - table_z


def path_clearance(q0, q1, jaw_rad, table_z=0.0, *, end_jaw_rad=None, step_deg=1.0):
    """Minimum sampled clearance on a linear joint segment, including both ends.

    Samples differ by at most step_deg in each joint, including the jaw.
    This is not a continuous lower bound. Check the actual controller path too.
    """
    if not isfinite(step_deg) or step_deg <= 0:
        raise ValueError("Expected positive finite step_deg")
    start = _array([*_array(q0, (5,)), jaw_rad], (6,))
    end = _array(
        [*_array(q1, (5,)), jaw_rad if end_jaw_rad is None else end_jaw_rad], (6,)
    )
    intervals = max(1, ceil(abs(end - start).max() / radians(step_deg)))
    return min(
        clearance(a[:5], a[5], table_z) for a in np.linspace(start, end, intervals + 1)
    )


@cache
def _pad_points():
    # Select the inner edge in the last 2 mm of each rigid pad at zero jaw
    # angle. Centre across its width so STL triangle density cannot bias Y.
    poses = frames(np.zeros(5))
    tips = []
    for link, mesh, sign in ((FIXED, "fixed_finger", 1), (MOVING, "moving_finger", -1)):
        points = dict(_collisions()[link])[mesh]
        tool_from_link = np.linalg.inv(poses[TOOL]) @ poses[link]
        p = points @ tool_from_link[:3, :3].T + tool_from_link[:3, 3]
        cap = p[p[:, 2] >= p[:, 2].max() - 0.002]
        tip = cap[np.argmin(sign * cap[:, 0])].copy()
        tip[1] = (cap[:, 1].min() + cap[:, 1].max()) / 2
        tips.append(np.linalg.solve(tool_from_link, [*tip, 1]))
    return tips


def jaw_tips(q, jaw_rad):
    """Approximate inner distal pad reference points (fixed, moving) in world XYZ."""
    poses = frames(q, jaw_rad)
    fixed, moving = _pad_points()
    return (poses[FIXED] @ fixed)[:3], (poses[MOVING] @ moving)[:3]


def jaw_center(q, jaw_rad):
    """Midpoint of the two pad references. It moves relative to the tool frame."""
    a, b = jaw_tips(q, jaw_rad)
    return (a + b) / 2


def jaw_gap(jaw_rad):
    """Signed separation along tool X at distal pad references, before deformation."""
    q = np.zeros(5)
    a, b = jaw_tips(q, jaw_rad)
    return float((a - b) @ frames(q)[TOOL][:3, 0])


def jaw_angle(opening, *, closed_rad, open_rad):
    """Map RUA's [0,1] opening using the active profile's calibrated endpoints."""
    if (
        not 0 <= opening <= 1
        or not isfinite(closed_rad)
        or not isfinite(open_rad)
        or closed_rad >= open_rad
    ):
        raise ValueError("Expected fractional opening and ordered finite jaw endpoints")
    return closed_rad + opening * (open_rad - closed_rad)


def _camera(q, K, board_from_camera):
    # URDF specifies the board only. Identity assumes board origin, +Z forward,
    # +X image right, +Y down. Real lens offset, image rotation and mirroring
    # need calibration against known points before using any result for motion.
    intrinsics = _array(K, (3, 3))
    if (
        intrinsics[0, 0] <= 0
        or intrinsics[1, 1] <= 0
        or intrinsics[1, 0] != 0
        or not np.allclose(intrinsics[2], [0, 0, 1])
    ):
        raise ValueError("Expected a pinhole camera matrix in pixels")
    camera = frames(q)[BOARD]
    if board_from_camera is not None:
        t = _array(board_from_camera, (4, 4))
        rotation = t[:3, :3]
        if (
            not np.allclose(t[3], [0, 0, 0, 1])
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
            or np.linalg.det(rotation) <= 0
        ):
            raise ValueError("Expected a rigid camera-to-board transform")
        camera = camera @ t
    return camera, intrinsics


def project(q, world_point, K, *, board_from_camera=None):
    """Ideal undistorted pixel (u,v). Board axes are uncalibrated by default."""
    t, k = _camera(q, K, board_from_camera)
    local = t[:3, :3].T @ (_array(world_point, (3,)) - t[:3, 3])
    if local[2] <= 1e-9:
        raise ValueError("Point is behind or on the camera plane")
    return (k @ local)[:2] / local[2]


def unproject(q, pixel, K, plane_z=0.0, *, board_from_camera=None):
    """Intersect an undistorted pixel ray with a world Z plane, subject to calibration."""
    t, k = _camera(q, K, board_from_camera)
    direction = t[:3, :3] @ np.linalg.solve(k, [*_array(pixel, (2,)), 1])
    if not isfinite(plane_z) or abs(direction[2]) < 1e-9:
        raise ValueError("Invalid plane or ray parallel to plane")
    distance = (plane_z - t[2, 3]) / direction[2]
    if distance <= 0:
        raise ValueError("Plane is behind or on the camera")
    return t[:3, 3] + distance * direction
