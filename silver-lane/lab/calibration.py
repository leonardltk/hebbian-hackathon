"""Offline world ↔ camera geometry. World lengths are metres, pixels are (u, v).

Use intrinsics for the actual lens, resolution and crop. PnP estimates pose
only. A low fitting error cannot validate an assumed focal length, resolve
planar ambiguity or bound errors outside the landmarks. Check independent
points across the workspace and at the intended heights before using a fit.
"""

from dataclasses import dataclass
from math import isfinite

from cup_tracker.vision import cv, np


def _points(value, width):
    a = np.asarray(value, dtype=float)
    if (
        a.ndim not in (1, 2)
        or a.shape[-1] != width
        or not a.size
        or not np.isfinite(a).all()
    ):
        raise ValueError(f"Expected finite points with {width} coordinates each")
    return np.ascontiguousarray(a)


def _lens(K, distortion):
    k = np.array(K, dtype=float, copy=True)
    if (
        k.shape != (3, 3)
        or not np.isfinite(k).all()
        or min(k[0, 0], k[1, 1]) <= 0
        or k[0, 1] != 0
        or k[1, 0] != 0
        or not np.array_equal(k[2], [0, 0, 1])
    ):
        raise ValueError(
            "Expected a zero-skew intrinsic matrix with positive focal lengths"
        )
    d = (
        np.zeros(5)
        if distortion is None
        else np.array(distortion, dtype=float).squeeze()
    )
    if d.ndim != 1 or d.size not in (4, 5, 8, 12, 14) or not np.isfinite(d).all():
        raise ValueError("Expected an OpenCV pinhole distortion vector")
    return k, d


@dataclass(frozen=True)
class Reprojection:
    """Euclidean residuals, in correspondence order, measured in pixels."""

    errors_px: tuple[float, ...]

    @property
    def rms_px(self):
        return float(np.sqrt(np.mean(np.square(self.errors_px))))

    @property
    def max_px(self):
        return max(self.errors_px)


class Camera:
    """Known rigid pose. Optical axes are +X right, +Y down and +Z forward."""

    def __init__(self, K, world_from_camera, distortion=None):
        self.K, self.distortion = _lens(K, distortion)
        t = np.array(world_from_camera, dtype=float, copy=True)
        if (
            t.shape != (4, 4)
            or not np.isfinite(t).all()
            or not np.array_equal(t[3], [0, 0, 0, 1])
            or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-7, rtol=0)
            or np.linalg.det(t[:3, :3]) < 0
        ):
            raise ValueError("Expected a rigid world-from-camera transform")
        self.world_from_camera = t
        for a in (self.K, self.distortion, t):
            a.setflags(write=False)

    def project(self, points_m):
        """Project one XYZ or N×3 world points to distorted image pixels."""
        xyz = _points(points_m, 3)
        t = self.world_from_camera
        local = (xyz.reshape(-1, 3) - t[:3, 3]) @ t[:3, :3]
        if np.any(local[:, 2] <= 1e-9):
            raise ValueError("Point on or behind the camera plane")
        uv, _ = cv.projectPoints(
            local, np.zeros(3), np.zeros(3), self.K, self.distortion
        )
        uv = _points(uv.reshape(-1, 2), 2)
        return uv[0] if xyz.ndim == 1 else uv

    def backproject(self, pixels, plane_z):
        """Intersect one pixel or N×2 pixels with a specified horizontal world plane."""
        uv = _points(pixels, 2)
        undistort = getattr(cv, "undistortPointsIter", cv.undistortPoints)
        xy = undistort(
            uv.reshape(-1, 1, 2),
            self.K,
            self.distortion,
            R=None,
            P=None,
            criteria=(cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 40, 1e-10),
        ).reshape(-1, 2)
        t = self.world_from_camera
        rays = np.column_stack((xy, np.ones(len(xy)))) @ t[:3, :3].T
        if not isfinite(plane_z) or np.any(np.abs(rays[:, 2]) < 1e-9):
            raise ValueError("Invalid plane height or parallel ray")
        distances = (plane_z - t[2, 3]) / rays[:, 2]
        if np.any(distances <= 0):
            raise ValueError("Plane on or behind the camera")
        points = t[:3, 3] + rays * distances[:, None]
        if not np.allclose(self.project(points), uv.reshape(-1, 2), atol=1e-5, rtol=0):
            raise ValueError("Lens inversion did not converge")
        return points[0] if uv.ndim == 1 else points

    def validate(self, world_points_m, pixels, *, max_error_px=None):
        """Check all correspondences. An optional limit applies to the worst point."""
        uv = _points(pixels, 2)
        predicted = self.project(world_points_m)
        if predicted.shape != uv.shape:
            raise ValueError("Expected paired world and pixel measurements")
        errors = np.linalg.norm((predicted - uv).reshape(-1, 2), axis=1)
        report = Reprojection(tuple(map(float, errors)))
        if max_error_px is not None:
            if not isfinite(max_error_px) or max_error_px < 0:
                raise ValueError("Expected a finite non-negative pixel threshold")
            if report.max_px > max_error_px:
                raise ValueError(
                    f"Reprojection error {report.max_px:.3f} px exceeds limit"
                )
        return report


def fit_camera(world_points_m, pixels, K, distortion=None, *, max_error_px=None):
    """Estimate the world pose from paired landmarks and supplied intrinsics.

    Uses every correspondence. No point is silently discarded. For a planar
    board, confirm the chosen pose with held-out points above the board.
    """
    xyz = _points(world_points_m, 3)
    uv = _points(pixels, 2)
    k, d = _lens(K, distortion)
    if xyz.ndim != 2 or len(xyz) < 4 or uv.shape != (len(xyz), 2):
        raise ValueError("Expected at least four paired landmarks")
    for pts in (xyz, uv):
        if (
            len(np.unique(pts, axis=0)) != len(pts)
            or np.linalg.matrix_rank(pts - pts.mean(0)) < 2
        ):
            raise ValueError("Expected distinct, non-collinear landmarks")
    try:
        ok, rvec, tvec = cv.solvePnP(xyz, uv, k, d, flags=cv.SOLVEPNP_SQPNP)
        if not ok:
            raise ValueError("No PnP solution")
        rvec, tvec = cv.solvePnPRefineLM(xyz, uv, k, d, rvec, tvec)
        rotation = cv.Rodrigues(rvec)[0].T
    except cv.error as exc:
        raise ValueError("PnP failed for these correspondences") from exc
    t = np.eye(4)
    t[:3, :3] = rotation
    t[:3, 3] = -rotation @ tvec.ravel()
    camera = Camera(k, t, d)
    camera.validate(xyz, uv, max_error_px=max_error_px)
    return camera
