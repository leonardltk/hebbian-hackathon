"""Recover positions in metres from rectified, synchronized RGB observations."""

import math
from dataclasses import dataclass

import numpy as np


class Unobserved(ValueError):
    """A required feature is absent or does not support a unique measurement."""


@dataclass(frozen=True)
class Camera:
    """Pinhole calibration in the arm base frame. Coordinates refer to pixel edges."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    origin: tuple[float, float, float]
    right: tuple[float, float, float]
    down: tuple[float, float, float]
    forward: tuple[float, float, float]

    def __post_init__(self):
        axes = np.array([self.right, self.down, self.forward])
        if (
            min(self.width, self.height, self.fx, self.fy) <= 0
            or not np.isfinite([self.fx, self.fy, self.cx, self.cy, *self.origin]).all()
            or axes.shape != (3, 3)
            or not np.allclose(axes @ axes.T, np.eye(3), atol=1e-5)
            or np.linalg.det(axes) < 0
        ):
            raise ValueError("Invalid camera calibration")

    def rays(self, uv):
        uv = (np.asarray(uv) - [self.cx, self.cy]) / [self.fx, self.fy]
        return uv @ np.array([self.right, self.down]) + self.forward

    def plane(self, uv, height):
        rays = self.rays(uv)
        if np.any(rays[..., 2] >= -1e-6):
            raise Unobserved("Camera does not look down on the measurement plane")
        return self.origin[:2] + rays[..., :2] * ((height - self.origin[2]) / rays[..., 2:3])

    def pixels(self, rgb, *, cup=False):
        if rgb.shape != (self.height, self.width, 3) or rgb.dtype != np.uint8:
            raise Unobserved("Image does not match the calibrated RGB sensor")
        r, g, b = rgb.transpose(2, 0, 1)
        if cup:
            # The selected cup has a solid teal floor and transparent sides.
            red = r.astype(np.int16)
            mask = (g > red + 60) & (b > red + 55)
        else:
            mask = (r > 100) & (g < 0.40 * r) & (b < (r >> 1))
        y, x = np.nonzero(mask)
        if (
            len(x) < 24
            or x.min() == 0
            or y.min() == 0
            or x.max() == self.width - 1
            or y.max() == self.height - 1
        ):
            raise Unobserved("Missing or clipped color marker")
        pixels = np.column_stack([x, y]) + 0.5
        if not cup:
            area = np.prod(np.ptp(pixels, axis=0) + 1)
            if len(x) < 0.30 * area or any(
                np.max(np.diff(np.unique(axis)), initial=0) > 2 for axis in (x, y)
            ):
                raise Unobserved("Ambiguous capsule marker")
        return pixels


@dataclass(frozen=True)
class ImageSet:
    """One synchronized exposure in a shared clock domain, after rectification."""

    time_s: float
    overhead: np.ndarray
    front: np.ndarray
    diagonal: np.ndarray


@dataclass(frozen=True)
class Props:
    radius: float = 0.008
    half_segment: float = 0.005
    cup_radius: float = 0.045
    floor_radius: float = 0.048
    floor_height: float = 0.004
    rim: float = 0.080

    @property
    def crossing_height(self):
        return self.rim + self.radius + self.half_segment


def circle(points, radius):
    """Fit the selected circular floor even when the arm covers part of its edge."""
    spread = np.ptp(points, axis=0)
    if max(spread) > 2 * radius + 0.002 or min(spread) < radius * 1.25:
        raise Unobserved("Multiple cups or an incomplete target outline")
    # A visible arc longer than a semicircle contains an approximate diameter.
    left = points[0]
    for _ in range(3):
        right = points[np.argmax(np.sum((points - left) ** 2, axis=1))]
        mid = (left + right) / 2
        left = right
    for _ in range(5):
        delta = points - mid
        distances = np.linalg.norm(delta, axis=1)
        edge = distances > radius - 0.0015
        if edge.sum() < 20:
            raise Unobserved("Too few visible pixels on the target boundary")
        vectors = delta[edge] / distances[edge, None]
        change = np.linalg.lstsq(vectors, distances[edge] - radius + 0.00075, rcond=None)[0]
        mid += change
    if (
        np.linalg.norm(change) > 0.0005
        or distances.max() > radius + 0.0015
        or np.linalg.eigvalsh(vectors.T @ vectors).min() < 0.15 * len(vectors)
    ):
        raise Unobserved("Target outline is not consistent with one calibrated cup")
    return tuple(map(float, mid))


@dataclass(frozen=True)
class Vision:
    overhead: Camera
    front: Camera
    diagonal: Camera
    props: Props = Props()

    def target(self, images):
        pixels = self.overhead.pixels(images.overhead, cup=True)
        points = self.overhead.plane(pixels, self.props.floor_height)
        return circle(points, self.props.floor_radius)

    def tabletop(self, images):
        """Estimate the center and undirected long axis of a horizontal capsule."""
        pixels = self.overhead.pixels(images.overhead)
        xy = self.overhead.plane(pixels, self.props.radius)
        center = xy.mean(0)
        _, axes = np.linalg.eigh(np.cov(xy.T))
        short, long = np.ptp(xy @ axes, axis=0)
        expected = [2 * self.props.radius, 2 * (self.props.radius + self.props.half_segment)]
        if not np.allclose([short, long], expected, rtol=0, atol=0.003):
            raise Unobserved("The visible object does not match a tabletop capsule")
        if np.linalg.norm(np.array(self.spatial(images)) - [*center, self.props.radius]) > 0.004:
            raise Unobserved("Side views do not confirm the tabletop location")
        return tuple(map(float, center)), math.atan2(axes[1, 1], axes[0, 1])

    def spatial(self, images):
        """Triangulate the red capsule center without assuming it is on a plane."""
        origins, rays, sizes = [], [], []
        for camera, image in ((self.front, images.front), (self.diagonal, images.diagonal)):
            pixels = camera.pixels(image)
            ray = camera.rays(pixels.mean(0))
            rays.append(ray / np.linalg.norm(ray))
            origins.append(camera.origin)
            sizes.append(np.ptp(pixels, axis=0) / [camera.fx, camera.fy])
        matrix = np.column_stack([rays[0], -rays[1]])
        if np.linalg.cond(matrix) > 10:
            raise Unobserved("Insufficient stereo baseline")
        lengths = np.linalg.lstsq(matrix, np.subtract(*origins[::-1]), rcond=None)[0]
        points = np.asarray(origins) + lengths[:, None] * rays
        if (
            np.any(lengths <= 0)
            or np.linalg.norm(points[0] - points[1]) > 0.005
            or np.max(lengths[:, None] * sizes) > 2 * (self.props.radius + self.props.half_segment) + 0.009
        ):
            raise Unobserved("Side views do not identify the same capsule")
        return tuple(map(float, points.mean(0)))
