"""Measure the selected colored props in calibrated RGB images, without plant state."""

import math
from dataclasses import dataclass

import numpy as np

from ..trials.vision import Camera, Unobserved, circle
from .sensors import Frame, TaskGeometry


@dataclass(frozen=True)
class PickupView:
    xy: tuple[float, float]
    heading_rad: float
    image_axis_deg: float
    plate_xy: tuple[float, float]
    center_px: tuple[float, float]


class PartialView(Unobserved):
    """A visible fragment for review, never a pose for motion."""

    def __init__(self, center_px):
        super().__init__("Partial or overlapping pill on support")
        self.center_px = center_px


def pixels(image, feature):
    # Ignore isolated render highlights. Never impute an object from the tool pose.
    r, g, b = image.transpose(2, 0, 1).astype(np.int16)
    if feature == "cup":
        mask = (r > 47) & (r > 4 * g) & (b * 10 > g * 16) & (r * 10 > b * 17)
    elif feature == "plate":
        mask = (r > 30) & (b * 10 > 11 * r) & (r * 10 > 16 * g)
    elif feature == "pill":
        mask = (r > 38) & (r * 4 > 7 * g) & (g * 100 > 126 * b) & (r * 10 > 28 * b)
    else:
        raise ValueError(feature)
    y, x = np.nonzero(mask)
    if len(x) < 12:
        raise Unobserved(f"Missing {feature}")
    if len(x) > image.shape[0] * image.shape[1] / 5:
        raise Unobserved(f"Excessive {feature} mask")
    padded = np.pad(mask, 1)
    neighbors = sum(
        padded[y + i, x + j].astype(np.uint8) for i in range(3) for j in range(3)
    )
    valid = neighbors >= 4
    xy = np.c_[x[valid], y[valid]] + 0.5
    if (
        len(xy) < 12
        or (xy.min(0) < 1).any()
        or (xy.max(0) > np.array(image.shape[:2][::-1]) - 1).any()
    ):
        raise Unobserved(f"Clipped or incomplete {feature}")
    return xy


def groups(points, gap=3, *, minimum=20):
    """Separate disconnected objects, including two pills on one support."""
    # Connectivity in the sparse pixel set, evaluated only during acquisition.
    todo = set(map(tuple, points.astype(int)))
    pieces = []
    while todo:
        stack = [todo.pop()]
        region = []
        while stack:
            x, y = stack.pop()
            region.append((x, y))
            for i in range(x - gap, x + gap + 1):
                for j in range(y - gap, y + gap + 1):
                    if (i, j) in todo:
                        todo.remove((i, j))
                        stack.append((i, j))
        if len(region) >= minimum:
            pieces.append(np.asarray(region, dtype=float) + 0.5)
    return sorted(pieces, key=lambda part: tuple(part.mean(0)))


def project(camera, xyz):
    vec = np.subtract(xyz, camera.origin)
    depth = vec @ camera.forward
    if depth <= 0:
        raise Unobserved("Point behind camera")
    return np.array(
        [
            camera.cx + camera.fx * (vec @ camera.right) / depth,
            camera.cy + camera.fy * (vec @ camera.down) / depth,
        ]
    )


def triangulate(lines):
    mats = [np.eye(3) - np.outer(ray, ray) for _, ray in lines]
    system = sum(mats)
    if np.linalg.cond(system) > 40:
        raise Unobserved("Insufficient stereo baseline")
    xy = np.linalg.solve(
        system, sum(a @ origin for a, (origin, _) in zip(mats, lines, strict=True))
    )
    if any((xy - origin) @ ray <= 0 for origin, ray in lines):
        raise Unobserved("Impossible camera depth")
    errors = [
        np.linalg.norm(a @ (xy - origin))
        for a, (origin, _) in zip(mats, lines, strict=True)
    ]
    return xy, max(errors)


class Perception:
    def __init__(self, calibration: dict[str, Camera], geometry: TaskGeometry):
        if "overhead" not in calibration or len(calibration) < 3:
            raise ValueError(
                "Calibrated overhead and at least two side cameras required"
            )
        self.cameras = calibration
        self.geometry = geometry
        self.unselected_support = ()
        self.off_support = ()

    def track_selected(self, views, selected):
        """Exclude only the other measured support positions, never simulator truth."""
        self.unselected_support = tuple(
            (*v.xy, self.geometry.support_z + self.geometry.radius)
            for v in views
            if v != selected
        )

    def target(self, frame: Frame):
        camera = self.cameras["overhead"]
        points = camera.plane(
            pixels(frame.images["overhead"], "cup"), self.geometry.floor_z
        )
        return circle(points, self.geometry.floor_radius)

    def support_overlap(self, initial: Frame, now: Frame):
        """Compare the purple support silhouette in independent, fixed side views."""
        result = {}
        for name in self.cameras:
            if name == "overhead":
                continue

            def indices(frame, key=name):
                uv = pixels(frame.images[key], "plate").astype(int)
                return uv[:, 1] * self.cameras[key].width + uv[:, 0]

            try:
                before, after = indices(initial), indices(now)
            except Unobserved:
                continue
            shared = len(np.intersect1d(before, after, assume_unique=True))
            result[name] = shared / (len(before) + len(after) - shared)
        return result

    def candidates(self, frame: Frame):
        cam = self.cameras["overhead"]
        image = frame.images["overhead"]
        geom = self.geometry
        center = circle(
            cam.plane(pixels(image, "plate"), geom.support_z), geom.plate_radius
        )
        out = []
        off_support = []
        for uv in groups(pixels(image, "pill")):
            xy = cam.plane(uv, geom.support_z + geom.radius)
            midpoint = xy.mean(0)
            if math.dist(midpoint, center) > geom.plate_radius:
                # Table-height projection is only an exclusion mask. A loose
                # component cannot provide positive evidence of a held pill.
                floor_xy = cam.plane(uv, geom.radius).mean(0)
                off_support.append((*map(float, floor_xy), geom.radius))
                continue
            _, axes = np.linalg.eigh(np.cov(xy.T))
            short, long = np.ptp(xy @ axes, axis=0)
            if not np.allclose(
                [short, long],
                [2 * geom.radius, 2 * geom.half_length],
                rtol=0,
                atol=0.003,
            ):
                raise PartialView(tuple(map(float, uv.mean(0))))
            angle = math.atan2(axes[1, 1], axes[0, 1]) % math.pi
            _, uv_axes = np.linalg.eigh(np.cov(uv.T))
            orientation = math.degrees(math.atan2(uv_axes[1, 1], uv_axes[0, 1])) % 180
            out.append(
                PickupView(
                    tuple(map(float, midpoint)),
                    angle,
                    orientation,
                    center,
                    tuple(map(float, uv.mean(0))),
                )
            )
        if not out:
            raise Unobserved("No matching horizontal pill on the selected support")
        self.off_support = tuple(off_support)
        return out

    def spatial(self, frame: Frame, *, near=None):
        """Intersect synchronized rays. A prior only selects pixels within the image."""
        lines = []
        for name, cam in self.cameras.items():
            if name == "overhead":
                continue
            try:
                uv = pixels(frame.images[name], "pill")
                excluded = self.unselected_support + self.off_support
                if excluded:
                    pieces = groups(uv, minimum=4)
                    eligible = []
                    fragments = []
                    for piece in pieces:
                        center = piece.mean(0)
                        if any(
                            np.linalg.norm(center - project(cam, xyz))
                            * np.linalg.norm(np.subtract(xyz, cam.origin))
                            / cam.fx
                            < 0.011
                            for xyz in excluded
                        ):
                            continue
                        if len(piece) >= 20:
                            eligible.append(piece)
                        elif near is not None:
                            # A finger can hide the middle of the selected pill.
                            # Only recover small, separate ends inside its measured
                            # footprint. A fragment cannot establish a new object.
                            scale = (
                                np.linalg.norm(np.subtract(near, cam.origin)) / cam.fx
                            )
                            if (
                                np.max(
                                    np.linalg.norm(piece - project(cam, near), axis=1)
                                )
                                * scale
                                <= self.geometry.half_length + 0.002
                            ):
                                fragments.append(piece)
                    if len(eligible) != 1:
                        continue
                    uv = np.vstack([eligible[0], *fragments])
                if near is not None:
                    p = project(cam, near)
                    scale = np.linalg.norm(np.subtract(near, cam.origin)) / cam.fx
                    uv = uv[np.linalg.norm(uv - p, axis=1) * scale < 0.030]
                if len(uv) < 16 or np.ptp(uv, axis=0).max() > cam.fx * 0.062:
                    continue
                ray = cam.rays(uv.mean(0))
                lines.append((np.asarray(cam.origin), ray / np.linalg.norm(ray)))
            except Unobserved:
                continue
        if len(lines) < 2:
            raise Unobserved("No independent stereo confirmation of the pill")
        xyz, residual = triangulate(lines)
        if residual > 0.009:
            raise Unobserved("Side cameras disagree on pill location")
        return tuple(map(float, xyz))
