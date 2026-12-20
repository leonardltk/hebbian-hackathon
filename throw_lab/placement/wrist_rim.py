"""Pure RGB fitting of a partial white cup lip in a moving wrist image.

This is a two-recording development detector, not camera calibration. A fit
contains image coordinates only, with +u right and +v down. No prior center,
device, network client, actuator or metric coordinate is used or imported.
"""

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class RimFit:
    center: tuple[float, float]
    radius_px: float
    residual_px: float
    supported_fraction: float
    confidence: float
    visible_fraction: float
    arc_span_deg: float
    condition: float
    interior_smooth_fraction: float


@dataclass(frozen=True)
class RimDetection:
    status: Literal["observed", "missing", "ambiguous", "low_confidence"]
    center: tuple[float, float] | None = None
    radius_px: float | None = None
    residual_px: float | None = None
    supported_fraction: float = 0.0
    confidence: float = 0.0
    candidates: tuple[RimFit, ...] = ()
    reasons: tuple[str, ...] = ()


def _image(rgb):
    if (
        not isinstance(rgb, np.ndarray)
        or rgb.dtype != np.uint8
        or rgb.ndim != 3
        or rgb.shape[2] != 3
        or min(rgb.shape[:2]) < 32
    ):
        raise ValueError("Expected uint8 RGB image of at least 32 x 32")
    return rgb.astype(float)


def _points(data, scale):
    light = data.mean(2)
    jump = np.zeros(light.shape)
    pad = max(2, round(3 * scale))
    # A white lip is a local bright ridge. Black cables produce dark ridges.
    for dy, dx in ((0, pad), (pad, 0), (pad, pad), (pad, -pad)):
        contrast = (
            light
            - (np.roll(light, (dy, dx), (0, 1)) + np.roll(light, (-dy, -dx), (0, 1)))
            / 2
        )
        jump = np.maximum(jump, contrast)
    valid = (
        (light > 165) & (data.min(2) > 125) & (np.ptp(data, axis=2) < 65) & (jump > 7)
    )
    valid[:pad] = valid[-pad:] = False
    valid[:, :pad] = valid[:, -pad:] = False
    y, x = np.nonzero(valid)
    return np.c_[x, y].astype(float), light


def _circle(points):
    mean = points.mean(0)
    p = points - mean
    design = np.c_[2 * p, np.ones(len(p))]
    result, _, rank, _ = np.linalg.lstsq(design, (p**2).sum(1), rcond=None)
    if rank < 3:
        return None
    center = result[:2] + mean
    radius = np.sqrt(max(0, result[2] + (result[:2] ** 2).sum()))
    return center, float(radius)


def _seeds(points, radius_range, scale):
    rng = np.random.default_rng(0)
    if len(points) > 4500:
        points = points[rng.choice(len(points), 4500, replace=False)]
    indices = rng.integers(0, len(points), size=(7000, 3))
    triples = points[indices]
    first = triples[:, 0]
    u, v = triples[:, 1] - first, triples[:, 2] - first
    determinant = 2 * (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    valid = abs(determinant) > 150 * scale**2
    first, u, v, determinant = first[valid], u[valid], v[valid], determinant[valid]
    uu, vv = (u * u).sum(1), (v * v).sum(1)
    offset = np.c_[
        (uu * v[:, 1] - vv * u[:, 1]) / determinant,
        (u[:, 0] * vv - v[:, 0] * uu) / determinant,
    ]
    centers = first + offset
    radii = np.linalg.norm(offset, axis=1)
    valid = (radii >= radius_range[0]) & (radii <= radius_range[1])
    centers, radii = centers[valid], radii[valid]
    seeds = []
    # Bounded batches avoid an unbounded models x points allocation.
    for start in range(0, len(centers), 100):
        c, r = centers[start : start + 100], radii[start : start + 100]
        distances = np.sqrt(((points[None] - c[:, None]) ** 2).sum(2))
        scores = (abs(distances - r[:, None]) < 2.5 * scale).sum(1)
        for index in np.argsort(scores)[-15:]:
            seeds.append((int(scores[index]), c[index], float(r[index])))
    seeds.sort(key=lambda row: row[0], reverse=True)
    distinct = []
    for score, center, radius in seeds:
        if all(
            math.dist(center, other[1]) > 8 * scale
            or abs(radius - other[2]) > 6 * scale
            for other in distinct
        ):
            distinct.append((score, center, radius))
        if len(distinct) == 25:
            break
    return [(center, radius) for _, center, radius in distinct]


def _profile(light, center, radius, scale):
    theta = np.linspace(0, 2 * np.pi, 144, endpoint=False)
    unit = np.c_[np.cos(theta), np.sin(theta)]
    offsets = np.linspace(-6, 6, 13) * scale
    uv = center + (radius + offsets[:, None, None]) * unit
    h, w = light.shape
    available = (
        (uv[..., 0] >= 1)
        & (uv[..., 0] < w - 1)
        & (uv[..., 1] >= 1)
        & (uv[..., 1] < h - 1)
    ).all(0)
    indices = np.rint(uv).astype(int)
    values = light[
        np.clip(indices[..., 1], 0, h - 1), np.clip(indices[..., 0], 0, w - 1)
    ]
    peak_index = np.argmax(values[3:-3], axis=0) + 3
    peaks = values[peak_index, np.arange(len(theta))]
    supported = (
        available
        & (peaks > 170)
        & (peaks > values[:2].mean(0) + 5)
        & (peaks > values[-2:].mean(0) + 5)
    )
    # Reject single-pixel chance crossings rather than treating them as an arc.
    supported &= np.roll(supported, 1) | np.roll(supported, -1)
    points = center + (radius + offsets[peak_index, None]) * unit
    return points[supported], supported, available


def _assess(points, light, center, radius, scale, bounds):
    for _ in range(3):
        distance = np.linalg.norm(points - center, axis=1)
        selected = points[abs(distance - radius) < 2.5 * scale]
        if len(selected) < 60 * scale:
            return None
        result = _circle(selected)
        if result is None:
            return None
        center, radius = result
    # Verify a bright ridge along each circle normal. Merely intersecting many
    # white image pixels also fits random table texture and is not rim evidence.
    for _ in range(3):
        selected, supported, _available = _profile(light, center, radius, scale)
        if len(selected) < 35:
            return None
        result = _circle(selected)
        if result is None:
            return None
        center, radius = result
    if not bounds[0] <= radius <= bounds[1]:
        return None
    distance = np.linalg.norm(selected - center, axis=1)
    residual = float(np.sqrt(np.mean((distance - radius) ** 2)))
    fraction = float(supported.mean())
    indices = np.flatnonzero(supported)
    if len(indices) < 12:
        return None
    gaps = np.diff(np.r_[indices, indices[0] + 144])
    span = float((145 - gaps.max()) * 2.5)
    unit = (selected - center) / distance[:, None]
    jacobian = np.c_[unit, np.ones(len(unit))]
    condition = float(np.linalg.cond(jacobian.T @ jacobian))
    yy, xx = np.indices(light.shape)
    # Test the inner wall next to the lip. The center can be covered by
    # several dark pills, even when the rim is fully visible.
    distance_sq = (xx - center[0]) ** 2 + (yy - center[1]) ** 2
    wall = (distance_sq >= (radius * 0.70) ** 2) & (distance_sq < (radius * 0.92) ** 2)
    if wall.sum() < 200 * scale**2:
        return None
    texture = np.maximum(
        abs(np.diff(light, axis=0, append=light[-1:])),
        abs(np.diff(light, axis=1, append=light[:, -1:])),
    )
    smooth = float((texture[wall] < 14).mean())
    bright = float((light[wall] > 105).mean())
    theta = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    ring = center + radius * np.c_[np.cos(theta), np.sin(theta)]
    h, w = light.shape
    visible = float(
        (
            (ring[:, 0] >= 3)
            & (ring[:, 0] < w - 3)
            & (ring[:, 1] >= 3)
            & (ring[:, 1] < h - 3)
        ).mean()
    )
    if fraction < 0.25 or span < 100 or smooth < 0.84 or bright < 0.78:
        return None
    # Residual is fit scatter, not calibrated center accuracy or a depth bound.
    confidence = float(
        np.clip(
            0.45
            + fraction * 0.55
            - residual / (12 * scale)
            - max(0, math.log10(max(condition, 1)) - 1.5) * 0.10,
            0,
            0.95,
        )
    )
    return RimFit(
        tuple(map(float, center)),
        radius,
        residual,
        fraction,
        confidence,
        visible,
        span,
        condition,
        smooth,
    )


def detect_wrist_rim(
    rgb: np.ndarray, *, radius_range: tuple[float, float] | None = None
) -> RimDetection:
    """Fit a new circle from the current image, including circles cut by its edges.

    Radius bounds express expected apparent cup size, not its position. Defaults
    span 70-125px at 320px image width. No known center or last fit is accepted.
    Small arcs and competing rims return no selected center. Confidence is a
    development score, not a probability. Strong perspective/ellipses need a
    different calibrated model and are deliberately not extrapolated here.
    """
    data = _image(rgb)
    scale = rgb.shape[1] / 320
    bounds = (70 * scale, 125 * scale) if radius_range is None else radius_range
    if (
        len(bounds) != 2
        or not np.isfinite(bounds).all()
        or not 5 <= bounds[0] < bounds[1]
        or bounds[1] > max(rgb.shape[:2]) * 2
    ):
        raise ValueError("Invalid apparent-radius bounds")
    points, light = _points(data, scale)
    if len(points) < 100 * scale:
        return RimDetection("missing", reasons=("Insufficient white rim pixels",))
    fits = []
    for center, radius in _seeds(points, bounds, scale):
        fit = _assess(points, light, center, radius, scale, bounds)
        if fit is None:
            continue
        if all(
            math.dist(fit.center, other.center) > 8 * scale
            or abs(fit.radius_px - other.radius_px) > 6 * scale
            for other in fits
        ):
            fits.append(fit)
    fits.sort(
        key=lambda fit: fit.supported_fraction / (1 + fit.residual_px / scale),
        reverse=True,
    )
    if not fits:
        return RimDetection(
            "missing",
            reasons=("No supported white circular lip with a smooth visible interior",),
        )
    best = fits[0]
    rivals = [
        fit
        for fit in fits[1:]
        if math.dist(fit.center, best.center) > 12 * scale
        and fit.supported_fraction >= best.supported_fraction * 0.8
    ]
    if rivals:
        return RimDetection(
            "ambiguous",
            candidates=tuple(fits),
            confidence=best.confidence,
            reasons=("Competing supported white rims",),
        )
    if (
        best.condition > 160
        or best.residual_px > 1.7 * scale
        or best.supported_fraction < 0.34
    ):
        return RimDetection(
            "low_confidence",
            candidates=tuple(fits),
            confidence=best.confidence,
            reasons=("Visible arc insufficient for a stable center",),
        )
    return RimDetection(
        "observed",
        best.center,
        best.radius_px,
        best.residual_px,
        best.supported_fraction,
        best.confidence,
        tuple(fits),
        ("Fresh image fit; circular model and image coordinates only",),
    )
