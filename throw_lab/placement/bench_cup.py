"""Offline RGB evidence for a burgundy cup with a white rim in a fixed view.

Coordinates are pixels in the input image, with +u right and +v down.
An ellipse describes the white lip ridge, not the cup wall or a metric target.
Confidence is a heuristic quality score, not a calibrated probability.
This module has no camera, robot, file, network, or model access.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise, product
from typing import Literal

import numpy as np

CupStatus = Literal["localized", "occluded", "moved", "ambiguous", "missing"]


@dataclass(frozen=True)
class CupObservation:
    status: CupStatus
    center_px: tuple[float, float] | None = None
    axes_px: tuple[float, float] | None = None
    angle_deg: float | None = None
    confidence: float = 0.0
    visible_fraction: float = 0.0
    movement_px: float | None = None
    residual_px: float | None = None
    image_shape: tuple[int, int] = (0, 0)
    reason: str = ""

    @property
    def usable(self) -> bool:
        """Fresh evidence supports this ellipse; a moved target needs replanning."""
        return (
            self.status in ("localized", "occluded", "moved")
            and self.center_px is not None
            and self.axes_px is not None
            and self.angle_deg is not None
            and min(self.axes_px) > 0
            and bool(
                np.isfinite((*self.center_px, *self.axes_px, self.angle_deg)).all()
            )
        )


@dataclass(frozen=True)
class DescentObservation:
    status: Literal["descent_observed", "not_observed", "ambiguous"]
    track_px: tuple[tuple[int, float, float], ...] = ()
    confidence: float = 0.0
    reason: str = ""


@dataclass
class _Rim:
    center: np.ndarray
    radii: np.ndarray
    rotation: np.ndarray
    visible: float
    residual: float
    score: float


def _image(rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 32:
        raise ValueError(
            "Expected an RGB image with shape (height, width, 3), at least 32 pixels per side"
        )
    if rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB values in the range 0 to 255")
    return rgb


def _components(mask: np.ndarray, minimum: int = 20) -> list[np.ndarray]:
    """Four-connected components on an already reduced binary image."""
    seen = np.zeros(mask.shape, bool)
    components = []
    height, width = mask.shape
    for y, x in zip(*np.nonzero(mask), strict=True):
        if seen[y, x]:
            continue
        stack = [(y, x)]
        seen[y, x] = True
        points = []
        while stack:
            row, col = stack.pop()
            points.append((col, row))
            for next_y, next_x in (
                (row - 1, col),
                (row + 1, col),
                (row, col - 1),
                (row, col + 1),
            ):
                if (
                    0 <= next_y < height
                    and 0 <= next_x < width
                    and mask[next_y, next_x]
                    and not seen[next_y, next_x]
                ):
                    seen[next_y, next_x] = True
                    stack.append((next_y, next_x))
        if len(points) >= minimum:
            components.append(np.asarray(points, dtype=float))
    return sorted(components, key=lambda points: -len(points))


def _burgundy(rgb: np.ndarray) -> np.ndarray:
    red, green, blue = rgb.astype(float).transpose(2, 0, 1)
    return (
        (red > 60)
        & (red - green > 16)
        & (red - blue > np.maximum(7, 0.3 * (red - green)))
        & (blue > 0.9 * green)
    )


def _ellipse(points: np.ndarray):
    """Fit a conic in normalized coordinates and reject non-ellipses."""
    if len(points) < 5:
        return None
    origin = points.mean(0)
    scale = np.ptp(points, axis=0).max()
    if scale < 3:
        return None
    x, y = ((points - origin) / scale).T
    try:
        design = np.c_[x * x, x * y, y * y, x, y]
        coefficients, _, rank, _ = np.linalg.lstsq(
            design, np.ones(len(points)), rcond=None
        )
        if rank < 5:
            return None
        a, b, c, d, e = coefficients
        quadratic = np.array([[a, b / 2], [b / 2, c]])
        center = np.linalg.solve(quadratic, -np.array([d, e]) / 2)
        divisor = 1 + center @ quadratic @ center
        if abs(divisor) < 1e-8:
            return None
        values, rotation = np.linalg.eigh(quadratic / divisor)
        if values.min() <= 1e-7:
            return None
        radii = scale / np.sqrt(values)
        return origin + center * scale, radii, rotation
    except np.linalg.LinAlgError:
        return None


def _unit(count=128):
    angles = np.linspace(0, 2 * np.pi, count, endpoint=False)
    return np.c_[np.cos(angles), np.sin(angles)]


def _points(ellipse, count=128):
    center, radii, rotation = ellipse
    unit = _unit(count)
    points = (unit * radii) @ rotation.T + center
    normals = (unit / radii) @ rotation.T
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    return points, normals


def _sample(rgb, points):
    xy = np.rint(points).astype(int)
    valid = (
        (xy[..., 0] >= 0)
        & (xy[..., 1] >= 0)
        & (xy[..., 0] < rgb.shape[1])
        & (xy[..., 1] < rgb.shape[0])
    )
    xy[..., 0] = np.clip(xy[..., 0], 0, rgb.shape[1] - 1)
    xy[..., 1] = np.clip(xy[..., 1], 0, rgb.shape[0] - 1)
    return rgb[xy[..., 1], xy[..., 0]].astype(float), valid


def _quality(rgb, ellipse):
    points, normals = _points(ellipse)
    step = max(1.0, ellipse[1][1] / 30)
    inside, valid_i = _sample(rgb, points - normals * step)
    outside, valid_o = _sample(rgb, points + normals * step * 2.7)
    # A rim must rise above its inner surface as well as the outer surface.
    # A cable beside a bright interior can otherwise imitate one edge.
    deeper, valid_d = _sample(rgb, points - normals * step * 4)
    contrast = np.minimum(
        inside.mean(1) - outside.mean(1), 3 * (inside.mean(1) - deeper.mean(1))
    )
    white = (inside.min(1) > 160) & (np.ptp(inside, axis=1) < 50)
    valid = valid_i & valid_o & valid_d & white
    support = valid & (contrast > 8)
    score = float(np.mean(np.clip(contrast, 0, 65) * valid))
    return score, support


def _refine(rgb, ellipse, *, ridge=True):
    """Find a fresh white-lip ridge near a candidate, then robustly refit it."""
    count = 192
    residual = float("inf")
    for _ in range(5):
        points, normals = _points(ellipse, count)
        step = max(1.0, ellipse[1][1] / 30)
        extent = max(4, round(ellipse[1][1] * 0.17))
        offsets = np.arange(-extent, extent + 1)
        locations = points[:, None, :] + normals[:, None, :] * offsets[None, :, None]
        inside, valid_i = _sample(rgb, locations - normals[:, None, :] * step)
        outside, valid_o = _sample(rgb, locations + normals[:, None, :] * step)
        deeper, valid_d = _sample(rgb, locations - normals[:, None, :] * step * 4)
        contrast = np.minimum(
            inside.mean(2) - outside.mean(2), 3 * (inside.mean(2) - deeper.mean(2))
        )
        if not ridge:
            contrast = inside.mean(2) - outside.mean(2)
        white = (inside.min(2) > 160) & (np.ptp(inside, axis=2) < 50)
        quality = np.where(
            white & valid_i & valid_o & valid_d,
            contrast - 0.7 * abs(offsets)[None, :],
            -100,
        )
        best = quality.argmax(1)
        good = quality[np.arange(count), best] > 8
        fresh = locations[np.arange(count), best][good]
        if len(fresh) < count * 0.5:
            break
        updated = _ellipse(fresh)
        if updated is None:
            break
        for _ in range(3):
            center, radii, rotation = updated
            distances = (
                abs(
                    np.sqrt(
                        np.sum((((fresh - center) @ rotation) / radii) ** 2, axis=1)
                    )
                    - 1
                )
                * radii[1]
            )
            retained = distances < max(2.5, step * 1.3)
            fitted = _ellipse(fresh[retained])
            if fitted is not None:
                updated = fitted
        if np.linalg.norm(updated[0] - ellipse[0]) > max(10, ellipse[1][1] * 0.3):
            break
        ellipse = updated
        residual = (
            float(np.sqrt(np.mean(distances[retained] ** 2)))
            if retained.any()
            else float("inf")
        )
    score, support = _quality(rgb, ellipse)
    return _Rim(*ellipse, float(support.mean()), residual, score)


def _body_support(rgb, ellipse):
    points, normals = _points(ellipse)
    outside, valid = _sample(rgb, points + normals * max(5, ellipse[1][1] * 0.2))
    return float((_burgundy(outside[None, :, :])[0] & valid).mean())


def _search_rims(rgb, lo, hi):
    span = max(hi - lo)
    params = (
        np.array(
            np.meshgrid(
                lo[0] + np.arange(0.25, 1.01, 0.15) * span,
                lo[1] + np.arange(-0.5, 0.11, 0.12) * span,
                np.arange(0.5, 1.01, 0.12) * span,
                np.arange(0.27, 0.6, 0.05) * span,
                np.deg2rad(np.arange(0, 180, 20)),
                indexing="ij",
            )
        )
        .reshape(5, -1)
        .T
    )
    unit = _unit(72)
    scores = []
    outer_scores = []
    for batch in np.array_split(params, 40):
        angle = batch[:, 4]
        rot = np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        ).transpose(2, 0, 1)
        p = (unit[None, :, :] * batch[:, None, 2:4]) @ rot.transpose(0, 2, 1) + batch[
            :, None, :2
        ]
        norm = (unit[None, :, :] / batch[:, None, 2:4]) @ rot.transpose(0, 2, 1)
        norm /= np.linalg.norm(norm, axis=2)[:, :, None]
        contrast = np.zeros(p.shape[:2])
        outer_contrast = np.zeros(p.shape[:2])
        step = max(1, span / 70)
        for off in np.arange(-0.09, 0.091, 0.03) * span:
            inn, valid = _sample(rgb, p + norm * (off - step))
            out, valid2 = _sample(rgb, p + norm * (off + step * 2.5))
            deeper, valid_d = _sample(rgb, p + norm * (off - step * 4))
            con = np.minimum(
                inn.mean(2) - out.mean(2), 3 * (inn.mean(2) - deeper.mean(2))
            )
            white = (
                (inn.min(2) > 160)
                & (np.ptp(inn, axis=2) < 50)
                & valid
                & valid2
                & valid_d
            )
            contrast = np.maximum(
                contrast, np.clip(con, 0, 65) * white - abs(off) * 0.65
            )
            outer_contrast = np.maximum(
                outer_contrast,
                np.clip(inn.mean(2) - out.mean(2), 0, 65) * white - abs(off) * 0.65,
            )
        scores.extend(contrast.mean(1))
        outer_scores.extend(outer_contrast.mean(1))
    # Adjacent grid cells can occupy every top slot around one cable.
    # Keep different centers, sizes and orientations before fresh-edge fitting.
    ranked = np.column_stack(
        (np.argsort(scores)[::-1], np.argsort(outer_scores)[::-1])
    ).ravel()
    best = []
    for index in ranked[:2400]:
        trial = params[index]
        distinct = True
        for selected in best:
            other = params[selected]
            distance = np.linalg.norm((trial[:4] - other[:4]) / span)
            turn = abs(trial[4] - other[4]) % np.pi
            turn = min(turn, np.pi - turn)
            if distance < 0.13 and turn < np.deg2rad(30):
                distinct = False
                break
        if distinct:
            best.append(index)
        if len(best) == 70:
            break
    candidates = []
    for i in best:
        p = params[i]
        a = p[4]
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        e = (p[:2], p[2:4], rot)
        seed = _refine(rgb, e, ridge=False)
        r = _refine(rgb, (seed.center, seed.radii, seed.rotation))
        candidates.append(r)
    candidates.sort(key=lambda rim: -(rim.score + 25 * rim.visible))
    # A bright background can pull the first ellipse toward nearby cables.
    # Search a small neighborhood and prefer support around more of the rim.
    best_rim = candidates[0]
    if 0.5 <= best_rim.visible < 0.95 and best_rim.score > 15:
        step = max(3, best_rim.radii[1] * 0.075)
        for perturbation in product((-1, 0, 1), repeat=4):
            delta = np.asarray(perturbation) * step
            candidates.append(
                _refine(
                    rgb,
                    (
                        best_rim.center + delta[:2],
                        best_rim.radii + delta[2:],
                        best_rim.rotation,
                    ),
                )
            )
        candidates.sort(key=lambda rim: -(rim.score + 25 * rim.visible))
    return candidates[:3]


def _candidates(rgb):
    # Search above each colored wall component, with no image-location prior.
    stride = max(2, round(max(rgb.shape[:2]) / 480))
    body = _burgundy(rgb[::stride, ::stride])
    minimum = max(20, round(rgb.shape[0] * rgb.shape[1] * 0.00025 / stride**2))
    candidates = []
    for blob in _components(body, minimum)[:6]:
        low, high = blob.min(0) * stride, blob.max(0) * stride
        if min(high - low) < 10:
            continue
        for candidate in _search_rims(rgb, low, high):
            ellipse = (candidate.center, candidate.radii, candidate.rotation)
            if candidate.score > 15 and _body_support(rgb, ellipse) > 0.12:
                candidates.append(candidate)
    return candidates


def _prior_ellipse(previous):
    angle = np.deg2rad(previous.angle_deg)
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    return np.array(previous.center_px), np.array(previous.axes_px) / 2, rotation


def detect_cup(
    rgb: np.ndarray,
    previous: CupObservation | None = None,
    *,
    max_movement_px: float = 12.0,
) -> CupObservation:
    """Localize a fresh rim, or reject missing, ambiguous, or insufficient evidence.

    A prior only initializes the edge search. It never substitutes for current
    image evidence. A valid moved result reports the current rim position.
    Partial occlusion needs at least 55 percent fresh angular rim support.
    Selection among visually similar cups requires an unambiguous first view.
    """
    rgb = _image(rgb)
    if not np.isfinite(max_movement_px) or max_movement_px <= 0:
        raise ValueError("max_movement_px must be positive and finite")
    shape = tuple(rgb.shape[:2])
    prior_ok = (
        previous is not None
        and previous.usable
        and tuple(previous.image_shape) == shape
    )
    candidates = []
    if prior_ok:
        ellipse = _prior_ellipse(previous)
        fresh = _refine(rgb, ellipse)
        if (
            fresh.visible >= 0.55
            and fresh.residual < 3.5
            and _body_support(rgb, (fresh.center, fresh.radii, fresh.rotation)) > 0.12
        ):
            candidates.append(fresh)
    if not candidates:
        candidates = [
            candidate
            for candidate in _candidates(rgb)
            if candidate.visible >= 0.55 and candidate.residual < 3.5
        ]
    candidates.sort(key=lambda candidate: -(candidate.score + 25 * candidate.visible))
    distinct = []
    for candidate in candidates:
        if all(
            np.linalg.norm(candidate.center - other.center)
            > min(candidate.radii[1], other.radii[1])
            for other in distinct
        ):
            distinct.append(candidate)
    if not distinct:
        return CupObservation(
            "missing",
            image_shape=shape,
            reason="No fresh, sufficiently visible white rim with burgundy wall support",
        )
    if len(distinct) > 1 and distinct[1].score >= distinct[0].score * 0.8:
        return CupObservation(
            "ambiguous",
            image_shape=shape,
            reason="Multiple similarly supported cups; select the intended target explicitly",
        )
    best = distinct[0]
    movement = (
        float(np.linalg.norm(best.center - np.array(previous.center_px)))
        if prior_ok
        else None
    )
    status: CupStatus = "localized" if best.visible >= 0.85 else "occluded"
    if movement is not None and movement > max_movement_px:
        status = "moved"
    confidence = float(
        np.clip(0.55 + best.visible * 0.45 - best.residual * 0.025, 0, 1)
    )
    angle = float(
        np.degrees(np.arctan2(best.rotation[1, 0], best.rotation[0, 0])) % 180
    )
    return CupObservation(
        status,
        tuple(map(float, best.center)),
        tuple(map(float, best.radii * 2)),
        angle,
        confidence,
        best.visible,
        movement,
        best.residual,
        shape,
        "Current two-sided white-lip evidence supports an ellipse; units remain image pixels",
    )


def detect_descent(
    stream: Iterable[np.ndarray],
    cup: CupObservation,
    *,
    max_cup_movement_px: float = 12.0,
) -> DescentObservation:
    """Track a newly moving brown object down the visible cup opening.

    Supply a short fixed-camera sequence that starts before release, including
    at least three unchanged frames. Only a crop and three reference crops are
    retained. Frame indices are relative to this iterable. This is evidence of
    visible descent, not pill identity, separation timing, or settled landing.
    """
    if not np.isfinite(max_cup_movement_px) or max_cup_movement_px <= 0:
        raise ValueError("max_cup_movement_px must be positive and finite")
    if not cup.usable:
        return DescentObservation(
            "ambiguous", reason="A freshly localized cup is required"
        )
    ellipse = _prior_ellipse(cup)
    center, radii, rotation = ellipse
    extent = np.sqrt(np.sum((rotation * radii[None, :]) ** 2, axis=1))
    low = np.maximum(0, np.floor(center - extent).astype(int))
    high = np.minimum(cup.image_shape[::-1], np.ceil(center + extent).astype(int) + 1)
    xx, yy = np.meshgrid(np.arange(low[0], high[0]), np.arange(low[1], high[1]))
    points = np.stack([xx, yy], axis=-1)
    radius = np.sqrt(np.sum((((points - center) @ rotation) / radii) ** 2, axis=2))
    interior = radius < 0.9
    reference = []
    tracks: list[list[tuple[int, float, float]]] = []
    active: list[list[tuple[int, float, float]]] = []
    uncertain = False
    for index, frame in enumerate(stream):
        frame = _image(frame)
        if tuple(frame.shape[:2]) != cup.image_shape:
            return DescentObservation(
                "ambiguous", reason="Image size changed within the sequence"
            )
        patch = frame[low[1] : high[1], low[0] : high[0]].astype(float)
        if len(reference) < 3:
            reference.append(patch)
            if len(reference) == 3:
                baseline = np.median(np.stack(reference), axis=0)
            continue
        fresh_rim = _refine(frame, ellipse)
        if (
            fresh_rim.visible < 0.5
            or fresh_rim.residual > 3.5
            or np.linalg.norm(fresh_rim.center - center) > max_cup_movement_px
        ):
            uncertain = True
            continue
        darkening = (baseline - patch).mean(2)
        red, green, blue = patch.transpose(2, 0, 1)
        brown = (red - green > 3) & (red - blue > 8) & (red < 220) & (green > blue)
        motion = interior & brown & (darkening > 23)
        # Large changes can be an arm, camera or target move; do not score them.
        if motion.sum() > interior.sum() * 0.25:
            uncertain = True
            continue
        candidates = []
        for blob in _components(motion[::2, ::2], minimum=8):
            if not (0.0045 * interior.sum() < len(blob) * 4 < 0.22 * interior.sum()):
                continue
            location = blob.mean(0) * 2 + low
            candidates.append((float(location[0]), float(location[1])))
        updated = []
        used = set()
        for track in active:
            last_index, u, v = track[-1]
            options = [
                (np.hypot(x - u, y - v), j, x, y)
                for j, (x, y) in enumerate(candidates)
                if j not in used
                and -3 <= y - v <= radii[1] * 0.9
                and abs(x - u) < radii[0] * 0.4
            ]
            if options and index - last_index <= 2:
                _, j, x, y = min(options)
                used.add(j)
                track.append((index, x, y))
                updated.append(track)
            else:
                tracks.append(track)
        updated.extend(
            [[(index, x, y)] for j, (x, y) in enumerate(candidates) if j not in used]
        )
        active = updated
    tracks.extend(active)
    descending = [
        track
        for track in tracks
        if len(track) >= 3
        and track[-1][2] - track[0][2] > max(12, radii[1] * 0.3)
        and all(b[2] >= a[2] - 3 for a, b in pairwise(track))
    ]
    if uncertain or len(descending) > 1:
        return DescentObservation(
            "ambiguous",
            reason="Cup movement, insufficient fresh rim evidence, large scene changes or multiple descending regions prevent independent identification",
        )
    if not descending:
        return DescentObservation(
            "not_observed",
            reason="No sustained downward brown-object track; this does not establish a failed release",
        )
    track = descending[0]
    return DescentObservation(
        "descent_observed",
        tuple(track),
        min(0.95, 0.55 + len(track) * 0.08),
        "A new brown region descends within the projected rim; require separate retention and fresh landing checks",
    )
