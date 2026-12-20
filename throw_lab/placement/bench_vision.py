"""Offline RGB cues for the recorded bench props, with explicit evidence limits.

Coordinates use pixel centers with +u right and +v down. Axes are clockwise
from +u in [0, 180). These cues supply no depth, grip force or arm coordinates.
Color and size defaults are development settings from two archived wrist runs,
not an independently validated physical detector. No device or client is opened.
"""

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

Status = Literal["observed", "missing", "ambiguous", "low_confidence"]
Roi = tuple[int, int, int, int]


@dataclass(frozen=True)
class ImageCandidate:
    center: tuple[float, float]
    axis_deg: float | None
    length_px: float
    width_px: float
    bbox: Roi
    pixels: int
    clipped: bool
    confidence: float
    threshold_votes: int = 1


@dataclass(frozen=True)
class Detection:
    status: Status
    candidates: tuple[ImageCandidate, ...] = ()
    selected: ImageCandidate | None = None
    reasons: tuple[str, ...] = ()
    image_shape: tuple[int, int] = (0, 0)

    @property
    def confidence(self) -> float:
        return self.selected.confidence if self.selected else 0.0


@dataclass(frozen=True)
class CupInterior:
    center: tuple[float, float] | None
    radius_px: float | None
    visible: bool
    confidence: float
    reasons: tuple[str, ...]
    mask: np.ndarray = field(repr=False, compare=False)
    rim_coverage: float = 0.0
    # A wrist view with fingers or an opaque wall cannot prove the whole floor clear.
    complete: bool = False


@dataclass(frozen=True)
class CupCount:
    status: Status
    count: int | None
    confidence: float
    candidates: tuple[ImageCandidate, ...]
    interior: CupInterior
    reasons: tuple[str, ...] = ()
    complete: bool = False
    dark_mask: np.ndarray | None = field(default=None, repr=False, compare=False)


def _registered_mask(brown, interior):
    """Sample the visible floor in a rim-relative frame of radius 96 pixels."""
    yy, xx = np.mgrid[-80:81, -80:81]
    scale = interior.radius_px / 96.0
    x = np.rint(interior.center[0] + scale * xx).astype(int)
    y = np.rint(interior.center[1] + scale * yy).astype(int)
    inside = xx * xx + yy * yy <= 80**2
    result = np.zeros_like(inside)
    result[inside] = brown[y[inside], x[inside]]
    return result


def _novel_pixels(first, second):
    # Tolerate small sampling shifts between two independent rim fits.
    padded = np.pad(first, 4)
    nearby = np.logical_or.reduce([padded[k : k + len(first)] for k in range(9)])
    nearby = np.logical_or.reduce([nearby[:, k : k + first.shape[1]] for k in range(9)])
    return second & ~nearby


def same_cup_view(first, second):
    """Check rim and occupancy stability even when adjacent pills touch."""
    if first.dark_mask is None or second.dark_mask is None:
        return False
    return (
        math.dist(first.interior.center, second.interior.center) <= 6
        and abs(first.interior.radius_px - second.interior.radius_px) <= 6
        and abs(int(first.dark_mask.sum()) - int(second.dark_mask.sum())) <= 155
        and all(
            int(_novel_pixels(a, b).sum()) <= 115
            for a, b in (
                (first.dark_mask, second.dark_mask),
                (second.dark_mask, first.dark_mask),
            )
        )
    )


def added_silhouette(before, after):
    """A new capsule-sized region in a previously unresolved group of pills."""
    if before.dark_mask is None or after.dark_mask is None:
        return False
    old, new = before.dark_mask, after.dark_mask
    gain = int(new.sum()) - int(old.sum())
    if not 345 <= gain <= 980 or int(_novel_pixels(new, old).sum()) > 115:
        return False
    for part in _parts(_novel_pixels(old, new)):
        if len(part) < 310:
            continue
        item = _shape(part, old.shape)
        if (
            not item.clipped
            and 24 <= item.length_px <= 55
            and 11 <= item.width_px <= 30
            and 1.2 <= item.length_px / item.width_px <= 3.6
            and item.pixels >= 0.44 * item.width_px * item.length_px
        ):
            return True
    return False


@dataclass(frozen=True)
class RetentionEvidence:
    status: Literal["consistent", "changed", "unobserved"]
    consistent: bool | None
    center_shift_px: float | None
    axis_shift_deg: float | None
    scale_ratio: float | None
    support_separation_px: float | None
    support_separated: bool | None
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class LandingEvidence:
    status: Literal["supported", "not_supported", "unobserved"]
    landed: bool | None
    visible_count_change: int | None
    reasons: tuple[str, ...]


def _rgb(image: np.ndarray) -> np.ndarray:
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or min(image.shape[:2]) < 16
    ):
        raise ValueError("Expected a nonempty uint8 RGB image of at least 16 x 16")
    return image.astype(np.int16)


def _parts(mask: np.ndarray) -> list[np.ndarray]:
    """Eight-connected components, using row runs rather than per-pixel sets."""
    parents: list[int] = []
    runs: list[tuple[int, int, int, int]] = []
    previous: list[tuple[int, int, int]] = []

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for y, row in enumerate(mask):
        edges = np.diff(np.r_[False, row, False].astype(np.int8))
        current = []
        for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            label = len(parents)
            parents.append(label)
            for left, right, prior in previous:
                if right >= start and left <= end:
                    parents[root(label)] = root(prior)
            current.append((int(start), int(end), label))
            runs.append((y, int(start), int(end), label))
        previous = current
    grouped: dict[int, list[np.ndarray]] = {}
    for y, start, end, label in runs:
        grouped.setdefault(root(label), []).append(
            np.column_stack((np.arange(start, end), np.full(end - start, y)))
        )
    return [np.concatenate(rows).astype(float) for rows in grouped.values()]


def _shape(points, image_shape, roi=None) -> ImageCandidate:
    center = points.mean(0)
    values, axes = np.linalg.eigh(np.cov(points.T))
    width, length = np.ptp(points @ axes, axis=0) + 1
    angle = math.degrees(math.atan2(axes[1, 1], axes[0, 1])) % 180
    x0, y0 = points.min(0).astype(int)
    x1, y1 = points.max(0).astype(int) + 1
    h, w = image_shape
    bounds = roi or (0, 0, w, h)
    clipped = x0 <= bounds[0] or y0 <= bounds[1] or x1 >= bounds[2] or y1 >= bounds[3]
    if values[1] < 1e-6:
        angle = 0.0
    return ImageCandidate(
        tuple(map(float, center)),
        angle,
        float(length),
        float(width),
        (int(x0), int(y0), int(x1), int(y1)),
        len(points),
        bool(clipped),
        0.0,
    )


def _roi_mask(shape, roi):
    h, w = shape
    if roi is None:
        return np.ones(shape, dtype=bool)
    if len(roi) != 4 or any(isinstance(v, bool) or not isinstance(v, int) for v in roi):
        raise ValueError("ROI must be integer (left, top, right, bottom)")
    x0, y0, x1, y1 = roi
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError("ROI outside image")
    result = np.zeros(shape, dtype=bool)
    result[y0:y1, x0:x1] = True
    return result


def _angle_difference(first, second):
    return abs(math.remainder(first - second, 180))


def detect_wrist_pill(
    rgb: np.ndarray,
    *,
    profile: Literal["grip", "survey", "landing"] = "grip",
    roi: Roi | None = None,
) -> Detection:
    """Find dark brown capsule silhouettes without a seeded object position.

    Two threshold votes are required. Multiple plausible objects are ambiguous,
    including one clipped object beside a complete object. A color match alone
    is insufficient. Scale ranges are relative to the recorded 320px wrist.
    """
    data = _rgb(rgb)
    h, w = data.shape[:2]
    region = _roi_mask((h, w), roi)
    r, g, b = data.transpose(2, 0, 1)
    scale = w / 320
    if profile in ("grip", "survey"):
        # At survey height a complete shell can measure only 51 px in the
        # downsampled cloud view. Preserve the stricter in-hand check.
        lengths = ((50 if profile == "survey" else 52) * scale, 96 * scale)
        # In the bright plate view only a fragment of the shell survives
        # the two darkest thresholds. Require agreement on the full shape.
        thresholds = (26, 30, 34, 38, 40, 46)
    elif profile == "landing":
        lengths = (25 * scale, 53 * scale)
        # Separate adjacent dark cores before highlights and shadows join
        # them into a single component at the brighter thresholds.
        thresholds = (30, 35, 40, 46, 54, 62)
    else:
        raise ValueError("Unknown pill profile")
    batches = []
    for threshold in thresholds:
        if profile in ("grip", "survey"):
            mask = (
                (g < threshold)
                & (b < threshold + 5)
                & (r > g)
                & (r >= b)
                & (r < threshold + 29)
                & (b - g <= 4)
            )
        else:
            mask = (
                (r >= g + 4)
                & (r >= b + 4)
                & (r < 110)
                & (b <= g + 6)
                & (g < threshold)
                & (b < threshold)
            )
        batch = []
        for points in _parts(mask & region):
            if len(points) < 150 * scale**2:
                continue
            item = _shape(points, (h, w), roi)
            ratio = item.length_px / max(item.width_px, 1)
            fill = item.pixels / (item.width_px * item.length_px)
            # Keep partial silhouettes as low confidence rather than silently absent.
            lower = lengths[0] * (0.45 if item.clipped else 1)
            if (
                item.width_px >= 10 * scale
                and 1.25 < ratio < 3.6
                and fill > 0.44
                and lower <= item.length_px <= lengths[1]
            ):
                batch.append(item)
        batches.append(batch)
    clusters: list[list[tuple[int, ImageCandidate]]] = []
    for index, batch in enumerate(batches):
        for item in batch:
            matches = [
                cluster
                for cluster in clusters
                if all(
                    math.dist(item.center, other.center) <= 7 * scale
                    and _angle_difference(item.axis_deg, other.axis_deg) <= 15
                    for _, other in cluster
                )
            ]
            if len(matches) == 1 and all(i != index for i, _ in matches[0]):
                matches[0].append((index, item))
            else:
                clusters.append([(index, item)])
    candidates = []
    for cluster in clusters:
        _, item = cluster[-1]
        votes = len({index for index, _ in cluster})
        candidates.append(
            ImageCandidate(
                item.center,
                item.axis_deg,
                item.length_px,
                item.width_px,
                item.bbox,
                item.pixels,
                item.clipped,
                0.35
                if item.clipped
                else (0.86 if votes >= 3 else 0.74 if votes == 2 else 0.4),
                votes,
            )
        )
    candidates.sort(key=lambda item: item.center)
    return _pill_detection(tuple(candidates), (h, w))


def _pill_detection(candidates, image_shape) -> Detection:
    stable = [item for item in candidates if item.threshold_votes >= 2]
    if len(stable) > 1:
        return Detection(
            "ambiguous",
            candidates,
            reasons=("Multiple capsule silhouettes",),
            image_shape=image_shape,
        )
    if len(stable) == 1 and len(candidates) == 1 and not stable[0].clipped:
        return Detection("observed", candidates, stable[0], image_shape=image_shape)
    if candidates:
        return Detection(
            "low_confidence",
            candidates,
            reasons=("Clipped, unstable or conflicting silhouette",),
            image_shape=image_shape,
        )
    return Detection(
        "missing", reasons=("No matching capsule silhouette",), image_shape=image_shape
    )


def plate_pills(pill: Detection, plate: Detection) -> Detection:
    """Restrict pickup proposals to the measured support in the same wrist frame.

    Reapply this to the fresh confirmation frame. A silhouette clear of the
    plate cannot compete for pickup. Keep uncertainty at the plate boundary.
    This geometry does not establish contact or replace the visual review.
    """
    support = plate.selected
    if (
        plate.status != "observed"
        or support is None
        or support.clipped
        or plate.image_shape != pill.image_shape
    ):
        return Detection(
            "low_confidence",
            reasons=("Need one complete purple support in the wrist view",),
            image_shape=pill.image_shape,
        )
    left, top, right, bottom = support.bbox
    eligible = []
    for item in pill.candidates:
        x0, y0, x1, y1 = item.bbox
        if x1 <= left or x0 >= right or y1 <= top or y0 >= bottom:
            continue
        if not (
            left <= x0 < x1 <= right
            and top <= y0 < y1 <= bottom
            and math.dist(item.center, support.center) < 0.45 * support.width_px
        ):
            return Detection(
                "low_confidence",
                reasons=("Capsule overlaps the plate boundary",),
                image_shape=pill.image_shape,
            )
        eligible.append(item)
    return _pill_detection(tuple(eligible), pill.image_shape)


def pickup_choices(pill: Detection) -> tuple[ImageCandidate, ...]:
    """Offer only a complete set of one or two stable on-plate silhouettes."""
    if not 1 <= len(pill.candidates) <= 2 or any(
        c.clipped or c.axis_deg is None or c.threshold_votes < 2
        for c in pill.candidates
    ):
        return ()
    return pill.candidates


def clear_pinch(rgb, selected, others):
    """Reject a neighbor or a dark cable in the two finger paths.

    Estimate the pinch region in image coordinates, aligned to the selected
    capsule. This is a veto in addition to the independent view and jaw checks.
    """
    angle = math.radians(selected.axis_deg)
    along = np.array([math.cos(angle), math.sin(angle)])
    across = np.array([-along[1], along[0]])
    half_length = 0.5 * selected.length_px
    half_width = max(selected.width_px, 0.5 * selected.length_px)
    for other in others:
        if other is selected:
            continue
        # Project the other silhouette's bounds onto the pinch axes.
        x0, y0, x1, y1 = other.bbox
        corners = np.array([(x0, y0), (x0, y1), (x1, y0), (x1, y1)]) - selected.center
        if all(
            np.min(corners @ axis) <= extent and np.max(corners @ axis) >= -extent
            for axis, extent in ((along, half_length), (across, half_width))
        ):
            return False
    r, g, b = _rgb(rgb).transpose(2, 0, 1)
    # A black or blue-black wire can cross an otherwise intact brown core.
    dark = (r < 95) & (g < 95) & (b < 105) & (b >= r - 4) & (b >= g - 5)
    for points in _parts(dark):
        if len(points) < half_length or np.ptp(points, axis=0).max() < half_length:
            continue
        delta = points - selected.center
        if np.any(
            (np.abs(delta @ along) <= half_length)
            & (np.abs(delta @ across) <= half_width)
        ):
            return False
    return True


def detect_purple_plate(rgb: np.ndarray) -> Detection:
    """Find the visible magenta support, retaining clipped/occluded uncertainty."""
    data = _rgb(rgb)
    h, w = data.shape[:2]
    r, g, b = data.transpose(2, 0, 1)
    mask = (r > 40) & (r > g + 17) & (b > g + 13) & (b >= r * 0.68) & (b < r * 1.35)
    candidates = []
    for points in _parts(mask):
        if len(points) < h * w * 0.025:
            continue
        item = _shape(points, (h, w))
        if item.length_px / max(item.width_px, 1) > 2.7:
            continue
        candidates.append(
            ImageCandidate(
                item.center,
                None,
                item.length_px,
                item.width_px,
                item.bbox,
                item.pixels,
                item.clipped,
                0.4 if item.clipped else 0.8,
            )
        )
    candidates = tuple(sorted(candidates, key=lambda item: item.center))
    if len(candidates) > 1:
        return Detection(
            "ambiguous",
            candidates,
            reasons=("Multiple purple supports",),
            image_shape=(h, w),
        )
    if candidates and not candidates[0].clipped:
        return Detection(
            "observed",
            candidates,
            candidates[0],
            ("Visible silhouette center, not a fitted metric center",),
            (h, w),
        )
    if candidates:
        return Detection(
            "low_confidence",
            candidates,
            reasons=("Purple support is clipped",),
            image_shape=(h, w),
        )
    return Detection(
        "missing", reasons=("Purple support not visible",), image_shape=(h, w)
    )


def compare_retention(
    reference: Detection,
    current: Detection,
    *,
    reference_plate: Detection | None = None,
    current_plate: Detection | None = None,
    stage: str = "lift",
) -> RetentionEvidence:
    """Compare independently segmented wrist silhouettes across task stages.

    A stationary silhouette relative to a wrist camera supports visual retention.
    It cannot prove lift without measured arm motion and support separation.
    """
    if stage not in ("close", "lift", "carry", "pre_release"):
        raise ValueError("Unknown retention stage")
    if (
        reference.status != "observed"
        or current.status != "observed"
        or reference.image_shape != current.image_shape
        or reference.selected is None
        or current.selected is None
    ):
        return RetentionEvidence(
            "unobserved",
            None,
            None,
            None,
            None,
            None,
            None,
            ("Missing, ambiguous or incompatible wrist evidence",),
        )
    first, last = reference.selected, current.selected
    shift = math.dist(first.center, last.center)
    angle = _angle_difference(first.axis_deg, last.axis_deg)
    ratio = last.length_px / first.length_px
    scale = reference.image_shape[1] / 320
    consistent = shift <= 9 * scale and angle <= 25 and 0.72 <= ratio <= 1.28
    separation = None
    separated = None
    if (
        reference_plate is not None
        and current_plate is not None
        and reference_plate.selected is not None
        and current_plate.selected is not None
        and reference_plate.status == current_plate.status == "observed"
        and reference_plate.image_shape == reference.image_shape
        and current_plate.image_shape == current.image_shape
    ):
        before = np.subtract(first.center, reference_plate.selected.center)
        after = np.subtract(last.center, current_plate.selected.center)
        separation = float(np.linalg.norm(after - before))
        separated = separation >= 10 * scale
    reasons = ["Image consistency only; no metric slip, grip force or lift proof"]
    if not consistent:
        reasons.append("Pill image moved or changed shape; reobserve before continuing")
    if stage == "lift" and separated is not True:
        reasons.append("Support separation is not established by these images")
    return RetentionEvidence(
        "consistent" if consistent else "changed",
        consistent,
        shift,
        angle,
        ratio,
        separation,
        separated,
        tuple(reasons),
    )


def detect_cup_interior(rgb: np.ndarray) -> CupInterior:
    """Find a bright circular lip and neutral interior in a withdrawn wrist view.

    The circle model deliberately rejects weak arcs, colored regions and ambiguous
    rims. It does not certify an empty floor behind an opaque wall or fingers.
    """
    data = _rgb(rgb)
    h, w = data.shape[:2]
    empty = np.zeros((h, w), dtype=bool)
    luminance = data.mean(2)
    neutral = np.ptp(data, axis=2) < 48
    texture = np.maximum(
        np.abs(np.diff(luminance, axis=0, append=luminance[-1:])),
        np.abs(np.diff(luminance, axis=1, append=luminance[:, -1:])),
    )
    yy, xx = np.indices((h, w))
    angles = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    unit = np.c_[np.cos(angles), np.sin(angles)]
    candidates = []
    step = max(3, round(w / 80))
    # Circle edges must fit within the frame. Partial bottoms can be finger-occluded.
    for radius in np.arange(w * 0.19, min(w * 0.46, h * 0.49), step):
        xs = np.arange(radius, w - radius, step)
        ys = np.arange(radius, h - radius, step)
        if not len(xs) or not len(ys):
            continue
        centers = np.array(np.meshgrid(xs, ys)).reshape(2, -1).T
        ring_values = []
        for delta in (-max(3, w / 100), 0, max(3, w / 100)):
            uv = np.rint(centers[:, None, :] + (radius + delta) * unit).astype(int)
            uv[..., 0] = np.clip(uv[..., 0], 0, w - 1)
            uv[..., 1] = np.clip(uv[..., 1], 0, h - 1)
            ring_values.append(luminance[uv[..., 1], uv[..., 0]])
        prominence = ring_values[1] - (ring_values[0] + ring_values[2]) / 2
        ridge = (prominence > 4) & (ring_values[1] > 150)
        # Require evidence on the top and both lateral arcs, away from the jaws.
        top = unit[:, 1] < -0.3
        left = (unit[:, 0] < -0.7) & (unit[:, 1] < 0.4)
        right = (unit[:, 0] > 0.7) & (unit[:, 1] < 0.4)
        coverage = ridge[:, unit[:, 1] < 0.4].mean(1)
        scores = coverage + np.minimum(np.maximum(prominence, 0), 20).mean(1) / 80
        valid = (
            (ridge[:, top].mean(1) > 0.35)
            & (ridge[:, left].mean(1) > 0.3)
            & (ridge[:, right].mean(1) > 0.3)
            & (coverage > 0.62)
        )
        for index in np.flatnonzero(valid):
            center = centers[index]
            uv = np.rint(center + radius * 0.6 * unit).astype(int)
            light = (
                (luminance[uv[:, 1], uv[:, 0]] > 100) & neutral[uv[:, 1], uv[:, 0]]
            ).mean()
            # White cable coils and the fingers can imitate a circular rim.
            # A cup also needs a mostly smooth, light interior, not many cables.
            disk = (xx - center[0]) ** 2 + (yy - center[1]) ** 2 < (radius * 0.8) ** 2
            smooth = (texture[disk] < 14).mean()
            if light > 0.70 and smooth > 0.85:
                candidates.append(
                    (
                        float(scores[index]),
                        center,
                        float(radius),
                        float(coverage[index]),
                    )
                )
    if not candidates:
        return CupInterior(
            None,
            None,
            False,
            0,
            ("No sufficiently visible white circular cup lip",),
            empty,
        )
    candidates.sort(key=lambda row: row[0], reverse=True)
    score, center, radius, coverage = candidates[0]
    rivals = [row for row in candidates[1:] if math.dist(row[1], center) > radius * 0.5]
    if rivals and rivals[0][0] >= score * 0.9:
        return CupInterior(
            None, None, False, 0.3, ("Multiple plausible white cup lips",), empty
        )
    yy, xx = np.indices((h, w))
    mask = (xx - center[0]) ** 2 + (yy - center[1]) ** 2 < (radius * 0.88) ** 2
    return CupInterior(
        tuple(map(float, center)),
        radius,
        True,
        min(0.85, 0.45 + coverage * 0.4),
        ("Visible interior only; fingers and opaque walls may hide objects",),
        mask,
        coverage,
        False,
    )


def count_cup_pills(rgb: np.ndarray, interior: CupInterior | None = None) -> CupCount:
    """Count visible, separately resolved pills within a visually detected cup.

    Count is a visible lower bound, never proof that an opaque cup is empty.
    A candidate cut by the inferred interior boundary makes the count unknown.
    """
    _rgb(rgb)
    interior = detect_cup_interior(rgb) if interior is None else interior
    if interior.mask.shape != rgb.shape[:2] or interior.mask.dtype != bool:
        raise ValueError("Cup interior mask does not match image")
    if not interior.visible:
        return CupCount(
            "missing", None, 0, (), interior, ("Cup interior not observed",)
        )
    found = detect_wrist_pill(rgb, profile="landing")
    candidates = []
    uncertain = False
    for item in found.candidates:
        x, y = np.rint(item.center).astype(int)
        if not interior.mask[y, x]:
            continue
        x0, y0, x1, y1 = item.bbox
        corners = [(x0, y0), (x1 - 1, y0), (x0, y1 - 1), (x1 - 1, y1 - 1)]
        if (
            item.clipped
            or item.threshold_votes < 2
            or not all(interior.mask[v, u] for u, v in corners)
        ):
            uncertain = True
        candidates.append(item)
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    brown = (r >= g + 4) & (r >= b + 4) & (r < 110) & (b <= g + 6) & (g < 62) & (b < 62)
    footprint = _registered_mask(brown, interior)
    # A connected shadow can bridge two independently resolved pills. Check
    # for brown regions that remain unexplained by their separate silhouettes.
    unexplained = brown & interior.mask
    for item in candidates:
        x0, y0, x1, y1 = item.bbox
        unexplained[max(y0 - 1, 0) : y1 + 1, max(x0 - 1, 0) : x1 + 1] = False
    for points in _parts(unexplained):
        if len(points) < 80 * (rgb.shape[1] / 320) ** 2:
            continue
        uncertain = True
    if uncertain:
        return CupCount(
            "low_confidence",
            None,
            0.35,
            tuple(candidates),
            interior,
            ("Partial or unstable capsule inside cup",),
            dark_mask=footprint,
        )
    confidence = min([interior.confidence] + [item.confidence for item in candidates])
    return CupCount(
        "observed",
        len(candidates),
        confidence,
        tuple(candidates),
        interior,
        ("Visible count only; hidden or touching pills are not excluded",),
        False,
        dark_mask=footprint,
    )


def compare_landing(
    before: CupCount | None,
    after: CupCount,
    *,
    withdrawn: bool,
    entry_observed: bool = False,
) -> LandingEvidence:
    """Require fresh before/after evidence; caller owns timestamps and cup identity.

    For an opaque cup, count change alone is insufficient if items were hidden.
    A change in segmentation can split existing contents into more candidates.
    The caller must obtain entry evidence from observations of the descent.
    """
    if (
        withdrawn
        and entry_observed
        and before is not None
        and (before.count is None or after.count is None)
        and added_silhouette(before, after)
    ):
        return LandingEvidence(
            "supported",
            True,
            None,
            (
                "Independent entry and new visible capsule silhouette beside unresolved contents",
            ),
        )
    if (
        not withdrawn
        or before is None
        or before.status != "observed"
        or after.status != "observed"
        or before.count is None
        or after.count is None
    ):
        return LandingEvidence(
            "unobserved",
            None,
            None,
            ("Need observed same-cup counts before release and after withdrawal",),
        )
    delta = after.count - before.count
    if delta == 1 and same_cup_view(before, after):
        return LandingEvidence(
            "unobserved",
            None,
            delta,
            ("Visible count increased but the cup silhouette is unchanged",),
        )
    if delta == 1 and (entry_observed or (before.complete and after.complete)):
        return LandingEvidence(
            "supported",
            True,
            delta,
            ("New visible pill plus independent entry or complete floor views",),
        )
    if entry_observed and after.count > 0 and delta == 0:
        return LandingEvidence(
            "unobserved",
            None,
            delta,
            ("Entry seen but count unchanged; hidden or ambiguous final position",),
        )
    return LandingEvidence(
        "not_supported" if delta <= 0 else "unobserved",
        None,
        delta,
        ("Visible count does not independently establish this pill's landing",),
    )
