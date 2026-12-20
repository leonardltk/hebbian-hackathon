"""Offline burgundy paper cup detection in BGR wrist or overhead frames.

The centre of the projected ellipse can differ from the projection of the
physical centre. Calibrate separately before interpreting pixels in 3D.
An overhead view without enough visible burgundy paper is inconclusive.
"""

from dataclasses import dataclass

from cup_tracker.vision import cv, np

# Fractions of the fitted ellipse radius, sampled every 5 degrees.
_RADII = np.array([0.25, 0.55, 0.78, 0.94, 0.975, 1, 1.025, 1.06, 1.10, 1.16, 1.24])
_INSIDE, _OUTSIDE = 2, 7  # 0.78 and 1.06
_LIP = slice(_INSIDE + 1, _OUTSIDE + 1)


@dataclass(frozen=True)
class Rim:
    center_px: tuple[float, float]
    major_px: float  # Full diameters of the fitted edge
    minor_px: float
    angle_deg: float  # Clockwise from image +X to major axis, modulo 180
    score: float  # Heuristic ranking, not a probability


@dataclass(frozen=True)
class RimResult:
    rim: Rim | None
    reason: str
    candidates: tuple[Rim, ...]


def _usb_score(unit, ring, hue, sat, val):
    # USB glare can merge the near rim with its bright interior. Require a
    # well-fitted arc plus a brightness or colour edge around the ellipse.
    angles = np.arctan2(unit[:, 1], unit[:, 0])
    bins = np.histogram(angles, bins=72, range=(-np.pi, np.pi))[0]
    coverage = (bins > 0).mean()
    if coverage < 0.72 or ring.min() < 205 or val[: _INSIDE + 1].min() < 175:
        return None
    inside = ring - val[_INSIDE]
    edge = np.maximum(inside, ring - val[_OUTSIDE])
    if (inside >= 5).mean() < 0.60:
        return None
    # On a complete contour only, a cream-to-white transition can confirm
    # up to two isolated sectors with low brightness contrast.
    weak = edge < 6
    if weak.any():
        desaturation = sat[_INSIDE].astype(float) - sat[_OUTSIDE]
        if (
            coverage < 1.0
            or weak.sum() > 2
            or (weak & np.roll(weak, 1)).any()
            or (desaturation[weak] < 8).any()
        ):
            return None
    # The overhead camera sees a muted exterior, H≈178–7 and S≈55–65.
    # Require a continuous patch on two rings so scattered reds cannot win.
    paper = ((hue >= 165) | (hue <= 8)) & (sat >= 42) & (val >= 60) & (val <= 175)
    band = paper[_OUTSIDE:].sum(axis=0) >= 2
    if not np.logical_and.reduce([np.roll(band, i) for i in range(6)]).any():
        return None
    return float((coverage + (inside >= 5).mean() + min(band.mean() / 0.20, 1)) / 3)


def _candidate(contour, hsv, usb=False):
    if len(contour) < 24 or cv.contourArea(contour) < 300:
        return None
    center, (minor, major), angle = cv.fitEllipse(contour)
    if not np.isfinite((*center, minor, major, angle)).all():
        return None
    if minor < 20 or minor < 0.60 * major:
        return None  # Too small or seen nearly side-on
    angle = (angle + 90) % 180
    a = np.deg2rad(angle)
    c, s = np.cos(a), np.sin(a)
    axes = np.array([[c, -s], [s, c]]) * [major / 2, minor / 2]
    # A plausible ellipse must actually follow the contour all around.
    unit = (contour[:, 0] - center) @ np.linalg.inv(axes).T
    error = np.abs(np.linalg.norm(unit, axis=1) - 1)
    if np.percentile(error, 95) > (0.07 if usb else 0.10):
        return None
    if not usb and cv.contourArea(contour) < 0.68 * major * minor:
        return None

    t = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    offsets = axes @ [np.cos(t), np.sin(t)]
    x, y = np.rint(
        np.array(center)[:, None, None] + offsets[:, None] * _RADII[:, None]
    ).astype(int)
    h, w = hsv.shape[:2]
    if x.min() < 0 or x.max() >= w or y.min() < 0 or y.max() >= h:
        return None  # Require the full rim and its exterior in frame.
    hue, sat, val = hsv[y, x].transpose(2, 0, 1)
    pale = (sat < 75) & (val >= 148)
    ring = np.where(pale[_LIP], val[_LIP], 0).max(axis=0).astype(float)
    if usb:
        score = _usb_score(unit, ring, hue, sat, val)
        if score is None:
            return None
        return Rim(center, major, minor, angle, score)
    # Require a bright lip around a distinct, low-saturation interior. Sample
    # every sector so one uninterrupted obstruction cannot hide in an average.
    visible = ring > 0
    contrast = ring - val[_INSIDE] >= 12
    if visible.mean() < 0.90 or contrast.mean() < 0.65:
        return None
    if not (visible | np.roll(visible, 1) | np.roll(visible, 2)).all():
        return None
    if ((sat < 95) & (val >= 35))[: _INSIDE + 1].mean() < 0.90:
        return None
    # Burgundy wraps through OpenCV hue 179 -> 0. A slanted view often
    # exposes paper on only one side, just outside the rim.
    paper = ((hue >= 162) | (hue <= 4)) & (sat >= 90) & (val >= 37) & (val <= 205)
    exterior = paper[_OUTSIDE:].any(axis=0).mean()
    if exterior < 0.15:
        return None
    score = (visible.mean() + contrast.mean() + min(exterior / 0.4, 1)) / 3
    return Rim(center, major, minor, angle, float(score))


def detect_rim(bgr):
    """Find one fully visible opening or withhold selection on ambiguity."""
    if (
        not isinstance(bgr, np.ndarray)
        or bgr.dtype != np.uint8
        or bgr.ndim != 3
        or bgr.shape[2] != 3
        or not bgr.size
    ):
        raise ValueError("Expected a nonempty BGR uint8 image")
    smooth = cv.GaussianBlur(bgr, (3, 3), 0)
    hsv = cv.cvtColor(smooth, cv.COLOR_BGR2HSV)
    pale = cv.inRange(hsv, (0, 0, 148), (179, 74, 255))
    gray = cv.cvtColor(smooth, cv.COLOR_BGR2GRAY)
    edges = cv.Canny(gray, 35, 90)
    # A pale desk and cup interior can both pass the absolute brightness
    # threshold. Isolate a narrow lip brighter than the area beside it.
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9))
    ridges = cv.morphologyEx(gray, cv.MORPH_TOPHAT, kernel)
    lip = cv.inRange(ridges, 13, 255)
    # The cream interior often stays continuous when the white rim splits
    # into several bright arcs. Test it against the same exterior and rim.
    cream = cv.inRange(hsv, (10, 12, 180), (38, 60, 255))
    # Exposure shifts can join cream pixels to thin streaks outside the lip.
    # Clean the fit mask only. All colour and edge checks use the source HSV.
    cream = cv.morphologyEx(
        cream, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
    )
    hits = []
    for mask, usb in (
        (pale, False),
        (edges, False),
        (lip, False),
        (cv.inRange(ridges, 6, 255), True),
        (cream, True),
    ):
        for contour in cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_NONE)[0]:
            rim = _candidate(contour, hsv, usb)
            if rim is not None:
                hits.append(rim)
    # The inner and outer edges of the same lip can both yield a fit.
    distinct = []
    for rim in sorted(hits, key=lambda item: -item.score):
        if not any(
            np.linalg.norm(np.subtract(rim.center_px, old.center_px))
            < 0.12 * old.minor_px
            and 0.72 < rim.major_px / old.major_px < 1.38
            for old in distinct
        ):
            distinct.append(rim)
    if not distinct:
        return RimResult(None, "no complete burgundy rim", ())
    if len(distinct) > 1:
        return RimResult(None, "ambiguous", tuple(distinct))
    return RimResult(distinct[0], "unique", tuple(distinct))
