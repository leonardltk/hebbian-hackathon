"""Offline brown prop detection on a purple lid. Outputs are image pixels.

This is a colour and shape filter for a known lab prop. A unique result
does not establish identity, depth, physical size or a safe grasp point.
"""

from dataclasses import dataclass

from cup_tracker.vision import cv, np


@dataclass(frozen=True)
class PropProfile:
    # OpenCV HSV. The overhead camera needs its own profile below.
    purple_low: tuple[int, int, int] = (116, 42, 38)
    purple_high: tuple[int, int, int] = (159, 255, 255)
    brown_low: tuple[int, int, int] = (5, 55, 24)
    brown_high: tuple[int, int, int] = (26, 255, 202)
    min_lid_fraction: float = 0.002
    min_minor_px: float = 4.5
    min_purple_ring: float = 0.6


@dataclass(frozen=True)
class Lid:
    center_px: tuple[float, float]
    box_px: tuple[int, int, int, int]  # left, top, width, height
    dark_crossings: int = 0  # Image occlusions only, no depth information


@dataclass(frozen=True)
class Prop:
    center_px: tuple[float, float]
    major_px: float  # Full ellipse diameters
    minor_px: float
    angle_deg: float  # Clockwise from image +X, modulo 180. Unstable if round.
    lid_center_px: tuple[float, float]
    lid_box_px: tuple[int, int, int, int]


@dataclass(frozen=True)
class PropResult:
    prop: Prop | None
    reason: str
    candidates: tuple[Prop, ...]
    lids: tuple[Lid, ...]

    @property
    def dark_crossings(self):
        """Count long dark strips over visible lids, unrelated to physical clearance."""
        return sum(lid.dark_crossings for lid in self.lids)


def _dark_crossings(value, contour, box):
    # The overhead lead looks dark against purple. Count elongated regions
    # separately from the brown oval, with contrast relative to each lid.
    x, y, w, h = box
    inside = np.zeros((h, w), np.uint8)
    cv.drawContours(inside, [contour], -1, 255, -1, offset=(-x, -y))
    patch = value[y : y + h, x : x + w]
    threshold = int(np.median(patch[inside > 0]) * 0.72)
    dark = cv.bitwise_and(inside, cv.inRange(patch, 0, threshold))
    count = 0
    for segment in cv.findContours(dark, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
        width, length = sorted(cv.minAreaRect(segment)[1])
        if width >= 2 and length >= max(4 * width, 0.45 * min(w, h)):
            count += 1
    return count


def _lids(purple, value, profile):
    # Use the outer boundary so the hole from the prop cannot bias the centre.
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
    mask = cv.morphologyEx(purple, cv.MORPH_OPEN, kernel)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel)
    for contour in cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
        area = cv.contourArea(contour)
        if area < max(150, profile.min_lid_fraction * purple.size):
            continue
        x, y, w, h = cv.boundingRect(contour)
        if min(w, h) < 14 or area < 0.42 * w * h:
            continue
        if x <= 0 or y <= 0 or x + w >= mask.shape[1] or y + h >= mask.shape[0]:
            continue
        m = cv.moments(contour)
        center = (m["m10"] / m["m00"], m["m01"] / m["m00"])
        box = (x, y, w, h)
        yield contour, Lid(center, box, _dark_crossings(value, contour, box))


def _surround(contour, purple, minor):
    """How much of the strip immediately outside the prop is lid-coloured?"""
    x, y, w, h = cv.boundingRect(contour)
    r = max(2, round(0.4 * minor))
    x0, y0 = x - r, y - r
    if x0 < 0 or y0 < 0 or x + w + r > purple.shape[1] or y + h + r > purple.shape[0]:
        return 0
    patch = purple[y0 : y + h + r, x0 : x + w + r]
    fill = np.zeros_like(patch)
    cv.drawContours(fill, [contour], -1, 255, -1, offset=(-x0, -y0))
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    ring = cv.dilate(fill, kernel) > fill
    return float(np.mean(patch[ring] != 0))


DEFAULT_PROFILE = PropProfile()
# One overhead USB frame measured HSV ~174/95/105 on the prop and
# ~154/120/155 on the lid. Burgundy paper overlaps in hue, so require the
# lid surround and limit saturation. Recheck the profile after lighting changes.
USB_PROFILE = PropProfile(
    purple_low=(134, 42, 38),
    brown_low=(160, 52, 50),
    brown_high=(179, 132, 166),
    min_minor_px=9,
    min_purple_ring=0.70,
)


def detect_prop(bgr, profile=DEFAULT_PROFILE):
    """Return a unique prop or withhold selection while reporting visible lids."""
    if (
        not isinstance(bgr, np.ndarray)
        or bgr.dtype != np.uint8
        or bgr.ndim != 3
        or bgr.shape[2] != 3
        or not bgr.size
    ):
        raise ValueError("Expected a nonempty BGR uint8 image")
    hsv = cv.cvtColor(bgr, cv.COLOR_BGR2HSV)
    purple = cv.inRange(hsv, profile.purple_low, profile.purple_high)
    lids = list(_lids(purple, hsv[:, :, 2], profile))
    if not lids:
        return PropResult(None, "no complete purple lid", (), ())
    brown = cv.inRange(hsv, profile.brown_low, profile.brown_high)
    hits = []
    # A wooden desk can surround the lid and create nested brown components.
    for contour in cv.findContours(brown, cv.RETR_LIST, cv.CHAIN_APPROX_NONE)[0]:
        area = cv.contourArea(contour)
        if (
            len(contour) < 10
            or area < 18
            or area < 0.78 * cv.contourArea(cv.convexHull(contour))
        ):
            continue
        center, (minor, major), angle = cv.fitEllipse(contour)
        if not np.isfinite((*center, minor, major, angle)).all():
            continue
        if (
            minor < profile.min_minor_px
            or major > 4.5 * minor
            or area < 0.58 * major * minor
        ):
            continue
        # A connected pair can still have a convincing overall ellipse. Look
        # for a pinched outline, allowing raster error at small image sizes.
        theta = np.deg2rad(angle + 90)
        c, s = np.cos(theta), np.sin(theta)
        aligned = (contour[:, 0] - center) @ np.array([[c, -s], [s, c]])
        radius = np.linalg.norm(aligned / [major / 2, minor / 2], axis=1)
        if np.max(np.abs(radius - 1)) > max(0.22, 2.5 / minor):
            continue
        for boundary, lid in lids:
            if area > 0.15 * cv.contourArea(boundary):
                continue
            if cv.pointPolygonTest(boundary, center, True) <= 0.5 * major:
                continue
            if _surround(contour, purple, minor) < profile.min_purple_ring:
                continue
            hits.append(
                Prop(
                    center, major, minor, (angle + 90) % 180, lid.center_px, lid.box_px
                )
            )
    refs = tuple(lid for _, lid in lids)
    if len(hits) != 1:
        return PropResult(
            None, "ambiguous" if hits else "no brown prop on lid", tuple(hits), refs
        )
    return PropResult(hits[0], "unique", tuple(hits), refs)
