"""Image decoding and independent evidence from the fixed bench view."""

import io
import math
from dataclasses import dataclass

import numpy as np
from PIL import Image

from ..trials.vision import Unobserved
from .perception import groups

WRIST = (320, 240)
BENCH = (1920, 1080)


def calibrated_image(jpeg, size):
    """Preserve the full field of view. Never stretch or crop a new camera."""
    with Image.open(io.BytesIO(jpeg), formats=("JPEG",)) as src:
        if src.width * size[1] != src.height * size[0]:
            raise Unobserved(
                f"Cloud image {src.width} x {src.height} differs from the calibrated "
                f"{size[0]} x {size[1]} aspect ratio. Register the new view."
            )
        rgb = src.convert("RGB")
        if rgb.size != size:
            rgb = rgb.resize(size, Image.Resampling.LANCZOS)
        return np.asarray(rgb)


def decode(data: bytes, size: tuple[int, int]) -> np.ndarray:
    with Image.open(io.BytesIO(data), formats=("JPEG",)) as source:
        if source.size != size:
            raise Unobserved(f"Expected a {size[0]} by {size[1]} JPEG")
        return np.asarray(source.convert("RGB"))


def _edges(image):
    # Use local contrast to tolerate illumination differences between sessions.
    h, w, _ = image.shape
    if (w, h) != BENCH or image.dtype != np.uint8:
        raise Unobserved("Unexpected external camera format")
    gray = image.reshape(h // 4, 4, w // 4, 4, 3).mean((1, 3, 4))
    return np.stack(
        [gray[1:-1, 2:] - gray[1:-1, :-2], gray[2:, 1:-1] - gray[:-2, 1:-1]]
    )


def register(images, base_region=(0, 432, 538, 1080)):
    """Select persistent edges on the fixed base, excluding movable props.

    The workstation's clamp and base occupy the lower left of the external
    view. A cable or the cup itself must not serve as a calibration point.
    The region is a rectangle in full-resolution external image pixels.
    """
    edges = np.stack([_edges(image) for image in images])
    # An edge must be present and point the same way in every reference.
    shared = np.maximum(edges.min(0), (-edges).min(0))
    points = []
    for y in range(0, shared.shape[1], 12):
        for x in range(0, shared.shape[2], 12):
            block = shared[:, y : y + 12, x : x + 12]
            axis, j, i = map(int, np.unravel_index(block.argmax(), block.shape))
            x0, y0, x1, y1 = base_region
            if (
                block[axis, j, i] > 32
                and x0 <= 4 * (x + i + 1) < x1
                and y0 <= 4 * (y + j + 1) < y1
            ):
                points.append(
                    (axis, y + j, x + i, int(np.sign(edges[0, axis, y + j, x + i])))
                )
    if len(points) < 20:
        raise Unobserved("Insufficient fixed landmarks across reference views")
    return tuple(points)


def registration_score(rgb, points):
    edges = _edges(rgb)
    axis, y, x, sign = np.asarray(points).T
    if (
        np.min([axis.min(), y.min(), x.min()]) < 0
        or axis.max() >= 2
        or y.max() >= edges.shape[1]
        or x.max() >= edges.shape[2]
        or not np.all(np.abs(sign) == 1)
    ):
        raise ValueError("Invalid camera registration pixels")
    return float(np.mean(edges[axis, y, x] * sign > 16))


@dataclass(frozen=True)
class Support:
    center_px: tuple[float, float]
    size_px: tuple[float, float]
    visible_area_px: int

    def fragment(self):
        """A uniquely segmented patch can direct an empty wrist search only."""
        return (
            self.visible_area_px >= 4000
            and min(self.size_px) >= 45
            and max(self.size_px) >= 100
            and max(self.size_px) <= 260
        )

    def on_table(self, anchor):
        # Require the revealed lid footprint at the demonstrated support,
        # allowing a small lateral shift as the jaws close.
        return (
            math.dist(self.center_px, anchor) <= 55
            and self.visible_area_px >= 15000
            and self.size_px[0] >= 145
            and self.size_px[1] >= 130
        )


def support(rgb):
    """Visible purple support. No assumption that a clipped lid is empty."""
    r, g, b = rgb[::4, ::4].astype(np.int16).transpose(2, 0, 1)
    mask = (b >= g + 18) & (r >= g + 20) & (b >= r - 20) & (r >= 70) & (b > 70)
    y, x = np.nonzero(mask)
    if not 100 <= len(x) < mask.size // 6:
        raise Unobserved("No distinct purple support in the fixed camera")
    regions = [region for region in groups(np.c_[x, y], gap=2) if len(region) >= 100]
    if len(regions) != 1:
        raise Unobserved("Ambiguous purple support in the fixed camera")
    region = regions[0] * 4
    return Support(
        tuple(map(float, region.mean(0))),
        tuple(map(float, np.ptp(region, 0))),
        len(region) * 16,
    )


def workspace_pills(rgb, plate):
    """Return one or two separate intact capsule centers in calibrated pixels.

    This presence check permits a stationary cable away from a capsule.
    It does not establish workspace clearance or authorize a grasp.
    The wrist observation and independent decision must still agree.
    Touching silhouettes are ambiguous, even when shadows could explain them.
    """
    x, y = map(round, plate.center_px)
    radius = round(min(plate.size_px) / 2)
    if (
        not plate.fragment()
        or not plate.on_table(plate.center_px)
        or x < radius
        or y < radius
        or x + radius >= rgb.shape[1]
        or y + radius >= rgb.shape[0]
    ):
        return ()
    patch = rgb[y - radius : y + radius + 1, x - radius : x + radius + 1]
    r, g, b = patch.astype(np.int16).transpose(2, 0, 1)
    # In cloud JPEGs the shaded plate rim also has more red than blue.
    # Its stronger blue-green contrast separates it from the brown capsule.
    brown = (
        (r > g + 18)
        & (r > b + 3)
        & (r < 155)
        & (g < 110)
        & (b < 132)
        & (2 * (b - g) <= 3 * (r - b))
    )
    v, u = np.nonzero(brown)
    inside = (u - radius) ** 2 + (v - radius) ** 2 <= radius**2
    points = np.c_[u[inside], v[inside]].astype(float) - radius
    components = [p for p in groups(points, gap=2) if len(p) >= 0.02 * radius**2]
    if (
        not 1 <= len(components) <= 2
        or len(points) - sum(map(len, components)) > 0.02 * radius**2
    ):
        return ()
    centers = []
    for component in components:
        center = component.mean(0)
        _, axes = np.linalg.eigh(np.cov(component.T))
        width, length = np.ptp(component @ axes, axis=0) / radius
        if (
            not 0.07 * radius**2 <= len(component) <= 0.36 * radius**2
            or not 0.25 <= width <= 0.53
            or not 0.55 <= length <= 1.08
            or not 1.45 <= length / width <= 3.2
            or len(component) / (width * length * radius**2) < 0.6
            or np.linalg.norm(center) > 0.82 * radius
            or np.linalg.norm(component, axis=1).max() >= 0.95 * radius
        ):
            return ()
        centers.append(tuple(map(float, center + (x, y))))

    # Reject neutral dark cable pixels at the pickup silhouette, including
    # thin crossings that leave the brown outline approximately intact.
    # Require a long connected shape so isolated JPEG noise is not a cable.
    neutral = (
        (np.abs(r - g) <= 18)
        & (np.abs(b - g) <= 22)
        & (np.maximum(np.maximum(r, g), b) < 125)
    )
    v, u = np.nonzero(neutral)
    cables = []
    for region in groups(np.c_[u, v], gap=1):
        if np.ptp(region, axis=0).max() >= 0.6 * radius:
            cables.append(region)
    clearance = max(3, round(0.07 * radius))
    # A small dilation supplies an explicit image-space clearance margin.
    for component in components:
        occupied = np.zeros(brown.shape, dtype=bool)
        u, v = (component + radius).astype(int).T
        occupied[v, u] = True
        padded = np.pad(occupied, clearance)
        near = np.zeros_like(occupied)
        for dv in range(-clearance, clearance + 1):
            for du in range(-clearance, clearance + 1):
                if du * du + dv * dv <= clearance**2:
                    near |= padded[
                        clearance + dv : clearance + dv + occupied.shape[0],
                        clearance + du : clearance + du + occupied.shape[1],
                    ]
        for cable in cables:
            u, v = cable.astype(int).T
            if near[v, u].any():
                return ()
        for other in components:
            if other is component:
                continue
            u, v = (other + radius).astype(int).T
            if near[v, u].any():
                return ()
    return tuple(sorted(centers))


def workspace_pill(rgb, plate):
    """Return the first deterministic capsule center, or None."""
    centers = workspace_pills(rgb, plate)
    return centers[0] if centers else None


class WorkspaceReference:
    """Retain one supervised start view across cycles. Never learn from a wait."""

    def __init__(self, confirm):
        self.confirm = confirm
        self.reference = None
        self.source = None

    async def authorize(self, image, source, file):
        if self.reference is not None:
            if source != self.source:
                raise Unobserved("The approved workspace camera changed")
            return
        if not await self.confirm(file):
            raise Unobserved("Workspace clearance was not confirmed")
        self.reference = image.copy()
        self.source = source

    def unchanged(self, image, plate):
        """Veto a spatially coherent change anywhere in the registered view.

        Only the observed capsule can enter or leave the plate. This change
        detector cannot identify people or establish clearance behind occlusions.
        """
        ref = self.reference
        if ref is None or image.shape != ref.shape or image.shape != (*BENCH[::-1], 3):
            return False

        # Downsample the complete view, including the arm and the return path.
        # Suppress only brown-to-purple transitions at the observed support.
        def cells(rgb):
            return rgb.reshape(135, 8, 240, 8, 3).mean((1, 3))

        a, b = cells(ref), cells(image)
        changed = np.max(np.abs(a - b), axis=2) > 32
        y, x = np.indices(changed.shape)
        u, v = plate.center_px
        disk = (8 * x + 4 - u) ** 2 + (8 * y + 4 - v) ** 2 <= (
            min(plate.size_px) / 2
        ) ** 2

        def purple(rgb):
            r, g, b = rgb.transpose(2, 0, 1)
            return (b >= g + 18) & (r >= g + 20) & (b >= r - 20)

        def brown(rgb):
            r, g, b = rgb.transpose(2, 0, 1)
            return (r > g + 18) & (r > b + 3) & (r < 155) & (g < 110) & (b < 132)

        changed &= ~(disk & ((purple(a) & brown(b)) | (brown(a) & purple(b))))
        # Reject a 3-by-3 block, a coherent thin change or widespread changes.
        if changed.sum() > 160:
            return False
        windows = np.lib.stride_tricks.sliding_window_view(changed, (5, 5))
        return bool(windows.sum(axis=(-2, -1)).max() < 9)
