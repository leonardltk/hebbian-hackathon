"""Camera-only colour segmentation. This module cannot command hardware."""

import sys
from dataclasses import dataclass
from math import hypot
from pathlib import Path

deps = Path(__file__).resolve().parents[1] / ".rua-tools" / "tracking"
if deps.is_dir():
    sys.path.insert(0, str(deps))

import cv2 as cv
import numpy as np


@dataclass(frozen=True)
class Target:
    x: float
    y: float
    width: float
    height: float
    fraction: float
    hue: float
    saturation: float

    def delta(self, other):
        return hypot(self.x - other.x, self.y - other.y)


@dataclass(frozen=True)
class Profile:
    # The paper cup reads H=175, S=154, V=88 under this wrist camera.
    low: int = 162
    high: int = 179
    saturation: int = 90
    value: int = 37


def decode(jpeg):
    im = cv.imdecode(np.frombuffer(jpeg, np.uint8), cv.IMREAD_COLOR)
    if im is None or im.ndim != 3 or min(im.shape[:2]) < 100:
        raise ValueError("No usable wrist frame")
    return im


DESK_PROFILE = Profile()


def detect(im, profile=DESK_PROFILE):
    """Return every plausible cup region in normalized coordinates."""
    h, w = im.shape[:2]
    hsv = cv.cvtColor(cv.GaussianBlur(im, (3, 3), 0), cv.COLOR_BGR2HSV)
    mask = cv.inRange(
        hsv, (profile.low, profile.saturation, profile.value), (profile.high, 255, 205)
    )
    paper = cv.inRange(hsv, (0, 0, 148), (179, 70, 255))
    size = max(3, round(min(h, w) / 110) | 1)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size))
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel)
    joined = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel, iterations=2)
    components, labels, stats, _ = cv.connectedComponentsWithStats(
        joined, connectivity=8
    )
    hits = []
    for label in range(1, components):
        x, y, bw, bh, n = map(int, stats[label])
        if n < 0.0045 * w * h or n > 0.075 * w * h or bw < w * 0.064 or bh < h * 0.101:
            continue
        if not 0.25 <= bw / bh <= 1.55 or n / (bw * bh) < 0.39:
            continue
        real = (labels[y : y + bh, x : x + bw] == label) & (
            mask[y : y + bh, x : x + bw] != 0
        )
        if real.sum() < 0.30 * bw * bh:
            continue
        hs = np.median(hsv[y : y + bh, x : x + bw][real], axis=0)
        # A bright horizontal rim above a dark, saturated body rejects badge
        # outlines and other red surfaces. Allow the rim to be partly tilted.
        top = max(0, y - round(0.38 * bh))
        bottom = min(h, y + max(2, round(0.22 * bh)))
        rim = paper[top:bottom, max(0, x - bw // 6) : min(w, x + bw + bw // 6)]
        if (
            hs[1] < 105
            or not rim.size
            or np.count_nonzero(rim) < bw * bh * 0.028
            or np.count_nonzero(np.any(rim, axis=0)) < bw * 0.47
        ):
            continue
        hits.append(
            Target(
                (x + bw / 2) / w,
                (y + bh / 2) / h,
                bw / w,
                bh / h,
                n / (w * h),
                float(hs[0]),
                float(hs[1]),
            )
        )
    return sorted(hits, key=lambda t: -t.fraction)


class Lock:
    """Require three distinct fresh frames, then allow only the same target."""

    def __init__(self):
        self.last = None
        self.time_ns = 0
        self.count = 0

    def reset(self):
        self.last = None
        self.count = 0

    def push(self, candidates, timestamp, now_ns):
        if (
            not timestamp
            or timestamp <= self.time_ns
            or not -70e6 <= now_ns - timestamp <= 520e6
        ):
            self.reset()
            return None
        if timestamp - self.time_ns > 550e6:
            self.reset()
        self.time_ns = timestamp
        if len(candidates) != 1:
            self.reset()
            return None
        obj = candidates[0]
        if (
            obj.x - obj.width / 2 < 0.01
            or obj.x + obj.width / 2 > 0.99
            or obj.y - obj.height / 2 < 0.01
            or obj.y + obj.height / 2 > 0.98
        ):
            self.reset()
            return None
        old = self.last
        if old and (
            obj.delta(old) > 0.145
            or abs(old.hue - obj.hue) > 10
            or not 0.42 <= obj.fraction / old.fraction <= 2.4
        ):
            self.reset()
        self.last = obj
        self.count += 1
        return obj if self.count >= 3 else None
