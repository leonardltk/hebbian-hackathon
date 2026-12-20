"""Inspect a previously saved burst of SO-101 samples. No live data sources."""

import json
import math
import re

from silver_lane import ROLE

from .pickup_log import TRIAL_NAME

PAIR = re.compile(r"(seek[0-9]{1,6}(?:fresh)?)-pair([0-9]{1,6})\.json")


def wrist_candidate(image):
    """Experimental colour fit for the saved 320x240 wrist view only.

    Highlights cross hue zero. The lid can be clipped, but the candidate and
    its surrounding band must be visible. Never used by the controller.
    """
    from .prop import _surround, cv

    if image.shape != (240, 320, 3):
        return None
    h, s, v = cv.split(cv.cvtColor(image, cv.COLOR_BGR2HSV))
    purple = ((h > 114) & (h < 166) & (s > 35) & (v > 25)).astype("uint8")
    brown = ((h <= 20) | (h >= 170)) & (s > 42) & (v < 126) & (v > 9)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
    mask = cv.morphologyEx(brown.astype("uint8"), cv.MORPH_CLOSE, kernel)
    candidates = []
    for c in cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0]:
        area = cv.contourArea(c)
        if area < 350 or len(c) < 5:
            continue
        center, (width, length), _ = cv.fitEllipse(c)
        if (
            0 < width
            and 1.35 < length / width < 3
            and 0.66 < area / (length * width) < 0.88
            and _surround(c, purple, width) >= 0.72
        ):
            candidates.append(center)
    return candidates[0] if len(candidates) == 1 else None


def _center(path, wrist):
    from .prop import USB_PROFILE, cv, detect_prop

    try:
        if not path.is_file() or path.is_symlink() or path.stat().st_size > 8_000_000:
            return None
        im = cv.imread(str(path))
        if im is None:
            return None
        if wrist:
            return wrist_candidate(im)
        if im.shape == (720, 1280, 3):
            p = detect_prop(im, USB_PROFILE).prop
            return p.center_px if p else None
    except (OSError, cv.error, ValueError):
        return None
    return None


def _pixels(label, points):
    hits = [p for p in points if p is not None]
    line = f"{label} · candidates {len(hits)}/{len(points)}"
    if hits:
        x, y = zip(*hits, strict=True)
        line += f" · x {min(x):.1f}–{max(x):.1f}, y {min(y):.1f}–{max(y):.1f} px"
    return line


def _view_summary(paths, samples):
    """Never pair camera pixels with metric space or infer object contact."""
    wrist = [_center(p.with_suffix(".png"), True) for p in paths]
    top = [_center(p.with_suffix(".jpg"), False) for p in paths]
    lines = [_pixels("Wrist", wrist), _pixels("Overhead", top)]
    if wrist[0] and wrist[-1] and len(wrist) > 1:
        a, b = samples[0], samples[-1]
        if all(
            s.get("mode") == "holding" and not s.get("active_command") for s in (a, b)
        ):
            try:
                dz = 1000 * (b["tool"]["position"][2] - a["tool"]["position"][2])
                dy = wrist[-1][1] - wrist[0][1]
                if math.isfinite(dz):
                    lines.append(
                        f"First → last held samples · wrist image y {dy:+.1f} px (down positive) · tool height {dz:+.1f} mm"
                    )
            except (KeyError, TypeError, IndexError):
                pass
    lines.append(
        "Camera times may differ from joint samples. Pixels cannot verify depth, contact or retention."
    )
    return lines


def review_trial(folder, name):
    from .pickup_physics import analyze, summary

    paths = {}
    for path in folder.iterdir():
        match = PAIR.fullmatch(path.name)
        if match:
            paths.setdefault(match[1], []).append((int(match[2]), path))
    if name == "latest" and paths:
        name = max(paths, key=lambda n: int(TRIAL_NAME.fullmatch(n + ".json")[1]))
    if name not in paths:
        return ["No matching seek burst. Use --review seekN with a recorded trial."]
    pairs = sorted(paths[name])
    if [n for n, _ in pairs] != list(range(len(pairs))):
        return [f"{name} · missing or repeated sample indices · comparison withheld"]
    samples = []
    for _, path in pairs:
        try:
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 131072:
                raise ValueError
            row = json.loads(path.read_bytes())
            if not isinstance(row, dict) or row.get("arm") != ROLE:
                raise ValueError
            samples.append(row)
        except (ValueError, OSError):
            return [f"{name} · incomplete or mismatched sample · comparison withheld"]
    result = analyze(samples)
    lines = [f"Saved burst · {name} · {len(samples)} samples", *summary(result)]
    if result["status"] not in ("invalid", "mixed", "unknown"):
        try:
            lines.extend(_view_summary([path for _, path in pairs], samples))
        except ImportError:
            lines.append("Image analysis unavailable without the vision packages.")
    return lines
