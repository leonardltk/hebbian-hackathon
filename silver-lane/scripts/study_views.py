"""Geometry from saved pictures only. Never loads the SDK, a camera or a token.

Run with python -m scripts.study_views. Seed ellipses are (cx, cy, full width,
full height, clockwise angle), in pixels and degrees. Fits are in image space.
A pale curved edge cannot establish cup identity, depth or physical clearance.
"""

import argparse
import json
from pathlib import Path

from cup_tracker.vision import cv, np


def axes(ellipse, angles):
    _, _, w, h, deg = ellipse
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return (
        np.stack((w * np.cos(angles), h * np.sin(angles)), 1)
        @ np.array([[c, s], [-s, c]])
        / 2
    )


def fit(points):
    (x, y), (minor, major), angle = cv.fitEllipse(np.array(points, np.float32))
    return np.array((x, y, major, minor, (angle + 90) % 180))


def radial_error(ellipse, xy):
    a = axes(ellipse, np.array([0, np.pi / 2]))
    local = (xy - ellipse[:2]) @ np.linalg.inv(a)
    r = np.linalg.norm(local, axis=1)
    return np.linalg.norm(xy - ellipse[:2], axis=1) * np.abs(
        1 - 1 / np.maximum(r, 1e-6)
    )


def max_gap(hit):
    """Largest unsupported angular span, including across the angle wrap."""
    nz = np.flatnonzero(hit)
    if not len(nz):
        return 360
    return round(
        float((np.diff(np.r_[nz, nz[0] + len(hit)]).max() - 1) * 360 / len(hit))
    )


def _channels(bgr):
    return (
        cv.cvtColor(bgr, cv.COLOR_BGR2GRAY).astype(np.float32),
        np.ptp(bgr, axis=2).astype(np.float32),
    )


def ring(bgr, seed):
    """Refine a manually identified white lip from radial brightness ridges.

    Sample each sector once. Reject unsupported extrapolation and refine on
    inliers only. Never treat clipped or interrupted rims as complete.
    """
    return _refine(*_channels(bgr), seed)


def _refine(gray, chroma, seed):
    h, w = gray.shape
    ellipse = np.array(seed, dtype=float)
    if (
        ellipse.shape != (5,)
        or not np.isfinite(ellipse).all()
        or min(ellipse[2:4]) < 18
        or max(ellipse[2:4]) > 2 * max(w, h)
        or not 0 <= ellipse[0] < w
        or not 0 <= ellipse[1] < h
    ):
        raise ValueError("Expected an in-frame centre and two full diameters")
    theta = np.arange(120) * 2 * np.pi / 120
    # Compare both sides of the rolled edge. The large USB rim is wider
    # than the wrist rim, especially out of focus. Work in half-pixel steps.
    flank = int(np.clip(round(float(ellipse[2:4].mean()) * 0.022), 3, 4))
    k = 2 * flank
    for step in range(4):
        spokes = axes(ellipse, theta)
        radius = np.linalg.norm(spokes, axis=1, keepdims=True)
        reach = min(14, max(4, round(float(radius.mean()) * 0.14))) if not step else 5
        d = np.arange(-reach - flank, reach + flank + 1, 0.5)
        grid = ellipse[:2] + spokes[:, None, :] * (
            1 + d[None, :, None] / radius[:, None]
        )
        x, y = np.moveaxis(grid.astype(np.float32), 2, 0)
        valid = (x >= 0) & (x < w - 1) & (y >= 0) & (y < h - 1)
        g = cv.remap(gray, x, y, cv.INTER_LINEAR)
        chrom = cv.remap(chroma, x, y, cv.INTER_LINEAR)
        peak = g[:, k:-k]
        diff = peak - np.maximum(g[:, : -2 * k], g[:, 2 * k :])
        support = (
            valid[:, : -2 * k]
            & valid[:, 2 * k :]
            & (peak >= 130)
            & (chrom[:, k:-k] < 40)
            & (diff >= 8)
        )
        score = np.where(support, diff - 1.8 * np.abs(d[k:-k]), -np.inf)
        idx = score.argmax(axis=1)
        good = np.isfinite(score.max(axis=1))
        points = grid[np.arange(len(idx)), idx + k]
        if good.sum() < 48:
            return None
        candidate = fit(points[good])
        if not np.isfinite(candidate).all() or candidate[3] < max(
            12, 0.5 * candidate[2]
        ):
            return None
        good &= radial_error(candidate, points) < 2.5
        if good.sum() < 48:
            return None
        ellipse = fit(points[good])
        if not np.isfinite(ellipse).all() or min(ellipse[2:4]) < 12:
            return None
    predicted = axes(ellipse, theta) + ellipse[:2]
    cropped = bool(np.any((predicted < 2) | (predicted > [w - 3, h - 3])))
    gap = max_gap(good)
    error = np.percentile(radial_error(ellipse, points[good]), 90)
    if gap > 185 or error > 2.4:
        return None
    status = (
        "clipped"
        if cropped
        else "interrupted"
        if good.mean() < 0.83 or gap > 18
        else "continuous"
    )
    return {
        "ellipse": ellipse.round(2).tolist(),
        "status": status,
        "sectors": int(good.sum()),
        "total": len(good),
        "gap": gap,
        "p90": round(float(error), 2),
        "samples": np.rint(points[good]).astype(int).tolist(),
    }


def _ridge_seeds(gray):
    """Recover tilted ellipses from thin light edges in an overhead image."""
    h, w = gray.shape
    small = min(w, h)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (11, 11))
    ridge = cv.morphologyEx(gray, cv.MORPH_TOPHAT, kernel)
    edges = cv.findContours(
        (ridge >= 9).astype(np.uint8), cv.RETR_LIST, cv.CHAIN_APPROX_NONE
    )[0]
    for c in sorted(edges, key=len, reverse=True)[:80]:
        if len(c) < max(40, small * 0.15):
            break
        seed = fit(c)
        x, y, major, minor, _ = seed
        if not (
            np.isfinite(seed).all()
            and 0 <= x < w
            and 0 <= y < h
            and max(26, small * 0.08) <= major <= small * 1.25
            and minor >= max(18, 0.5 * major)
        ):
            continue
        if np.percentile(radial_error(seed, c[:, 0]), 75) <= 4:
            yield seed


def rings(bgr):
    """Generate elliptical and circular rim hypotheses and keep supported fits.

    A wrist view can lose all of the dark paper. Search for thin pale ridges
    independently of cup colour. Report ALL fits, including clipped evidence.
    Never assign identity, or combine a colour patch from a different object.
    """
    h, w = bgr.shape[:2]
    if min(h, w) < 24:
        return []
    gray, chroma = _channels(bgr)
    candidates = list(_ridge_seeds(gray.astype(np.uint8)))[:24]
    factor = min(1, 520 / max(h, w))
    g = cv.resize(
        gray.astype(np.uint8), None, fx=factor, fy=factor, interpolation=cv.INTER_AREA
    )
    span = min(g.shape)
    seeds = (
        None
        if span < 32
        else cv.HoughCircles(
            cv.GaussianBlur(g, (3, 3), 0),
            cv.HOUGH_GRADIENT,
            1.1,
            max(16, span / 8),
            param1=80,
            param2=24,
            minRadius=max(12, round(span / 17)),
            maxRadius=round(span * 0.45),
        )
    )
    if seeds is not None:
        for x, y, radius in seeds[0, :32] / factor:
            if 0 <= x < w and 0 <= y < h:
                candidates.append([x, y, 2 * radius, 2 * radius, 0])
    matches = []
    for seed in candidates:
        proposal = _refine(gray, chroma, seed)
        if not proposal or proposal["sectors"] < 60 or proposal["p90"] > 1.9:
            continue
        matches.append(proposal)
    distinct = []
    for match in sorted(matches, key=lambda m: (-m["sectors"], m["p90"])):
        cx, cy, a, _, _ = match["ellipse"]
        if not any(
            np.hypot(cx - v["ellipse"][0], cy - v["ellipse"][1]) < 0.2 * a
            and abs(a - v["ellipse"][2]) < 0.25 * a
            for v in distinct
        ):
            distinct.append(match)
    return distinct


def _region(bgr, hsv, contour, mask):
    """Keep only contour geometry and median colour, never scene pixels."""
    ellipse = fit(contour)
    filled = np.zeros(mask.shape, np.uint8)
    cv.drawContours(filled, [contour], -1, 255, -1)
    keep = (filled > 0) & (mask > 0)
    n = min(64, len(contour))
    idx = np.arange(n) * len(contour) // n
    return {
        "ellipse": ellipse.round(2).tolist(),
        "samples": contour[idx, 0].tolist(),
        "rgb": np.median(bgr[keep], axis=0).astype(int)[::-1].tolist(),
        "hsv": np.median(hsv[keep], axis=0).astype(int).tolist(),
    }


def _props(hsv, lid, threshold, value_max):
    hue, sat, value = cv.split(hsv)
    # The overhead camera puts the prop near the red hue wrap. The cable
    # crossing the lid is also dark, but bluer and much more elongated.
    mask = (
        ((hue >= threshold) | (hue <= 23))
        & (value >= 32)
        & (value <= value_max)
        & (sat >= 50)
    ).astype(np.uint8) * 255
    outline = fit(lid)
    area = cv.contourArea(lid)
    inside = np.zeros_like(mask)
    cv.drawContours(inside, [lid], -1, 255, -1)
    mask = cv.bitwise_and(inside, mask)
    mask = cv.morphologyEx(
        mask, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
    )
    for c in cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0]:
        surface = cv.contourArea(c)
        if len(c) < 12 or not max(17, 0.006 * area) < surface < 0.18 * area:
            continue
        x, y, length, width, _ = fit(c)
        if (
            not np.isfinite([x, y, length, width]).all()
            or width < 4
            or not 1.08 <= length / width <= 4
            or surface < 0.84 * cv.contourArea(cv.convexHull(c))
            or surface < 0.53 * length * width
            or cv.pointPolygonTest(lid, (float(x), float(y)), True) < length * 0.49
            or length > 0.57 * outline[2]
        ):
            continue
        yield c, mask


def _round_lid(contour):
    ellipse = fit(contour)
    if not np.isfinite(ellipse).all() or ellipse[3] < max(8, 0.68 * ellipse[2]):
        return False
    return np.percentile(radial_error(ellipse, contour[:, 0]), 85) <= 0.07 * ellipse[2]


def _trim_strand(contour):
    # A blue-purple cable can touch the lid silhouette. Only retry a poor
    # fit and only remove strands narrower than about 9% of lid diameter.
    x, y, w, h = cv.boundingRect(contour)
    patch = np.zeros((h + 2, w + 2), np.uint8)
    cv.drawContours(patch, [contour], -1, 255, -1, offset=(1 - x, 1 - y))
    side = 2 * int(np.sqrt(cv.contourArea(contour)) * 0.05) + 1
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (side, side))
    opened = cv.morphologyEx(patch, cv.MORPH_OPEN, kernel)
    pieces = cv.findContours(
        opened, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE, offset=(x - 1, y - 1)
    )[0]
    if (
        len(pieces) != 1
        or len(pieces[0]) < 30
        or cv.contourArea(pieces[0]) < 0.85 * cv.contourArea(contour)
    ):
        return None
    return pieces[0] if _round_lid(pieces[0]) else None


def on_lid(bgr):
    """Overhead-specific, offline candidates. Keep ambiguous detections separate."""
    hsv = cv.cvtColor(bgr, cv.COLOR_BGR2HSV)
    purple = cv.inRange(hsv, (120, 48, 42), (162, 255, 245))
    hits = []
    for lid in cv.findContours(purple, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0]:
        if len(lid) < 30 or cv.contourArea(lid) < max(
            250, 0.001 * bgr.shape[0] * bgr.shape[1]
        ):
            continue
        x, y, w, h = cv.boundingRect(lid)
        if min(x, y) < 1 or x + w >= bgr.shape[1] or y + h >= bgr.shape[0]:
            continue
        if not _round_lid(lid):
            lid = _trim_strand(lid)
            if lid is None:
                continue
        support = _region(bgr, hsv, lid, purple)
        light = support["hsv"][2]
        props = list(_props(hsv, lid, 162, round(light * 0.87)))
        features = []
        for c, mask in props:
            prop = _region(bgr, hsv, c, mask)
            # Pixel footprint from the enclosing rectangle. An ellipse fit
            # extends beyond a capsule's rounded ends.
            (_, _), (a, b), _ = cv.minAreaRect(c)
            prop["span"] = [
                round(float(i + 1), 1) for i in sorted([a, b], reverse=True)
            ]
            features.append(prop)
        hits.append({"lid": support, "pills": features})
    return hits


def foot_arc(bgr, box):
    """Estimate a cup footprint from an identified lower paper edge.

    The pale foot itself can be in shadow. Treat this partial-arc fit as
    display context only. The centre is sensitive to the selected crop.
    """
    x, y, w, h = box
    if min(x,y)<0 or min(w,h)<10 or x+w>bgr.shape[1] or y+h>bgr.shape[0]:
        raise ValueError("Select an in-frame crop around the lower edge of the paper")
    patch=bgr[y:y+h,x:x+w]
    sat=cv.cvtColor(patch,cv.COLOR_BGR2HSV)[:,:,1]
    _,green,red=cv.split(patch.astype(np.int16))
    brown=(red-green>10)&(sat>26)&(green<140)
    cols=np.flatnonzero(brown.any(axis=0))
    if len(cols)<max(18,.6*w):
        return None
    rows=h-1-brown[::-1,cols].argmax(axis=0)
    points=np.column_stack([x+cols,y+rows])
    if np.ptp(rows)<h*.2:return None
    ell=fit(points)
    if not (np.isfinite(ell).all() and x<ell[0]<x+w and y-h*.5<ell[1]<y+h and
            w*.8<ell[2]<w*1.55 and ell[3]>.5*ell[2]):
        return None
    return {"status":"partial","ellipse":ell.round(2).tolist(),"samples":points[::4].tolist(),"box":list(box)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--rim", nargs=5, type=float)
    parser.add_argument("--foot", nargs=4, type=int, metavar=("X","Y","WIDTH","HEIGHT"))
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error("Choose a local saved still")
    bgr = cv.imread(str(args.image), cv.IMREAD_COLOR)
    if bgr is None:
        parser.error("Could not decode image")
    try:
        rims = rings(bgr) if args.rim is None else [ring(bgr, args.rim)]
        foot = foot_arc(bgr,args.foot) if args.foot else None
    except ValueError as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                "size": list(bgr.shape[1::-1]),
                "rims": [r for r in rims if r],
                "supports": on_lid(bgr),
                "foot": foot,
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
