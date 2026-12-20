"""Small, typed observations for Astra. No client, device access or actuation."""

import hashlib
from dataclasses import asdict

import numpy as np
from PIL import Image

from ..trials.vision import Unobserved

BENCH_MODEL = "gpt-6.3-astra"


def bench_image(rgb, exposure, cup, support):
    """Color work area from the selected workspace exposure, in original orientation."""
    if rgb.shape != (1080, 1920, 3) or rgb.dtype != np.uint8 or not exposure:
        raise Unobserved("Missing secondary-camera exposure or wrong format")
    u, v = cup.center_px
    a, b = cup.axes_px
    x, y = support
    # Include both task props and the approach. Exclude the surrounding room.
    box = (
        max(0, int(min(x - 310, u - a * 0.85))),
        max(0, int(min(y - 220, v - b * 0.8))),
        min(1920, int(max(x + 285, u + a * 0.76))),
        min(1080, int(max(y + 192, v + b * 1.9))),
    )
    x0, y0, x1, y1 = box
    crop = Image.fromarray(rgb[y0:y1, x0:x1])
    crop.thumbnail((1080, 810), Image.Resampling.LANCZOS)
    view = np.asarray(crop)
    return view, {
        **exposure,
        "source": "RUA Cloud workspace camera, unannotated RGB work area"
        if "camera" in exposure
        else "secondary USB camera, unannotated RGB work area",
        "crop_ltrb_px": box,
        "original_size_px": [1920, 1080],
        "image_size_px": crop.size,
        "rgb_sha256": hashlib.sha256(view.tobytes()).hexdigest(),
    }


def telemetry(state):
    """Allowlist only RUA's measured values. Never infer a mode from a picture."""
    if state is None or state.sampled_unix_nano is None or state.tool is None:
        raise Unobserved("RUA did not supply a timestamped tool state")
    last = state.last_command
    phase = last.phase if last else None
    end = getattr(phase, "completion", None)
    return {
        "source": "RUA arm feedback",
        "sampled_unix_ns": str(state.sampled_unix_nano.root),
        "revision": state.revision,
        "mode": state.mode.value,
        "controller": state.controller.value,
        "active_command": state.active_command is not None,
        "fault": bool(state.fault),
        "trip": bool(state.active_trip),
        "interlocked": bool(state.interlocks),
        "recovery_issue": bool(state.recovery_issue),
        "last_phase": phase.kind if phase else None,
        "last_outcome": end.outcome if end else None,
        "joints_rad": list(state.measured_joints),
        "jaw_normalized": state.gripper_opening,
        "reported_tool_m": list(state.tool.position),
        "saved_rest_rad": state.rest_pose,
    }


def pill_measurements(detection):
    return {
        "source": "wrist image segmentation",
        "image_shape": detection.image_shape,
        "candidates": [asdict(c) for c in detection.candidates],
    }


def cup_measurements(cup):
    if cup is None:
        return None
    return {
        "source": "fixed camera rim pixels",
        "center_px": cup.center_px,
        "axes_px": cup.axes_px,
        "angle_deg": cup.angle_deg,
        "visible_fraction": cup.visible_fraction,
        "fit_residual_px": cup.residual_px,
    }


def landing_images(before, after):
    """Transmit only rim-registered binary foreground masks. Never send room pixels."""
    images = {}
    for label, count in (("cup_before", before), ("cup_after", after)):
        if count is None or count.dark_mask is None:
            continue
        rgb = np.full((*count.dark_mask.shape, 3), 235, np.uint8)
        rgb[count.dark_mask] = [70, 32, 16]
        images[label] = rgb
    return images
