"""Calibration for a simulated wrist mount, separate from hardware calibration."""

import math
from dataclasses import asdict

import numpy as np

from ..trials.vision import Camera
from .perception import project

MOUNT_POSITION = (-0.015, -0.010, 0.025)
MOUNT_XYAXES = (-0.6, 0.8, 0.0, 0.0, 0.0, -1.0)
FOVY_DEG = 34.0


def calibration(model, data, name="wrist_closeup"):
    camera_id = model.camera(name).id
    rotation = data.cam_xmat[camera_id].reshape(3, 3)
    focal = 640 / (2 * math.tan(math.radians(FOVY_DEG) / 2))
    return Camera(
        960,
        640,
        focal,
        focal,
        480,
        320,
        tuple(data.cam_xpos[camera_id]),
        tuple(rotation[:, 0]),
        tuple(-rotation[:, 1]),
        tuple(-rotation[:, 2]),
    )


def metadata(camera, overhead, xy, plane_z, stamp_ns):
    return {
        "camera": "simulated_wrist_mount",
        "simulated": True,
        "stamp_ns": stamp_ns,
        "clock_domain": "mujoco_ns",
        "mount_frame": "gripper_frame",
        "mount_position_m": MOUNT_POSITION,
        "mount_xyaxes": MOUNT_XYAXES,
        "calibration": asdict(camera),
        "overhead_calibration": asdict(overhead),
        "plane_z_m": plane_z,
        "target_center_px": project(camera, (*xy, plane_z)).tolist(),
        "axis_convention": "degrees clockwise from image right, modulo 180",
        "calibration_status": "simulated fixture assumption, not hardware calibration",
    }


def axis_to_overhead(axis_deg, camera_metadata, center_px=None):
    """Map the wrist line through the support plane into overhead image coordinates."""
    camera = Camera(**camera_metadata["calibration"])
    overhead = Camera(**camera_metadata["overhead_calibration"])
    center = np.asarray(
        center_px if center_px is not None else camera_metadata["target_center_px"]
    )
    angle = math.radians(axis_deg)
    direction = np.asarray([math.cos(angle), math.sin(angle)])
    points = camera.plane(
        np.asarray([center - 8 * direction, center + 8 * direction]),
        camera_metadata["plane_z_m"],
    )
    image = np.asarray(
        [project(overhead, (*xy, camera_metadata["plane_z_m"])) for xy in points]
    )
    delta = image[1] - image[0]
    return math.degrees(math.atan2(delta[1], delta[0])) % 180
