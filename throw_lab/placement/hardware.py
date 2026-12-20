"""Calibrated fixed RUA cameras for a caller-owned, supervised SDK session.

This module does not open a robot connection, acquire control, enable, or park.
The caller supplies the measured setup and a camera-specific rectification
function. An uncalibrated wrist view cannot replace a fixed overhead camera.
"""

import asyncio
import base64
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from hebbian_rua.client.contract.server_api import ObservationRequest, ObservationWait

from ..trials.jobs import ready
from ..trials.vision import Camera, Unobserved
from .sensors import Frame, TaskGeometry


@dataclass(frozen=True)
class FixedView:
    camera_name: str
    camera: Camera
    rectify: Callable[[bytes], np.ndarray]


class FixedRig:
    clock_domain = "rua_unix_ns"

    def __init__(
        self,
        client,
        arm_name: str,
        views: dict[str, FixedView],
        geometry: TaskGeometry,
        *,
        calibration_id: str,
        max_skew_ns: int,
    ):
        if len(views) < 3 or "overhead" not in views or not calibration_id.strip():
            raise ValueError("Supply measured overhead and stereo camera calibration")
        self.required_cameras = tuple(view.camera_name for view in views.values())
        if (
            len(set(self.required_cameras)) != len(views)
            or not all(self.required_cameras)
            or max_skew_ns <= 0
            or any(not callable(view.rectify) for view in views.values())
        ):
            raise ValueError(
                "Expected distinct rectified cameras and a positive measured skew bound"
            )
        self.client = client
        self.arm_name = arm_name
        self.views = dict(views)
        self.calibration = {name: view.camera for name, view in views.items()}
        self.calibration_id = calibration_id
        self.geometry = geometry
        self.max_skew_ns = max_skew_ns
        self.selection = ObservationRequest(
            arms=[arm_name],
            required_cameras=list(self.required_cameras),
            wait=ObservationWait(arm=arm_name, timeout_milliseconds=1500),
        )

    def barrier(self, held_ns):
        return held_ns

    async def capture(self, after_ns):
        async with asyncio.timeout(3):
            while True:
                answer = (await self.client.capture_observation(self.selection)).root
                if answer.status != "observation_captured":
                    raise Unobserved(f"Server observation failed: {answer.status}")
                arms = [a for a in answer.state.arms if a.arm == self.arm_name]
                if len(arms) != 1 or not ready(arms[0]):
                    raise Unobserved(
                        "No corresponding held state in camera observation"
                    )
                if set(answer.cameras) != set(self.required_cameras):
                    raise Unobserved("Incorrect camera selection")
                observed = answer.cameras
                if any(not frame.captured_at_unix_ns for frame in observed.values()):
                    raise Unobserved("No camera acquisition timestamp")
                times = [int(frame.captured_at_unix_ns) for frame in observed.values()]
                if (
                    min(times) > after_ns
                    and int(arms[0].sampled_unix_nano.root) > after_ns
                ):
                    if max(times) - min(times) > self.max_skew_ns:
                        raise Unobserved("Required camera frames are not synchronized")
                    break
                await asyncio.sleep(0.02)
        images = {
            key: view.rectify(
                base64.b64decode(observed[view.camera_name].jpeg_base64, validate=True)
            )
            for key, view in self.views.items()
        }
        frame = Frame(min(times), images)
        frame.check(self.calibration, after_ns)
        return frame

    def begin(self):
        """No high-rate, clock-synchronized stream has been calibrated at the bench."""

    def finish(self):
        # A post-release observation can verify containment. It cannot reconstruct flight.
        return iter(())
