"""Camera observations and task geometry. All lengths are metres in the arm base frame."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ..trials.vision import Camera, Unobserved


@dataclass(frozen=True)
class TaskGeometry:
    # The simulator uses a measured-size fixture from the grip diagnostics.
    # These are explicit fixture inputs. A real rig must supply its own calibration.
    support_z: float = 0.012
    plate_radius: float = 0.032
    radius: float = 0.0065
    half_length: float = 0.013
    cup_radius: float = 0.045
    floor_radius: float = 0.048
    floor_z: float = 0.004
    rim_z: float = 0.080

    def __post_init__(self):
        if not (
            0 < self.radius < self.half_length < self.cup_radius <= self.floor_radius
            and self.plate_radius > self.half_length
            and 0 < self.floor_z < self.rim_z
            and self.support_z >= 0
            and np.isfinite(list(vars(self).values())).all()
        ):
            raise ValueError("Invalid measured task geometry")


@dataclass(frozen=True)
class Frame:
    stamp_ns: int
    images: dict[str, np.ndarray]

    def check(self, calibration, after):
        if self.stamp_ns <= after or set(self.images) != set(calibration):
            raise Unobserved("Missing camera or stale capture")
        for name, camera in calibration.items():
            image = self.images[name]
            if image.dtype != np.uint8 or image.shape != (
                camera.height,
                camera.width,
                3,
            ):
                raise Unobserved(f"Unexpected image dimensions for {name}")


class Rig(Protocol):
    calibration: dict[str, Camera]
    geometry: TaskGeometry
    required_cameras: tuple[str, ...]
    clock_domain: str

    def barrier(self, held_ns: int) -> int: ...
    async def capture(self, after_ns: int) -> Frame: ...
    def begin(self) -> None: ...
    def finish(self) -> Iterator[Frame]: ...
