"""A calibrated RGB sensor adapter. Only this adapter renders MuJoCo poses."""

import asyncio
import json
from dataclasses import asdict

import mujoco as mj
import numpy as np

from ..physics import BASE, CUP_RADIUS, RADIUS, RIM, SEGMENT
from .replay import scene
from .vision import Camera, ImageSet, Props, Vision


class Renderer:
    """Render the same physical scene from three synchronized, rectified cameras."""

    def __init__(self):
        model, self.data, _ = scene()
        self.model = model
        model.geom("pill").rgba[:] = [1, 0.05, 0.01, 1]
        # Clear walls make a settled capsule visible in both lateral views.
        model.geom_rgba[model.geom_bodyid == model.body("target").id] = [0.01, 0.49, 0.43, 0.11]
        model.geom("bottom").rgba[:] = [0.06, 0.60, 0.52, 1]
        self.renderer = mj.Renderer(model, 640, 960)
        self.views = []
        cameras = []
        for azimuth, elevation in [(90, -90), (90, -12), (128, -16)]:
            view = mj.MjvCamera()
            view.lookat[:] = [0.275, 0, 0.06]
            view.distance, view.azimuth, view.elevation = 0.82, azimuth, elevation
            self.views.append(view)
            self.renderer.update_scene(self.data, camera=view)
            stereo = self.renderer.scene.camera
            origin = np.mean([eye.pos for eye in stereo], axis=0)
            eye = stereo[0]
            focal = 640 * eye.frustum_near / (eye.frustum_top - eye.frustum_bottom)
            right = np.cross(eye.forward, eye.up)
            cameras.append(Camera(
                960, 640, focal, focal, 480, 320,
                *(tuple(map(float, vector)) for vector in (origin, right, -eye.up, eye.forward)),
            ))
        props = Props(RADIUS, SEGMENT, CUP_RADIUS, float(model.geom("bottom").size[0]), BASE, RIM)
        self.vision = Vision(*cameras, props)

    def expose(self, stamp, joints_and_prop, cup):
        self.data.qpos[:] = joints_and_prop
        self.data.mocap_pos[0] = cup
        mj.mj_forward(self.model, self.data)
        images = []
        for view in self.views:
            self.renderer.update_scene(self.data, camera=view)
            images.append(self.renderer.render())
        return ImageSet(stamp, *images)

    def close(self):
        self.renderer.close()


class SimCameras:
    """Buffer exposures at capture time. Render later to keep RUA's clock independent."""

    def __init__(self, plant, renderer, directory):
        self.plant, self.renderer = plant, renderer
        self.directory = directory
        self.directory.mkdir()
        self.vision = renderer.vision
        (directory / "calibration.json").write_text(json.dumps(asdict(self.vision), indent=2) + "\n")
        self.count = 0
        self.buffer = None
        self.next_frame = 0

    def now(self):
        with self.plant.lock:
            return self.plant.data.time

    def _snapshot(self):
        d = self.plant.data
        return d.time, d.qpos.copy(), d.mocap_pos[0].copy()

    def sample(self, plant):
        """Called by the sensor producer with the plant lock already held."""
        if self.buffer is not None and plant.data.time + 1e-8 >= self.next_frame:
            self.buffer.append(self._snapshot())
            self.next_frame += 0.010

    def _render(self, snapshot):
        images = self.renderer.expose(*snapshot)
        self.count += 1
        np.savez_compressed(
            self.directory / f"{self.count:04d}.npz",
            time_s=images.time_s,
            overhead=images.overhead,
            front=images.front,
            diagonal=images.diagonal,
        )
        return images

    async def capture(self, after):
        async with asyncio.timeout(2):
            while True:
                with self.plant.lock:
                    if self.plant.data.time > after:
                        snapshot = self._snapshot()
                        break
                self.plant.check()
                await asyncio.sleep(0.005)
        return self._render(snapshot)

    def begin(self):
        with self.plant.lock:
            if self.buffer is not None:
                raise RuntimeError("An exposure sequence is already active")
            self.buffer = []
            self.next_frame = self.plant.data.time + 0.010
            return self.plant.data.time

    def finish(self):
        with self.plant.lock:
            exposures, self.buffer = self.buffer, None
        if not exposures:
            raise RuntimeError("Missing exposure sequence")
        return (self._render(entry) for entry in exposures)
