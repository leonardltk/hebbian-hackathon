"""Render calibrated views of the actual MuJoCo scene, including occlusions."""

import asyncio
import copy
import math
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from ..physics import make_model
from ..trials.vision import Camera
from .sensors import Frame, TaskGeometry
from .wrist_camera import FOVY_DEG, MOUNT_POSITION, MOUNT_XYAXES, calibration, metadata

VIEWS = {
    "overhead": (90, -90),
    "front": (90, -14),
    "diagonal": (148, -22),
    "opposite": (228, -16),
}


def fixture(
    geometry: TaskGeometry,
    plate_xy: tuple[float, float],
    *,
    multiple=False,
    distractors=False,
    occluded=False,
    clustered=False,
):
    extra = (
        ("other", "third")
        if clustered
        else (("other",) if multiple or distractors else ())
    )

    def install(world):
        for parent in world.iter():
            site = parent.find("site[@name='gripper_frame']")
            if site is not None:
                mount = ET.SubElement(
                    parent,
                    "body",
                    name="wrist_camera_mount",
                    pos=site.get("pos"),
                    quat=site.get("quat"),
                )
                ET.SubElement(
                    mount,
                    "camera",
                    name="wrist_closeup",
                    mode="fixed",
                    pos=" ".join(map(str, MOUNT_POSITION)),
                    xyaxes=" ".join(map(str, MOUNT_XYAXES)),
                    fovy=str(FOVY_DEG),
                )
                break
        pill = world.find(".//geom[@name='pill']")
        pill.set("size", f"{geometry.radius} {geometry.half_length - geometry.radius}")
        for suffix in extra:
            other = copy.deepcopy(world.find("body[@name='prop']"))
            other.set("name", f"prop_{suffix}")
            other.find("freejoint").set("name", f"free_{suffix}")
            other.find("geom").set("name", f"pill_{suffix}")
            world.append(other)
        plate_z = geometry.support_z / 2
        ET.SubElement(
            world,
            "geom",
            name="support",
            type="cylinder",
            size=f"{geometry.plate_radius} {plate_z}",
            pos=f"{plate_xy[0]} {plate_xy[1]} {plate_z}",
        )
        if occluded:
            # An opaque crossbar hides one end without touching the capsule.
            ET.SubElement(
                world,
                "geom",
                name="occluder",
                type="box",
                size="0.006 0.025 0.002",
                pos="0.23148 0.02036 0.0295",
                rgba="0.55 0.57 0.60 1",
            )

    model = make_model(
        configure_world=install,
        extra_free_joints=tuple(f"free_{suffix}" for suffix in extra),
    )
    if not (
        math.isclose(model.geom("bottom").size[0], geometry.floor_radius)
        and math.isclose(model.geom("rim0").size[2] * 2, geometry.rim_z)
    ):
        raise ValueError("Camera geometry differs from the simulated cup")
    model.vis.global_.offwidth, model.vis.global_.offheight = 960, 640
    model.vis.headlight.ambient[:] = 0.50
    model.vis.headlight.diffuse[:] = 0.73
    model.vis.headlight.specular[:] = 0.09
    model.vis.map.zfar = 25
    model.site_rgba[:, 3] = 0
    model.geom("table").rgba[:] = [0.91, 0.91, 0.88, 1]
    model.geom("support").rgba[:] = [0.58, 0.23, 0.75, 1]
    model.geom("pill").rgba[:] = [0.42, 0.16, 0.05, 1]
    for suffix in extra:
        model.geom(f"pill_{suffix}").rgba[:] = model.geom("pill").rgba
    # A translucent side lets the lateral views observe a pill at the bottom.
    model.geom_rgba[model.geom_bodyid == model.body("target").id] = [
        0.46,
        0.04,
        0.17,
        0.12,
    ]
    model.geom("bottom").rgba[:] = [0.56, 0.032, 0.20, 1]
    return model


class RenderRig:
    # These synthetic cameras are local to the plant, not published by the server.
    required_cameras = ()
    clock_domain = "mujoco_ns"

    def __init__(self, plant, geometry):
        self.plant = plant
        self.geometry = geometry
        self.model = copy.copy(plant.model)
        self.data = mj.MjData(self.model)
        mj.mj_forward(self.model, self.data)
        self.renderer = mj.Renderer(self.model, 640, 960)
        self.views = {}
        self.calibration = {}
        self.burst = None
        self.next_ns = 0
        self.screening = False
        previous = plant.monitor

        def sample(source, step):
            if previous:
                previous(source, step)
            if self.burst is not None:
                d = source.data
                stamp = round(d.time * 1e9)
                if stamp >= self.next_ns and len(self.burst) < 200:
                    self.burst.append((stamp, d.qpos.copy(), d.mocap_pos[0].copy()))
                    self.next_ns = stamp + 20_000_000

        plant.monitor = sample
        for name, (azimuth, elevation) in VIEWS.items():
            view = mj.MjvCamera()
            view.lookat[:] = [0.275, 0, 0.06]
            view.distance = 0.77
            view.azimuth = azimuth
            view.elevation = elevation
            self.views[name] = view
            self.renderer.update_scene(self.data, camera=view)
            stereo = self.renderer.scene.camera
            eye = stereo[0]
            origin = np.mean([camera.pos for camera in stereo], axis=0)
            focal = float(
                640 * eye.frustum_near / (eye.frustum_top - eye.frustum_bottom)
            )
            self.calibration[name] = Camera(
                960,
                640,
                focal,
                focal,
                480,
                320,
                *(
                    tuple(map(float, a))
                    for a in (
                        origin,
                        np.cross(eye.forward, eye.up),
                        -eye.up,
                        eye.forward,
                    )
                ),
            )

    def expose(self, stamp_ns, qpos, target):
        self.data.qpos[:] = qpos
        self.data.mocap_pos[0] = target
        mj.mj_forward(self.model, self.data)
        images = {}
        for name, view in self.views.items():
            self.renderer.update_scene(self.data, camera=view)
            images[name] = self.renderer.render()
        return Frame(stamp_ns, images)

    def barrier(self, held_ns):
        with self.plant.lock:
            return round(self.plant.data.time * 1e9)

    async def capture(self, after_ns):
        self.advance_screening(after_ns)
        async with asyncio.timeout(3):
            while True:
                with self.plant.lock:
                    d = self.plant.data
                    stamp = round(d.time * 1e9)
                    if stamp > after_ns:
                        snapshot = stamp, d.qpos.copy(), d.mocap_pos[0].copy()
                        break
                self.plant.check()
                await asyncio.sleep(0.005)
        return self.expose(*snapshot)

    async def wrist_closeup(self, after_ns, xy):
        """Render a newer plant exposure from the fixed, moving wrist mount."""
        self.advance_screening(after_ns)
        async with asyncio.timeout(3):
            while True:
                with self.plant.lock:
                    data = self.plant.data
                    stamp = round(data.time * 1e9)
                    if stamp > after_ns:
                        qpos, target = data.qpos.copy(), data.mocap_pos[0].copy()
                        break
                self.plant.check()
                await asyncio.sleep(0.005)
        return self.expose_wrist(stamp, qpos, target, xy)

    def advance_screening(self, after_ns):
        if self.screening:
            with self.plant.lock:
                while round(self.plant.data.time * 1e9) <= after_ns:
                    mj.mj_step(self.plant.model, self.plant.data)

    def expose_wrist(self, stamp, qpos, target, xy):
        """Render the wrist exposure for an explicit plant snapshot."""
        self.data.qpos[:] = qpos
        self.data.mocap_pos[0] = target
        mj.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera="wrist_closeup")
        image = self.renderer.render().copy()
        camera = calibration(self.model, self.data)
        details = metadata(
            camera,
            self.calibration["overhead"],
            xy,
            self.geometry.support_z + self.geometry.radius,
            stamp,
        )
        return stamp, image, details

    def close(self):
        self.renderer.close()

    def begin(self):
        """Buffer exposures without blocking the real-time plant."""
        with self.plant.lock:
            if self.burst is not None:
                raise RuntimeError("A release recording is already active")
            self.burst = []
            self.next_ns = round(self.plant.data.time * 1e9) + 20_000_000

    def finish(self):
        with self.plant.lock:
            snapshots, self.burst = self.burst, None
        if snapshots is None:
            raise RuntimeError("No release recording was started")
        return (self.expose(*snapshot) for snapshot in snapshots)
