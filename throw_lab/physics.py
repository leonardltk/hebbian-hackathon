"""Standalone SO-101 MuJoCo plant. The capsule is a free body throughout."""

import hashlib
import tomllib
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from hebbian_rua.simulator import SimStep

ROOT = Path(__file__).resolve().parents[1]
ROBOT = ROOT.parent / "rua/robots/so101"
XML = ROOT / ".local/robot-soft-gripper-camera.xml"
XML_SHA = "4500da674bca265a2f54ac33a7e5efde90c1f52d90a78ee91ecd7f0f3035762b"
CUP_RADIUS = 0.045
SIDES = 24
RIM = 0.08
BASE = 0.004
RADIUS = 0.008
SEGMENT = 0.005
START = (0.8, 0.25, -0.85, 1.48, 0, 0.08)
PRELOAD = 0.25
CONTROL = (
    1
    / tomllib.loads((ROBOT / "profiles/so101-common.toml").read_text())["control"][
        "frequency_hertz"
    ]
)


def arm_xml():
    """Resolve RUA's soft-gripper assembly against either asset layout."""
    pin = tomllib.loads((ROBOT / "assets.toml").read_text())
    folder = (
        ROBOT / "model" if (ROBOT / "model/robot-assemblies.toml").exists() else ROBOT
    )
    assembly = tomllib.loads((folder / "robot-assemblies.toml").read_text())
    name = assembly["variants"]["soft-gripper-camera"]["mjcf"]
    cached = (
        ROOT.parent
        / "rua/.cache/so101-mujoco-model"
        / pin["revision"]
        / pin["asset_directory"]
        / name
    )
    path = cached if cached.is_file() else XML
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. See the simulation setup in the README."
        )
    if hashlib.sha256(path.read_bytes()).hexdigest() != XML_SHA:
        raise ValueError("Unexpected SO-101 MJCF. Check the revision in the README.")
    root = ET.parse(path).getroot()
    for mesh in root.findall("asset/mesh"):
        file = mesh.attrib["file"]
        if (
            hashlib.sha256((folder / file).read_bytes()).hexdigest()
            != pin["files"][file]
        ):
            raise ValueError(f"Mesh differs from the RUA pin: {file}")
    root.find("compiler").set("meshdir", str(folder))
    return root


def make_model(step=0.001, *, configure_world=None, extra_free_joints=()):
    root = arm_xml()
    root.find("option").set("timestep", str(step))
    world = root.find("worldbody")
    ET.SubElement(world, "geom", name="table", type="plane", size="1 1 0.1")
    cup = ET.SubElement(world, "body", name="target", mocap="true")
    # A solid cylinder would plug the opening. Use a base and tangent wall panels.
    ET.SubElement(
        cup,
        "geom",
        name="bottom",
        type="cylinder",
        size=f"{CUP_RADIUS + 0.003} {BASE / 2}",
        pos=f"0 0 {BASE / 2}",
    )
    mid = CUP_RADIUS + 0.0015
    width = (CUP_RADIUS + 0.003) * np.tan(np.pi / SIDES)
    for i in range(SIDES):
        angle = 2 * np.pi * i / SIDES
        ET.SubElement(
            cup,
            "geom",
            name=f"rim{i}",
            type="box",
            size=f".0015 {width} {RIM / 2}",
            euler=f"0 0 {angle}",
            pos=f"{mid * np.cos(angle)} {mid * np.sin(angle)} {RIM / 2}",
        )
    prop = ET.SubElement(world, "body", name="prop")
    ET.SubElement(prop, "freejoint", name="free")
    ET.SubElement(
        prop,
        "geom",
        name="pill",
        type="capsule",
        size=f"{RADIUS} {SEGMENT}",
        mass=".003",
        friction="1.2 .002 .00015",
        condim="6",
        solref=".005 1",
        priority="1",
        quat="1 1 0 0",
    )
    if configure_world is not None:
        configure_world(world)
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    config = tomllib.loads((ROBOT / "profiles/so101-common.toml").read_text())
    m.actuator("gripper").forcerange[:] *= config["gripper"]["force_fraction"]
    if tuple(m.joint(i).name for i in range(m.njnt)) != (
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
        "gripper",
        "free",
        *extra_free_joints,
    ):
        raise ValueError("Unexpected SO-101 joint layout")
    return m


@dataclass(frozen=True)
class Action:
    speed: float
    opening: float


@dataclass(frozen=True)
class Trial:
    speed: float
    opening: float
    release: float
    velocity: float
    crossing: tuple[float, float]
    final: tuple[float, float, float]
    hit: bool
    frames: list


def initial_state(m, target):
    d = mj.MjData(m)
    d.mocap_pos[0] = (*target, 0)
    d.qpos[:6] = START
    d.ctrl[:] = START
    d.ctrl[5] = 0
    mj.mj_forward(m, d)
    # Start preloaded, then let gravity, grip force and friction settle the grasp.
    tool = d.site("gripper_frame")
    d.qpos[6:9] = tool.xpos + tool.xmat.reshape(3, 3) @ [-0.003, 0, -0.009]
    mj.mju_mat2Quat(d.qpos[9:], tool.xmat)
    mj.mj_step(m, d, nstep=round(PRELOAD / m.opt.timestep))
    return d


def throw(m, target, action, noise=(0.0, 0.0), record=False):
    d = initial_state(m, target)
    dt = m.opt.timestep
    delay = float(m.numeric("command_delay_seconds").data[0])
    speed = action.speed * (1 + noise[0])
    opening = action.opening + noise[1]
    pill = m.geom("pill").id
    fingers = {
        i
        for i, mesh in enumerate(m.geom_dataid)
        if mesh >= 0 and m.mesh(mesh).name in ("fixed_finger", "moving_finger")
    }
    bottom = m.geom("bottom").id

    def contacts():
        return {int(b if a == pill else a) for a, b in d.contact.geom if pill in (a, b)}

    if not fingers <= contacts() or len(fingers) != 2:
        raise RuntimeError("Capsule did not settle between the fingers")
    release = crossing = None
    dwell = 0
    frames = []
    # Local RUA plant steps. The jaw and arm share the fitted bus delay,
    # with an independent simulated jitter on delivery of the jaw command.
    period = round(CONTROL / dt)
    lag = round(delay / dt)
    jaw_lag = round((delay + noise[1]) / dt)
    commands = {}
    for i in range(round((action.opening + 1.05) / dt)):
        t = i * dt
        if i % period == 0:
            swing = i * dt
            command = SimStep(
                powered=True,
                seconds=CONTROL,
                positions=[START[0] - min(1.6, speed * swing), *START[1:5]],
                gripper_angle=1.0 if swing >= action.opening - 1e-9 else 0.0,
            )
            commands[i] = command
        if i - lag in commands:
            d.ctrl[:5] = commands[i - lag].positions
        if i - jaw_lag in commands:
            d.ctrl[5] = commands[i - jaw_lag].gripper_angle
        mj.mj_step(m, d)
        # Poses and contacts reflect the beginning of this integration step.
        if record and i % round(0.01 / dt) == 0:
            frames.append(
                np.column_stack((d.xpos[1:], d.xquat[1:])).round(6).ravel().tolist()
            )
        pos = d.xpos[-1]
        if t < opening + delay - 0.01:
            continue
        touching = contacts()
        if fingers & touching:
            release = t + dt
            velocity = float(np.linalg.norm(d.qvel[6:9]))
        if crossing is None and pos[2] <= RIM + RADIUS + SEGMENT:
            crossing = tuple(map(float, pos[:2]))
        if bottom in touching and np.linalg.norm(d.qvel[6:9]) < 0.025:
            # Containment uses both endpoints of the capsule, including their radii.
            axis = d.geom_xmat[pill].reshape(3, 3)[:, 2] * SEGMENT
            r = pos[:2] - target
            inside = (
                max(np.linalg.norm(r + axis[:2]), np.linalg.norm(r - axis[:2])) + RADIUS
                <= CUP_RADIUS + 0.001
                and pos[2] + abs(axis[2]) + RADIUS < RIM
            )
            dwell = dwell + 1 if inside else 0
        else:
            dwell = 0
    if (
        release is None
        or crossing is None
        or release < opening + delay
        or not np.isfinite(d.qpos).all()
    ):
        raise RuntimeError("Invalid grasp, release or flight")
    return Trial(
        action.speed,
        action.opening,
        release,
        velocity,
        crossing,
        tuple(map(float, pos)),
        dwell * dt >= 0.15,
        frames,
    )
