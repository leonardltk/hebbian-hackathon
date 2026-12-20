"""Isolated real RUA controller and MuJoCo plant. Only the evaluator reads truth."""

import math
import time
from pathlib import Path

import mujoco as mj
import numpy as np

from ..trials.plant import Conditions
from ..trials.server import simulator
from ..trials.socket_plant import SocketPlant
from ..trials.verify import raw_cycles
from .audit import audit, check_cycles
from .controller import Controller
from .journal import Journal, save
from .loop import Placement
from .motion import Mount
from .render import RenderRig, fixture
from .sensors import TaskGeometry

MOUNT = Mount((0.0, 1.5), 0.17, 0.032, 0.36, (0.75, -0.5, 0.3, 1.0, 0.0))
CASES = (
    "nominal",
    "rotated",
    "moved",
    "lost",
    "miss",
    "interrupted",
    "late_move",
    "stale",
)


class Supported(SocketPlant):
    started = False

    def __init__(self, model, log):
        super().__init__(
            model,
            Conditions(),
            initial_joints=(*MOUNT.observe, MOUNT.release),
            monitor=log.sample,
        )
        self.log = log

    def _apply(self, step):
        if step.powered and self.log.active:
            self.log.samples.append(
                (self.data.time, *step.positions, *self.data.qpos[:5])
            )
        if step.powered and not self.started:
            self.model.opt.gravity[:] = [0, 0, -9.81]
            self.started = True
        super()._apply(step)


class Trial(Journal):
    def __init__(self, path, case):
        super().__init__(path)
        self.case = case
        self.stage = "initial"
        self.truth = []
        self.injection = None
        self.active = False
        self.samples = []

    def event(self, stage, kind, **fields):
        super().event(stage, kind, **fields)
        if kind == "request":
            self.stage = stage
        if kind == "verified":
            self.stage = stage + "_held"
        if kind == "state":
            self.stage = stage + "_observed"

    def sample(self, plant, step):
        if not self.active or not step.powered:
            return
        d = plant.data
        stage = self.stage
        contacts = {
            int(b if a == plant.pill else a)
            for a, b in d.contact.geom
            if plant.pill in (a, b)
        }
        if not self.injection:
            if self.case == "moved" and stage == "transport_0_held":
                d.mocap_pos[0] = [0.345, -0.063, 0]
                self.injection = "cup moved before release"
            elif self.case == "late_move" and stage == "release":
                d.mocap_pos[0] = [0.345, -0.063, 0]
                self.injection = "cup moved after commit"
            elif self.case == "lost" and stage == "transport_0":
                d.qvel[6:9] = [0.0, -1.5, -1.0]
                self.injection = "external impulse during transfer"
            elif (
                self.case == "miss"
                and stage == "release"
                and d.qpos[8] < 0.175
                and not contacts
            ):
                d.qvel[7] -= 0.65
                self.injection = "external lateral impulse after release"
        at_floor = (
            plant.base in contacts
            and math.dist(d.qpos[6:8], d.mocap_pos[0, :2]) + 0.013 < 0.045
        )
        self.truth.append(
            (
                d.time,
                *d.qpos[6:9],
                *d.mocap_pos[0, :2],
                *d.site("gripper_frame").xpos,
                d.qpos[5],
                int(plant.fingers <= contacts),
                int(at_floor and np.linalg.norm(d.qvel[6:9]) < 0.025),
            )
        )

    def verify(self):
        rows = np.asarray(self.truth)
        samples = np.asarray(self.samples)
        np.savez_compressed(self.path / "truth.npz", physics=rows, commands=samples)
        cycles, stats = raw_cycles(self.path / "controller")
        settle = 0
        for row in reversed(rows):
            if not row[-1]:
                break
            settle += 1
        first = check_cycles(samples, cycles)
        evidence = {
            "simulated": True,
            "loading": "free pill on plate",
            "controller_cycles": len(cycles),
            "overruns": stats["overruns"],
            "matched_samples": len(samples),
            "sample_count": len(samples),
            "first_controller_cycle": first,
            "injection": self.injection,
            "both_fingers_ms": int(rows[:, 10].sum()),
            "lifted_between_fingers": bool(
                ((rows[:, 3] > 0.04) & (rows[:, 10] > 0)).any()
            ),
            "settled_ms": settle,
            "contained": settle >= 150,
            "final_pill_m": rows[-1, 1:4].tolist(),
            "final_cup_m": rows[-1, 4:6].tolist(),
        }
        save(self.path / "evaluation.json", evidence)
        return evidence


class InterruptedClient:
    """Simulate an observation fault without interfering with the controller."""

    def __init__(self, client, log):
        self.client = client
        self.log = log

    def __getattr__(self, name):
        return getattr(self.client, name)

    def arm(self, *args, **kwargs):
        arm = self.client.arm(*args, **kwargs)
        log = self.log
        if log.case != "stale":
            return arm

        class Stale:
            name = arm.name

            async def state(self):
                current = await arm.state()
                if log.stage == "lift_observed" and log.injection is None:
                    log.injection = "stale arm sample before carry"
                    stamp = current.sampled_unix_nano.model_copy(
                        update={"root": str(log.hold_ns - 1)}
                    )
                    return current.model_copy(update={"sampled_unix_nano": stamp})
                return current

        return Stale()

    async def start_compiled_job_execution(self, *args, **kwargs):
        handle = await self.client.start_compiled_job_execution(*args, **kwargs)
        if self.log.case == "interrupted" and kwargs.get("purpose", "").endswith(
            " - lift"
        ):
            self.log.injection = "discarded SDK lift completion response"

            class Handle:
                id = handle.id
                status = handle.status

                async def wait(self):
                    await handle.wait()
                    raise ConnectionError("Injected loss of SDK completion response")

            return Handle()
        return handle


async def simulate(output: Path, case: str, adviser=None, memory=None):
    if case not in CASES:
        raise ValueError("Unknown simulation case")
    geo = TaskGeometry()
    log = Trial(output, case)
    xy = (0.22448, 0.02036)
    plate = (0.218, 0.010)
    target = (0.355, 0.078)
    heading = 1.43 if case == "rotated" else 0.23765
    save(
        output / "fixture.json",
        {
            "case": case,
            "cup_m": target,
            "plate_m": plate,
            "pill_xy_m": xy,
            "axis_rad": heading,
            "mass_kg": 0.003,
            "friction": 1.2,
            "initial_support_until_powered": True,
        },
    )
    plant = Supported(fixture(geo, plate), log)
    plant.model.opt.gravity[:] = 0
    rig = RenderRig(plant, geo)
    try:
        async with simulator(plant, output / "controller") as client:
            with plant.lock:
                d = plant.data
                d.qpos[6:9] = [*xy, geo.support_z + geo.radius]
                d.qvel[6:] = 0
                angle = heading - math.pi / 2
                d.qpos[9:] = [math.cos(angle / 2), 0, 0, math.sin(angle / 2)]
                d.mocap_pos[0] = [*target, 0]
                mj.mj_forward(plant.model, d)
                log.active = True
            robot = (
                InterruptedClient(client, log)
                if case in ("interrupted", "stale")
                else client
            )
            controller = Controller(robot, "arm", rig, MOUNT, log)
            app = Placement(controller, adviser=adviser, memory=memory)
            app_start = time.monotonic()
            result = await app.run()
            app_end = time.monotonic()
            with plant.lock:
                log.active = False
    finally:
        rig.close()
    shutdown = time.monotonic()
    evaluation = log.verify()
    report = audit(output)
    report.update(
        startup_s=app_start - log.start,
        application_s=app_end - app_start,
        shutdown_s=shutdown - app_end,
        through_shutdown_s=shutdown - log.start,
    )
    save(output / "audit.json", report)
    return {"case": case, "result": result, "evaluation": evaluation, "audit": report}
