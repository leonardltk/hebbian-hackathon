"""Isolated real RUA controller and MuJoCo plant. Only the evaluator reads truth."""

import math
import time
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from ..trials.plant import Conditions
from ..trials.server import simulator
from ..trials.socket_plant import SocketPlant
from ..trials.verify import lines, raw_cycles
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
    "multiple",
    "during_inference",
    "distractors",
    "occluded",
    "clustered",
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
        self.other_truth = []
        self.third_truth = []
        self.support_truth = []
        self.other_rest_truth = []
        self.selected = 0
        self.selection_matches_initial = False
        self.inference_started = None
        self.inference_finished = None
        self.injection_elapsed = None
        self.injection_sim_s = None
        self.plant = None
        self.initial_xy = (
            (0.22448, 0.02036),
            (0.130, -0.015) if case == "distractors" else (0.211, -0.006),
        )
        if case == "clustered":
            self.initial_xy = (self.initial_xy[0], (0.180, -0.022), (0.257, -0.022))
        self.pill_count = (
            len(self.initial_xy)
            if case in ("multiple", "distractors", "clustered")
            else 1
        )
        self.plate_radius = 0.065 if case == "clustered" else 0.032

    def event(self, stage, kind, **fields):
        super().event(stage, kind, **fields)
        if kind == "inference_start" and fields.get("task") == "pick_and_verify":
            self.inference_started = time.monotonic() - self.start
            if self.case == "during_inference":
                with self.plant.lock:
                    self.injection_sim_s = self.plant.data.time + 0.060
                if fields.get("local"):
                    # The plant has its own thread. This is a local observation gap.
                    time.sleep(0.120)
        if kind == "inference_end" and fields.get("task") == "pick_and_verify":
            self.inference_finished = time.monotonic() - self.start
        if kind == "selection":
            xy = fields["xy_m"]
            self.selected = min(
                range(self.pill_count),
                key=lambda i: math.dist(xy, self.initial_xy[i]),
            )
            self.selection_matches_initial = (
                math.dist(xy, self.initial_xy[self.selected]) < 0.005
            )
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
            if (
                self.case == "during_inference"
                and self.injection_sim_s is not None
                and d.time >= self.injection_sim_s
            ):
                before = d.qpos[6:9].copy()
                d.qpos[7] -= 0.018
                d.qvel[6:12] = 0
                mj.mj_forward(plant.model, d)
                self.injection = "pill shifted during pick selection"
                self.injection_elapsed = time.monotonic() - self.start
                super().event(
                    "locate",
                    "disturbance",
                    before_m=before.tolist(),
                    after_m=d.qpos[6:9].tolist(),
                    simulation_s=d.time,
                )
            elif self.case == "moved" and stage == "transport_0_held":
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
        all_contacts = [contacts]
        for i in range(1, self.pill_count):
            offset, velocity = 6 + 7 * i, 6 + 6 * i
            other = plant.model.geom(("pill", "pill_other", "pill_third")[i]).id
            other_contacts = {
                int(b if a == other else a)
                for a, b in d.contact.geom
                if other in (a, b)
            }
            all_contacts.append(other_contacts)
            floor = (
                plant.base in other_contacts
                and math.dist(d.qpos[offset : offset + 2], d.mocap_pos[0, :2]) + 0.013
                < 0.045
            )
            (self.other_truth if i == 1 else self.third_truth).append(
                (
                    d.time,
                    *d.qpos[offset : offset + 3],
                    *d.mocap_pos[0, :2],
                    *d.site("gripper_frame").xpos,
                    d.qpos[5],
                    int(plant.fingers <= other_contacts),
                    int(
                        floor
                        and np.linalg.norm(d.qvel[velocity : velocity + 3]) < 0.025
                    ),
                )
            )
            self.other_rest_truth.append(
                int(
                    plant.model.geom("table").id in other_contacts
                    and np.linalg.norm(d.qvel[velocity : velocity + 3]) < 0.025
                )
            )
        if self.pill_count > 1:
            support = plant.model.geom("support").id
            self.support_truth.append(
                tuple(
                    int(
                        support in cs
                        and math.dist(d.qpos[offset : offset + 2], (0.218, 0.010))
                        + 0.013
                        < self.plate_radius
                        and np.linalg.norm(d.qvel[vel : vel + 3]) < 0.025
                    )
                    for i, cs in enumerate(all_contacts)
                    for offset, vel in ((6 + 7 * i, 6 + 6 * i),)
                )
            )

    def verify(self):
        all_pills = np.asarray(
            [self.truth, self.other_truth, self.third_truth][: self.pill_count]
        )
        rows = all_pills[self.selected]
        samples = np.asarray(self.samples)
        supports = np.asarray(self.support_truth)
        np.savez_compressed(
            self.path / "truth.npz",
            physics=rows,
            commands=samples,
            pills=all_pills,
            support=supports,
            distractor_rest=np.asarray(self.other_rest_truth),
        )
        cycles, stats = raw_cycles(self.path / "controller")
        settle = 0
        for row in reversed(rows):
            if not row[-1]:
                break
            settle += 1
        first = check_cycles(samples, cycles)
        evidence = {
            "simulated": True,
            "loading": "empty arm"
            if self.case == "empty_arm"
            else "free pill on plate",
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
        case_data = {}
        if self.case == "clustered":
            scored = []
            for i, pill in enumerate(all_pills):
                scored.append(
                    {
                        "name": ("pill", "pill_other", "pill_third")[i],
                        "selected": i == self.selected,
                        "initial_xy_m": self.initial_xy[i],
                        "final_m": pill[-1, 1:4].tolist(),
                        "contained": bool(len(pill) >= 150 and pill[-150:, 11].all()),
                        "on_support": bool(
                            len(supports) >= 150 and supports[-150:, i].all()
                        ),
                        "lifted": bool(((pill[:, 3] > 0.04) & (pill[:, 10] > 0)).any()),
                    }
                )
            others = [pill for pill in scored if not pill["selected"]]
            case_data = {
                "selected_pill": scored[self.selected]["name"],
                "selection_matches_initial": self.selection_matches_initial,
                "selected_contained": settle >= 150,
                "unselected_on_support": all(pill["on_support"] for pill in others),
                "unselected_lifted": any(pill["lifted"] for pill in others),
                "unselected_contained": any(pill["contained"] for pill in others),
                "pills": scored,
            }
        elif self.case in ("multiple", "distractors"):
            other = all_pills[1 - self.selected]
            case_data = {
                "selected_pill": ("pill", "pill_other")[self.selected],
                "selection_matches_initial": self.selection_matches_initial,
                "selected_contained": settle >= 150,
                "unselected_contained": bool(
                    len(other) >= 150 and other[-150:, 11].all()
                ),
                "unselected_on_support": bool(
                    len(supports) >= 150 and supports[-150:, 1 - self.selected].all()
                ),
                "unselected_lifted": bool(
                    ((other[:, 3] > 0.04) & (other[:, 10] > 0)).any()
                ),
                "initial_pills_m": self.initial_xy,
                "final_unselected_m": other[-1, 1:4].tolist(),
            }
            if self.case == "distractors":
                case_data.update(
                    distractor_initial_m=[*self.initial_xy[1], 0.0065],
                    distractor_final_m=other[-1, 1:4].tolist(),
                    distractor_on_table=bool(
                        len(self.other_rest_truth) >= 150
                        and all(self.other_rest_truth[-150:])
                    ),
                    distractor_displacement_m=math.dist(
                        other[-1, 1:3], self.initial_xy[1]
                    ),
                )
        elif self.case == "occluded":
            events = list(lines(self.path / "events.jsonl"))
            case_data = {
                "occluder": "opaque physical crossbar over capsule end",
                "motion_submissions": sum(e["event"] == "submission" for e in events),
                "model_calls": len(self.models),
                "pill_displacement_m": math.dist(rows[-1, 1:3], self.initial_xy[0]),
            }
        elif self.case == "during_inference":
            events = list(lines(self.path / "events.jsonl"))
            after = [
                e
                for e in events
                if self.injection_elapsed is not None
                and e["elapsed_s"] >= self.injection_elapsed
            ]
            case_data = {
                "injected": self.injection is not None,
                "injected_during_selection": bool(
                    self.inference_started is not None
                    and self.inference_finished is not None
                    and self.injection_elapsed is not None
                    and self.inference_started
                    < self.injection_elapsed
                    < self.inference_finished
                ),
                "motion_submissions_after_injection": sum(
                    e["event"] == "submission" for e in after
                ),
                "confirmation_after_injection": any(
                    e["event"] == "capture" and e["stage"] == "locate_confirm"
                    for e in after
                ),
                "inference_kind": "local_observation_gap"
                if not self.models
                else "model",
            }
        evidence["case_data"] = case_data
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


async def simulate(
    output: Path, case: str, adviser=None, memory=None, *, driver=None, grasp_only=False
):
    if case not in CASES:
        raise ValueError("Unknown simulation case")
    geo = TaskGeometry(plate_radius=0.065) if case == "clustered" else TaskGeometry()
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
            "pills_xy_m": log.initial_xy
            if case in ("multiple", "distractors", "clustered")
            else (xy,),
            "axis_rad": heading,
            "mass_kg": 0.003,
            "friction": 1.2,
            "initial_support_until_powered": True,
            "distractor_support_z_m": 0.0 if case == "distractors" else None,
            "distractor_initial_z_m": geo.radius if case == "distractors" else None,
            "occluder": {
                "center_m": [0.23148, 0.02036, 0.0295],
                "half_size_m": [0.006, 0.025, 0.002],
                "opaque": True,
            }
            if case == "occluded"
            else None,
        },
    )
    plant = Supported(
        fixture(
            geo,
            plate,
            multiple=case == "multiple",
            distractors=case == "distractors",
            occluded=case == "occluded",
            clustered=case == "clustered",
        ),
        log,
    )
    log.plant = plant
    plant.model.opt.gravity[:] = 0
    rig = RenderRig(plant, geo)
    try:
        async with simulator(plant, output / "controller") as client:
            with plant.lock:
                d = plant.data
                d.qpos[6:9] = [*xy, geo.support_z + geo.radius]
                d.qvel[6:] = 0
                angle = heading - math.pi / 2
                d.qpos[9:13] = [math.cos(angle / 2), 0, 0, math.sin(angle / 2)]
                for i in range(1, log.pill_count):
                    other_z = geo.radius + (
                        0 if case == "distractors" else geo.support_z
                    )
                    offset = 6 + 7 * i
                    d.qpos[offset : offset + 3] = [*log.initial_xy[i], other_z]
                    d.qpos[offset + 3 : offset + 7] = d.qpos[9:13]
                d.mocap_pos[0] = [*target, 0]
                mj.mj_forward(plant.model, d)
                log.active = True
            robot = (
                InterruptedClient(client, log)
                if case in ("interrupted", "stale")
                else client
            )
            controller = Controller(robot, "arm", rig, MOUNT, log)
            app = Placement(
                controller,
                adviser=adviser,
                memory=memory,
                driver=driver,
                grasp_only=grasp_only,
            )
            app_start = time.monotonic()
            result = await app.run()
            app_end = time.monotonic()
            with plant.lock:
                log.active = False
    finally:
        rig.close()
    shutdown = time.monotonic()
    timing = {
        "startup_s": app_start - log.start,
        "application_s": app_end - app_start,
        "shutdown_s": shutdown - app_end,
        "through_shutdown_s": shutdown - log.start,
    }
    save(output / "timing.json", timing)
    evaluation = log.verify()
    report = audit(output)
    report.update(timing)
    save(output / "audit.json", report)
    return {"case": case, "result": result, "evaluation": evaluation, "audit": report}


@contextmanager
def stationary_scene(case="nominal"):
    """Yield matched camera exposures without a server or application execution."""
    if case not in CASES:
        raise ValueError("Unknown simulation case")
    geo = TaskGeometry(plate_radius=0.065) if case == "clustered" else TaskGeometry()
    model = fixture(
        geo,
        (0.218, 0.010),
        multiple=case == "multiple",
        distractors=case == "distractors",
        occluded=case == "occluded",
        clustered=case == "clustered",
    )
    data = mj.MjData(model)
    data.qpos[:6] = (*MOUNT.observe, MOUNT.release)
    data.ctrl[:] = data.qpos[:6]
    positions = [(0.22448, 0.02036)]
    if case == "multiple":
        positions.append((0.211, -0.006))
    elif case == "distractors":
        positions.append((0.130, -0.015))
    elif case == "clustered":
        positions.extend(((0.180, -0.022), (0.257, -0.022)))
    heading = 1.43 if case == "rotated" else 0.23765
    angle = heading - math.pi / 2
    for i, xy in enumerate(positions):
        offset = 6 + 7 * i
        z = geo.radius + (0 if case == "distractors" and i else geo.support_z)
        data.qpos[offset : offset + 3] = (*xy, z)
        data.qpos[offset + 3 : offset + 7] = [
            math.cos(angle / 2),
            0,
            0,
            math.sin(angle / 2),
        ]
    data.mocap_pos[0] = [0.355, 0.078, 0]
    mj.mj_forward(model, data)
    plant = SimpleNamespace(
        model=model, data=data, monitor=None, lock=Lock(), check=lambda: None
    )
    rig = RenderRig(plant, geo)
    try:
        model.opt.gravity[:] = 0
        rig.screening = True
        stamp = 1
        frame = rig.expose(stamp, data.qpos.copy(), data.mocap_pos[0].copy())
        _, _image, details = rig.expose_wrist(
            stamp, data.qpos.copy(), data.mocap_pos[0].copy(), positions[0]
        )
        yield (
            rig,
            frame,
            {
                "case": case,
                "pills_xy_m": positions,
                "geometry": vars(geo),
                "initial_wrist": details,
            },
        )
    finally:
        rig.close()
