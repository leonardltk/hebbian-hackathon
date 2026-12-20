"""Run MuJoCo under RUA's simulator protocol, with no local trajectory generator."""

import asyncio
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

import mujoco as mj
import numpy as np
from hebbian_rua.simulator import PlantConnection, PlantDisconnected, SimState

from .plant import Flight, Plant, Variation


class SocketPlant(Plant):
    """Keep a single arm state through approach, loading, swing and recovery."""

    def __init__(
        self, template, conditions, *, record=False, initial_joints=None, monitor=None
    ):
        super().__init__(template, conditions)
        m = self.model
        self.data = mj.MjData(m)
        self.record = record
        self.initial_joints = initial_joints
        self.monitor = monitor
        self.bias = np.array([conditions.pan_bias, 0, 0, conditions.wrist_bias, 0])
        self.gains = m.actuator_gainprm.copy()
        self.biases = m.actuator_biasprm.copy()
        self.pending_arm = deque()
        self.pending_jaw = deque()
        self.latest = None
        self.lock = Lock()
        self.worker = None
        self.variation = Variation()
        self.load_pending = False
        self.tracker = None

    def start(self, directory):
        config = json.loads((directory / "arm.json").read_text())
        specification = config["simulation_model"]
        m, d = self.model, self.data
        self.names = [m.joint(i).name for i in range(6)]
        if not specification or config["driven_joints"] != self.names:
            raise RuntimeError(
                "Simulator joint order or driver differs from the MuJoCo plant"
            )
        self.slopes = np.asarray(config["reported_load_percent_per_radian_of_lead"])
        if (
            self.slopes.shape != (5,)
            or specification["effort_unit"] != "percent_of_rated_load"
        ):
            raise RuntimeError("Unsupported simulator effort configuration")
        limits = np.array([config["lower_limits"], config["upper_limits"]]).T
        m.jnt_range[:5] = limits
        m.actuator_ctrlrange[:5] = limits
        d.qpos[:5] = np.clip(
            specification["initial_joint_positions_radians"], *limits.T
        )
        if self.initial_joints is not None:
            q = np.asarray(self.initial_joints)
            if (
                q.shape != (6,)
                or not np.isfinite(q).all()
                or np.any(q < m.jnt_range[:6, 0])
                or np.any(q > m.jnt_range[:6, 1])
            ):
                raise ValueError(
                    "Initial simulator pose outside resolved SO-101 limits"
                )
            d.qpos[:6] = q
        d.qpos[6:9] = [1, 1, 0.013]
        d.mocap_pos[0] = [0.36, -0.04, 0]
        # Let the unpowered model come to rest before reporting the first sample.
        self._unpower()
        mj.mj_step(m, d, nstep=round(1.5 / self.dt))
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mujoco")
        self.worker = self.executor.submit(self._serve, directory)

    def _unpower(self):
        self.pending_arm.clear()
        self.pending_jaw.clear()
        self.latest = None
        self.model.actuator_gainprm[:] = 0
        self.model.actuator_biasprm[:] = 0

    def _state(self):
        d = self.data
        angles = d.qpos[:5] - self.bias
        lead = np.zeros(5) if self.latest is None else np.abs(self.latest - angles)
        load = np.minimum(self.slopes * lead, 100)
        return SimState(
            positions=angles.tolist(),
            velocities=d.qvel[:5].tolist(),
            efforts=load.tolist(),
            gripper_angle=float(d.qpos[5]),
        )

    def _serve(self, directory):
        try:
            with PlantConnection.connect(
                directory, "arm", timeout_seconds=10
            ) as connection:
                connection.send_hello(self.names, self._state())
                while True:
                    step = connection.read_step()
                    with self.lock:
                        self._apply(step)
                        state = self._state()
                    connection.send_state(state)
        except (PlantDisconnected, BrokenPipeError, ConnectionResetError):
            return

    def check(self):
        if self.worker and self.worker.done():
            self.worker.result()
            raise RuntimeError("RUA disconnected from the MuJoCo plant")

    def join(self):
        if self.worker:
            self.executor.shutdown()
            self.worker.result()

    def _apply(self, step):
        m, d = self.model, self.data
        if step.powered:
            self.latest = np.asarray(step.positions)
            self.pending_arm.append((d.time + self.delay, self.latest + self.bias))
            jaw_delay = self.delay + self.conditions.jaw_delay + self.variation.lag
            if jaw_delay < 0:
                raise ValueError("Negative simulated bus delay")
            self.pending_jaw.append((d.time + jaw_delay, step.gripper_angle))
        else:
            self._unpower()
        if self.tracker:
            self.tracker.command(step)
        for _ in range(max(1, round(step.seconds / self.dt))):
            while self.pending_arm and self.pending_arm[0][0] <= d.time + 1e-9:
                _, d.ctrl[:5] = self.pending_arm.popleft()
                m.actuator_gainprm[:5] = self.gains[:5]
                m.actuator_biasprm[:5] = self.biases[:5]
            while self.pending_jaw and self.pending_jaw[0][0] <= d.time + 1e-9:
                _, angle = self.pending_jaw.popleft()
                d.ctrl[5] = d.qpos[5] if angle is None else angle
                m.actuator_gainprm[5] = self.gains[5]
                m.actuator_biasprm[5] = self.biases[5]
            if self.load_pending and d.ctrl[5] < 0.04 and d.qpos[5] <= 0.076:
                self._insert()
            mj.mj_step(m, d)
            if self.monitor:
                self.monitor(self, step)
            if self.tracker:
                self.tracker.step()
        if not np.isfinite(d.qpos).all():
            raise RuntimeError("Non-finite MuJoCo pose")

    def _insert(self):
        d = self.data
        tool = d.site("gripper_frame")
        offset = [-0.003 + self.variation.grip_x, 0, -0.009 + self.variation.grip_z]
        d.qpos[6:9] = tool.xpos + tool.xmat.reshape(3, 3) @ offset
        mj.mju_mat2Quat(d.qpos[9:], tool.xmat)
        d.qvel[6:] = 0
        mj.mj_forward(self.model, d)
        self.load_pending = False

    def reset_prop(self, target, variation):
        """Clear the previous capsule while the simulated arm holds its pose."""
        with self.lock:
            d = self.data
            d.mocap_pos[0] = (*target, 0)
            d.qpos[6:] = [1, 1, 0.013, 1, 0, 0, 0]
            d.qvel[6:] = 0
            self.variation = variation
            self.load_pending = False
            mj.mj_forward(self.model, d)

    def load(self):
        with self.lock:
            if self.data.qpos[5] < 0.08:
                raise RuntimeError("Gripper did not open for loading")
            self.load_pending = True

    def confirm_and_track(self, target, swing):
        with self.lock:
            contacts = {
                int(b if a == self.pill else a)
                for a, b in self.data.contact.geom
                if self.pill in (a, b)
            }
            if self.load_pending or not self.fingers <= contacts:
                return False
            self.tracker = ControllerFlight(self, self.data, target, swing)
            return True

    async def end_swing(self):
        async with asyncio.timeout(5):
            while True:
                self.check()
                with self.lock:
                    flight = self.tracker
                    if (
                        flight.final is not None
                        or flight.failure
                        or (flight.crossing is None and flight.time >= 5)
                    ):
                        self.tracker = None
                        return flight.result(), flight.samples
                await asyncio.sleep(0.02)

    def failed_grasp(self, target):
        with self.lock:
            self.load_pending = False
            return Flight(self, self.data, target, self.record).result("failed_grasp")


class ControllerFlight(Flight):
    """Store what the controller sent and what the plant measured before delivery."""

    def __init__(self, plant, data, target, swing):
        super().__init__(plant, data, target, plant.record)
        self.swing = swing
        self.samples = []
        self.jaw_delay = plant.delay + plant.conditions.jaw_delay + plant.variation.lag

    def command(self, step):
        if not step.powered:
            self.failure = "unpowered"
            return
        p, d = self.plant, self.data
        measured = d.qpos[:5] - p.bias
        error = np.abs(p.latest - measured)
        self.sample(error, np.minimum(p.slopes * error, 100))
        crossed = self.swing is not None and step.positions[0] <= self.swing.pan + 1e-9
        opening = (
            self.swing is None
            and self.samples
            and step.gripper_angle > self.samples[-1][6] + 1e-7
        )
        if self.waypoint is None and (crossed or opening):
            self.waypoint = self.time
        self.samples.append(
            [
                self.time,
                *step.positions,
                step.gripper_angle,
                *measured.tolist(),
                float(d.qpos[5]),
                *d.qpos[6:9].tolist(),
            ]
        )
