"""Read saved RUA sessions and USB JPEG packets. No camera or client is opened."""

import hashlib
import json
import math
from functools import cached_property
from pathlib import Path

import numpy as np
from hebbian_rua.client.contract.server_api import (
    ArmMode,
    JobCompiled,
    JobGripper,
    JobMove,
    JobRun,
    RobotState,
)

from ..trials.jobs import check_plan, check_result, ready
from ..trials.vision import Unobserved
from .bench_images import BENCH, WRIST, decode, register, support
from .decisions import SimpleDecisions
from .journal import save
from .station import Grasp, Identity, Jaw, Mark, Pose, Rim, Station, same_start


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def unique(rows, key):
    indexed = {r[key]: r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Ambiguous records for {key}")
    return indexed


class Recording:
    """One verified, historical stationary placement. Stage names index evidence."""

    def __init__(self, path: Path):
        self.path = path
        self.digests = {}
        self.session = json.loads(self.read("session.json"))
        self.events = [json.loads(s) for s in self.read("events.jsonl").splitlines()]
        self.observations = unique(
            [e for e in self.events if e["event"] == "observation"], "stage"
        )
        rows = unique(
            [json.loads(s) for s in self.read("jobs.jsonl").splitlines()], "stage"
        )
        self.jobs = {
            stage: JobRun.model_validate(row["job"]) for stage, row in rows.items()
        }
        state = RobotState.model_validate_json(self.read("initial.json"))
        (arm,) = state.arms
        (device,) = [d for d in self.session["devices"] if d["kind"] == "arm"]
        (wrist,) = [d for d in self.session["devices"] if d["kind"] == "camera"]
        if device["name"] != arm.arm or not self.session["recording"]:
            raise ValueError("Missing arm identity or recording")
        self.identity = Identity(
            robot_id=self.session["robot_id"],
            profile=state.robot,
            arm=arm.arm,
            serial=device["adapter_serial"],
            wrist=wrist["name"],
            wrist_id=wrist["camera_id"],
            revision=arm.revision,
        )
        self.usb = {}
        for segment in ("usb-initial", "usb-pick", "usb-drop"):
            frames = json.loads(self.read(f"{segment}/frames.json"))
            previous = -math.inf
            for frame in frames:
                if Path(frame["file"]).name != frame["file"] or not frame[
                    "file"
                ].endswith(".jpg"):
                    raise ValueError("Invalid USB frame path")
                if not frame["host_pts_s"] > previous or not math.isfinite(
                    frame["local_estimated_unix_s"]
                ):
                    raise ValueError("USB sequence has stale frames")
                previous = frame["host_pts_s"]
            if not frames:
                raise ValueError("Missing USB frames")
            self.usb[segment] = frames
        self.audit()

    def read(self, name):
        path = self.path / name
        if not path.resolve().is_relative_to(self.path.resolve()):
            raise ValueError("Recording path escapes its folder")
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if self.digests.setdefault(name, digest) != digest:
            raise ValueError(f"Recording changed while reading {name}")
        return data

    def state(self, name):
        state = RobotState.model_validate_json(self.read(f"{name}.json"))
        (arm,) = state.arms
        row = self.observations[name]
        if (
            state.robot != self.identity.profile
            or arm.arm != self.identity.arm
            or arm.revision != self.identity.revision
            or row["camera"] != self.identity.wrist
            or int(row["sample_ns"]) != int(arm.sampled_unix_nano.root)
            or not arm.tool
            or len(arm.tool.position) != 3
        ):
            raise ValueError(f"Unmatched arm or camera in {name}")
        return arm

    def wrist(self, name):
        return decode(self.read(f"{name}.jpg"), WRIST)

    def external(self, segment, row):
        return decode(self.read(f"{segment}/{row['file']}"), BENCH)

    def nearest(self, stage):
        """Best available local alignment, never a claim of clock synchronization."""
        segment = {
            "initial": "usb-initial",
            "before_close": "usb-pick",
            "after_lift_check": "usb-pick",
            "before_release": "usb-drop",
            "after_release": "usb-drop",
        }[stage]
        t = self.observations[stage]["unix_ns"] * 1e-9
        row = min(self.usb[segment], key=lambda x: abs(x["local_estimated_unix_s"] - t))
        return segment, row, row["local_estimated_unix_s"] - t

    def burst(self):
        start = self.observations["before_release"]["unix_ns"] * 1e-9 - 0.5
        stop = self.observations["after_release"]["unix_ns"] * 1e-9 + 0.5
        return [
            row
            for row in self.usb["usb-drop"]
            if start <= row["local_estimated_unix_s"] <= stop
        ]

    @cached_property
    def endpoints(self):
        # Estimate the linear normalized jaw mapping from the jobs themselves.
        # The full-open endpoint is extrapolated, not a measured gap or force.
        points = []
        for job in self.jobs.values():
            action = job.requested_steps[0].arms[self.identity.arm]
            if isinstance(action, JobGripper):
                angle = job.steps[0][0].record.command.target_angle_radians
                points.append((action.gripper_opening, angle))
        x, y = np.asarray(points).T
        if len(np.unique(x)) < 2:
            raise ValueError("Need distinct observed jaw requests")
        slope, bias = np.polyfit(x, y, 1)
        if slope <= 0 or np.max(np.abs(x * slope + bias - y)) > 1e-8:
            raise ValueError("Jaw calibration was not consistent")
        return float(bias), float(bias + slope)

    def audit(self):
        accepted = unique([e for e in self.events if e["event"] == "accepted"], "stage")
        verified = unique([e for e in self.events if e["event"] == "verified"], "stage")
        plans = unique([e for e in self.events if e["event"] == "compilation"], "stage")
        if set(accepted) != set(self.jobs) or set(verified) != set(self.jobs):
            raise ValueError("Run contains an unresolved job")
        if len({j.id for j in self.jobs.values()}) != len(self.jobs):
            raise ValueError("Run contains a duplicate job")
        previous = 0
        for stage, job in self.jobs.items():
            if not stage.isidentifier():
                raise ValueError("Invalid action label")
            requested = self.action(stage)
            plan = JobCompiled.model_validate(plans[stage]["plan"]).artifact
            check_plan(plan, self.identity.arm, requested)
            rec = check_result(
                job,
                self.identity.arm,
                requested,
                plan.compilation_id,
                jaw_endpoints=self.endpoints,
            )
            completed = int(rec.phase.completion.finished_unix_nano)
            name = "after_" + stage
            held = self.state(name)
            if (
                job.id != accepted[stage]["job_id"]
                or job.id != verified[stage]["job_id"]
                or rec.command_id != verified[stage]["command_id"]
                or not ready(held)
                or held.last_command.command_id != rec.command_id
                or int(rec.accepted_unix_nano) <= previous
                or completed
                >= min(
                    int(held.sampled_unix_nano.root),
                    int(self.observations[name]["frame_ns"]),
                )
            ):
                raise ValueError(f"Unmatched controller evidence for {stage}")
            if isinstance(requested, JobMove) and not SimpleDecisions.pose(
                requested.goal.joints, held.measured_joints
            ):
                raise ValueError(f"Task pose tolerance failed for {stage}")
            previous = completed
        parked = self.state("parked")
        if (
            parked.mode != ArmMode.disabled
            or parked.active_command
            or parked.active_trip
            or parked.fault
        ):
            raise ValueError("No disabled end state")
        release = self.state("before_release")
        if (
            math.dist(
                release.measured_joints, self.state("after_release").measured_joints
            )
            > 0.01
            or self.state("after_lift_check").tool.position[2]
            - self.state("after_close").tool.position[2]
            < 0.02
        ):
            raise ValueError("Missing lift or stationary release evidence")

    def action(self, stage):
        action = self.jobs[stage].requested_steps[0].arms[self.identity.arm]
        if not isinstance(action, (JobMove, JobGripper)) or (
            isinstance(action, JobMove)
            and (
                action.waypoints
                or action.gripper_opening is not None
                or action.goal.kind != "joints"
            )
        ):
            raise ValueError(
                "The recording must contain separate direct arm and jaw jobs"
            )
        return action

    def pose(self, stage):
        action = self.action(stage)
        state = self.state("after_" + stage)
        return Pose(
            q=action.goal.joints,
            speed=action.max_joint_speed,
            held_tool_m=state.tool.position,
            held_q=state.measured_joints,
        )

    def jaw(self, stage):
        action = self.action(stage)
        return Jaw(opening=action.gripper_opening, speed=action.max_joint_speed)

    def grasp(self):
        from .bench_vision import detect_wrist_pill

        def mark(name):
            return Mark.measure(detect_wrist_pill(self.wrist(name)).selected)

        roll = self.pose("align_roll") if "align_roll" in self.jobs else None
        return Grasp(
            centered=mark("after_align_center"),
            aligned=mark("after_open"),
            approached=mark("after_approach"),
            closing=mark("before_close"),
            held=mark("after_close"),
            roll=roll,
            approach=self.pose("approach"),
            lower_grip=self.pose("lower_grip"),
            lift_check=self.pose("lift_check"),
        )


def prepare(paths: list[Path], output: Path):
    from .bench_cup import detect_cup
    from .wrist_rim import detect_wrist_rim

    if not paths:
        raise ValueError("Supply the reviewed placement recordings")
    runs = [Recording(p) for p in paths]
    ref = runs[-1]
    if any(
        run.identity != ref.identity
        or not np.allclose(run.endpoints, ref.endpoints, atol=1e-8, rtol=0)
        for run in runs
    ):
        raise ValueError("References use different arms, cameras or jaw calibrations")
    images = []
    rims = []
    plates = []
    for run in runs:
        for stage in ("initial", "after_lift_check", "before_release", "after_release"):
            segment, row, _ = run.nearest(stage)
            image = run.external(segment, row)
            images.append(image)
            if stage == "after_lift_check":
                plates.append(support(image).center_px)
            if stage == "initial":
                # Acquire without a seed, then require a distinct exposure to
                # support the same rim. A clipped first frame is not a reference.
                frames = run.usb[segment]
                target = None
                for index in sorted({0, len(frames) // 2, len(frames) - 1}):
                    current = detect_cup(run.external(segment, frames[index]), target)
                    if current.status == "localized":
                        if (
                            target
                            and math.dist(current.center_px, target.center_px) <= 6
                        ):
                            target = current
                            break
                        target = current
                else:
                    raise Unobserved(
                        "Cannot register the selected cup in two initial views"
                    )
                rims.append(
                    Rim(
                        center_px=target.center_px,
                        axes_px=target.axes_px,
                        angle_deg=target.angle_deg,
                    )
                )
    if any(
        not rims[0].same_scale(r) or math.dist(r.center_px, rims[0].center_px) > 12
        for r in rims
    ):
        raise ValueError("The demonstrations do not share one cup station")
    state = ref.state("confirmed_start")
    views = [detect_wrist_rim(r.wrist("after_restore")) for r in runs]
    if any(
        v.status != "observed" or math.dist(v.center, views[-1].center) > 6
        for v in views
    ):
        raise Unobserved("Could not register the wrist survey view")
    station = Station(
        identity=ref.identity,
        rest=state.measured_joints,
        rest_opening=state.gripper_opening,
        endpoints_rad=ref.endpoints,
        locate=ref.pose("locate"),
        align_center=ref.pose("align_center"),
        open=ref.jaw("open"),
        close=ref.jaw("close"),
        release=ref.jaw("release"),
        carry_clear=ref.pose("carry_clear" if "carry_clear" in ref.jobs else "carry"),
        transfer_center=ref.pose("transfer_center"),
        withdraw_confirm=ref.pose("withdraw_confirm"),
        return_clear=ref.pose("return_clear"),
        return_hover=ref.pose("return_hover"),
        restore_speed=ref.jaw("restore").speed,
        grasps=tuple(r.grasp() for r in runs),
        rim=rims[-1],
        wrist_rim_px=views[-1].center,
        wrist_radius_px=views[-1].radius_px,
        plate_px=tuple(np.mean(plates, axis=0)),
        registration=register(images),
        sources=tuple(r.session["id"] for r in runs),
    )
    for run in runs:
        if not same_start(station, run.state("confirmed_start")) or any(
            not SimpleDecisions.pose(run.pose(label).q, getattr(station, label).q)
            for label in ("align_center", "transfer_center", "withdraw_confirm")
        ):
            raise ValueError("References used different viewing or release poses")
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    save(output / "station.json", station.model_dump())
    report = {
        "station_key": station.key,
        "registration_points": len(station.registration),
        "reviewed_runs": len(runs),
        "observed_jobs": sum(len(r.jobs) for r in runs),
        "wrist_axes_deg": [g.centered.axis_deg for g in station.grasps],
        "reference_rim_px": station.rim.center_px,
        "jaw_calibration": "Normalized request to admitted angle. Endpoints extrapolated.",
        "metric_camera_calibration": False,
        "scope": "Local station and demonstrated grasp orientations. No live check, force calibration or world object coordinates.",
        "recordings": [
            {"source": r.path.name, "session": r.session["id"], "sha256": r.digests}
            for r in runs
        ],
    }
    save(output / "references.json", report)
    return {k: v for k, v in report.items() if k != "recordings"}
