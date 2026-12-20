"""Observe, decide, act and verify one stationary pick-and-drop."""

import hashlib
import json
import math
from contextlib import contextmanager
from dataclasses import asdict, replace

import numpy as np

from ..trials.vision import Unobserved
from .adviser import AstraAdviser
from .controller import Controller
from .decisions import Correction, Outcome, Sample, SimpleDecisions
from .journal import save
from .motion import move
from .perception import PartialView, Perception
from .task_tools import TaskTools


def clearances(geometry, views):
    """Conservative capsule clearance, in metres, from image measurements."""
    return [
        min(
            [geometry.plate_radius - math.dist(v.xy, v.plate_xy) - geometry.half_length]
            + [
                math.dist(v.xy, other.xy) - 2 * geometry.half_length
                for other in views
                if other is not v
            ]
        )
        for v in views
    ]


def calibration(rig, mount, arm_name):
    data = {
        "arm": arm_name,
        "clock": rig.clock_domain,
        "geometry": asdict(rig.geometry),
        "mount": asdict(mount),
        "cameras": {name: asdict(cam) for name, cam in rig.calibration.items()},
        "required_cameras": rig.required_cameras,
        "calibration_id": getattr(rig, "calibration_id", None),
        "camera_skew_ns": getattr(rig, "max_skew_ns", 0),
    }
    key = hashlib.sha256(
        json.dumps(data, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    return key, data


class DecisionLoop:
    """Session-independent checks, optional advice and verified job recovery."""

    def __init__(self, controller, adviser=None):
        self.ctrl = controller
        self.log = controller.log
        self.adviser = adviser
        self.review_stopped = False

    def require(self, check, condition, **measurements):
        self.log.event(
            self.ctrl.stage,
            "decision",
            check=check,
            passed=bool(condition),
            **measurements,
        )
        if not condition:
            raise Unobserved(f"Check failed - {check}")

    async def review(self, reason, context, frame):
        if not self.adviser:
            return None
        with self.log.timed(self.ctrl.stage, "inference"):
            advice = await self.adviser.review(reason, context, frame.images)
        self.review_stopped = advice.decision == "stop"
        self.log.event(
            self.ctrl.stage,
            "advice",
            reason=reason,
            actual_model=advice.actual_model,
            response_id=advice.response_id,
            decision=advice.decision,
            axis_deg=advice.axis_deg,
            candidate_index=advice.candidate_index,
        )
        return advice

    async def step(self, name, action):
        frame = await self.ctrl.act(name, action)
        if self.ctrl.reconcile:
            advice = await self.review(
                "Review a recovered job. Confirm if a new observation is appropriate.",
                {"stage": name, "job": "completed", "held": True},
                frame,
            )
            if advice and advice.decision == "stop":
                raise Unobserved("Recovery review requested a stop")
            frame = await self.ctrl.observe(name + "_reobserved")
            self.ctrl.reconcile = False
            self.log.event(
                name, "reconciled", stamp_ns=frame.stamp_ns, resubmitted=False
            )
        return frame


class Placement(DecisionLoop):
    def __init__(
        self,
        controller: Controller,
        *,
        adviser: AstraAdviser | None = None,
        memory: Correction | None = None,
        driver=None,
        grasp_only=False,
    ):
        if grasp_only and (driver is None or adviser is not None):
            raise ValueError("One-call selection requires a driver and no adviser")
        super().__init__(controller, adviser)
        c = self.ctrl
        self.rig = c.rig
        self.checks = SimpleDecisions(c.rig.geometry)
        self.see = Perception(c.rig.calibration, c.rig.geometry)
        self.tools = TaskTools(driver, self.log, simulation=True)
        self.request_start = getattr(driver, "requests", 0)
        self.tools.grasp_only = grasp_only
        self.grasp_only = grasp_only
        self.full_driver = driver is not None and not grasp_only
        key, setup = calibration(c.rig, c.mount, c.arm.name)
        self.memory = memory or Correction(key)
        if self.memory.calibration != key:
            raise ValueError("Correction belongs to another arm or calibration")
        self.picked = False
        self.failure = Outcome.UNKNOWN
        self.committed = None
        self.error = None
        self.crossing = None
        save(self.log.path / "calibration.json", dict(id=key, **setup))
        self.log.event(
            "setup",
            "start",
            frame="arm_base_xyz_z_up",
            units="m, rad, normalized jaw, pixel edges",
            uncertainty="No physical uncertainty calibration. Image estimates and tool FK are separate.",
            adviser=adviser.model if adviser else None,
            driver=driver.model if driver else None,
            grasp_only=grasp_only,
            memory=asdict(self.memory),
        )

    @contextmanager
    def selection_window(self):
        fields = {
            "task": "pick_and_verify",
            "local": not (self.tools.driver or self.adviser),
        }
        self.log.event("locate", "inference_start", **fields)
        try:
            yield
        finally:
            self.log.event("locate", "inference_end", **fields)

    async def select_grasp(self, frame, views, cup):
        """Request one independent image measurement."""
        # Never send the measured axis or heading, including through task history.
        self.tools.completed("survey_cup", cup_m=cup, stamp_ns=frame.stamp_ns)
        self.tools.completed("locate_pill", count=len(views), stamp_ns=frame.stamp_ns)
        image = frame.images["overhead"]
        images = {"overhead": image}
        # The nominal capsule spans about 24 pixels. Enlarge the same exposure
        # without rotating it or changing the aspect ratio.
        xs, ys = zip(*(v.center_px for v in views), strict=True)
        crop = image[
            max(0, round(min(ys)) - 48) : round(max(ys)) + 48,
            max(0, round(min(xs)) - 48) : round(max(xs)) + 48,
        ]
        images["overhead_detail"] = crop.repeat(4, axis=0).repeat(4, axis=1)
        with self.selection_window():
            choice = await self.tools.choose(
                self.ctrl.stage,
                "select_candidate"
                if self.tools.benchmark == "astra-split"
                else "pick_and_verify",
                {
                    "candidates": [{"center_px": v.center_px} for v in views],
                    "axis_view": "overhead",
                    "simulated": True,
                },
                images=images,
                alternatives=(),
            )
        if self.tools.benchmark and not any(isinstance(v, PartialView) for v in views):
            choice = await self.benchmark_orientation(frame, views, choice)
        return choice

    async def benchmark_orientation(self, frame, views, choice):
        """Optional second request for simulation benchmarks only."""
        from .wrist_camera import axis_to_overhead

        idx = choice.candidate_index
        self.require("Valid pill selection", type(idx) is int and 0 <= idx < len(views))
        view = views[idx]
        self.require(
            "Clearance before close-up", clearances(self.rig.geometry, views)[idx] > 0
        )
        if self.tools.benchmark == "astra-adaptive":
            self.selected_view(views, choice)
            error = abs(math.remainder(view.image_axis_deg - choice.axis_deg, 180))
            if len(views) == 1 and error <= 6:
                return choice
        fresh = await self.ctrl.observe("before_wrist")
        current = self.see.candidates(fresh)
        matches = [
            candidate
            for candidate in current
            if math.dist(view.xy, candidate.xy) < 0.003
            and self.checks.same_axis(view.image_axis_deg, candidate.image_axis_deg)
        ]
        self.require(
            "Unchanged selected capsule before wrist measurement",
            fresh.stamp_ns > frame.stamp_ns
            and len(matches) == 1
            and len(current) == len(views)
            and clearances(self.rig.geometry, current)[current.index(matches[0])] > 0
            and all(
                sum(math.dist(old.xy, new.xy) < 0.003 for new in current) == 1
                for old in views
            ),
        )
        stamp, rgb, metadata = await self.rig.wrist_closeup(
            fresh.stamp_ns, matches[0].xy
        )
        x, y = map(round, metadata["target_center_px"])
        radius = 64
        self.require(
            "Fresh centered wrist detail",
            stamp > fresh.stamp_ns
            and metadata["stamp_ns"] == stamp
            and radius <= x <= rgb.shape[1] - radius
            and radius <= y <= rgb.shape[0] - radius,
        )
        detail = (
            rgb[y - radius : y + radius, x - radius : x + radius]
            .repeat(4, 0)
            .repeat(4, 1)
        )
        with (self.log.path / "wrist.npz").open("xb") as out:
            np.savez_compressed(out, wrist=rgb, wrist_detail=detail)
        self.log.event(
            "orientation", "wrist_capture", metadata=metadata, candidate_index=idx
        )
        wrist = await self.tools.choose(
            "orientation",
            "measure_orientation",
            {"axis_view": "wrist_detail", "simulated": True},
            images={"wrist_detail": detail},
            alternatives=(),
        )
        axis = axis_to_overhead(wrist.axis_deg, metadata)
        self.log.event(
            "orientation", "wrist_axis", overhead_deg=axis, candidate_index=idx
        )
        # Force the later confirmation to occur after both the wrist exposure and inference.
        self.wrist_stamp = stamp
        return replace(choice, axis_deg=axis)

    async def confirm_grasp(self, frame, views, view, reviewed_axis):
        # Independent, image-based clearance proxy. Use it only to audit
        # the choice. RUA still has to admit and verify each motion.
        margins = clearances(self.rig.geometry, views)
        self.log.event(
            "locate",
            "selection",
            stamp_ns=frame.stamp_ns,
            xy_m=view.xy,
            center_px=view.center_px,
            candidate_index=views.index(view),
            clearance_m=margins,
            candidates=[asdict(v) for v in views],
        )
        if len(views) > 1:
            self.require(
                "Selected capsule has independent clearance",
                margins[views.index(view)] > 0,
            )
            self.see.track_selected(views, view)
        fresh = await self.ctrl.observe("locate_confirm")
        self.require(
            "New confirmation exposure",
            fresh.stamp_ns > getattr(self, "wrist_stamp", frame.stamp_ns),
        )
        matches = [
            v
            for v in self.see.candidates(fresh)
            if math.dist(v.xy, view.xy) < 0.003
            and self.checks.same_axis(v.image_axis_deg, view.image_axis_deg)
            and (
                reviewed_axis is None
                or self.checks.same_axis(v.image_axis_deg, reviewed_axis)
            )
        ]
        self.require(
            "Unique selected pill still aligned after inference", len(matches) == 1
        )
        return matches[0], fresh

    def selected_view(self, views, choice):
        idx = choice.candidate_index
        self.require("Valid pill selection", idx is not None and 0 <= idx < len(views))
        view = views[idx]
        self.require(
            "Image review agrees with the measured orientation",
            choice.axis_deg is not None
            and self.checks.same_axis(view.image_axis_deg, choice.axis_deg),
        )
        return view

    async def locate(self):
        if self.full_driver:
            for scan in range(2):
                survey = await self.ctrl.observe(f"survey_cup_{scan}")
                cup = self.see.target(survey)
                choice = await self.tools.choose(
                    self.ctrl.stage,
                    "survey_cup",
                    {"cup_m": cup, "frame": "arm_base_xyz_z_up", "simulated": True},
                    images=survey.images,
                )
                if choice.tool == "survey_cup":
                    self.tools.completed(
                        "survey_cup", cup_m=cup, stamp_ns=survey.stamp_ns
                    )
                    break
            else:
                raise Unobserved("No unambiguous cup survey")
        for scan in range(2):
            f = await self.ctrl.observe(f"locate_{scan}")
            try:
                with self.log.timed(self.ctrl.stage, "verification"):
                    views = self.see.candidates(f)
                    if not views:
                        raise Unobserved("No eligible pill on the support")
                    cup = self.see.target(f)
            except PartialView as exc:
                self.log.event(self.ctrl.stage, "partial_view", center_px=exc.center_px)
                if self.grasp_only:
                    # A center can be assessed visually without granting permission
                    # to plan a grasp from a partial silhouette.
                    await self.select_grasp(f, [exc], self.see.target(f))
                    raise Unobserved(
                        "Local detector vetoed grasp of a partial silhouette"
                    ) from exc
                raise
            except Unobserved as exc:
                if self.grasp_only and scan == 0:
                    self.log.event(self.ctrl.stage, "reobserve", issue=str(exc))
                    continue
                advice = await self.review(
                    "Ambiguous acquisition. Reobserve or stop.", {"issue": str(exc)}, f
                )
                if scan == 0 and advice and advice.decision == "reobserve":
                    continue
                raise
            self.log.event(
                self.ctrl.stage,
                "scene",
                cup_m=cup,
                candidates=[asdict(v) for v in views],
            )
            if self.grasp_only:
                choice = await self.select_grasp(f, views, cup)
                view = self.selected_view(views, choice)
                axis = choice.axis_deg
            elif self.full_driver:
                choice = await self.tools.choose(
                    self.ctrl.stage,
                    "locate_pill",
                    {
                        "candidates": [asdict(v) for v in views],
                        "cup_m": cup,
                        "axis_view": "overhead",
                        "simulated": True,
                    },
                    images=f.images,
                )
                if choice.tool == "reobserve":
                    continue
                self.tools.completed(
                    "locate_pill",
                    stamp_ns=f.stamp_ns,
                    candidates=[asdict(v) for v in views],
                )
                f = await self.ctrl.observe(f"grasp_selection_{scan}")
                views = self.see.candidates(f)
                cup = self.see.target(f)
                with self.selection_window():
                    choice = await self.tools.choose(
                        self.ctrl.stage,
                        "pick_and_verify",
                        {
                            "candidates": [asdict(v) for v in views],
                            "cup_m": cup,
                            "axis_view": "overhead",
                            "simulated": True,
                        },
                        images=f.images,
                    )
                if choice.tool == "reobserve":
                    continue
                view = self.selected_view(views, choice)
                axis = choice.axis_deg
            else:
                with self.selection_window():
                    advice = await self.review(
                        "Select the brown pill on the purple plate and confirm its long axis in the overhead image.",
                        {"candidates": [{"center_px": v.center_px} for v in views]},
                        f,
                    )
                if advice and advice.decision == "reobserve" and scan == 0:
                    continue
                idx = advice.candidate_index if advice else None
                if idx is None:
                    if advice:
                        self.require("Unique pill on selected support", len(views) == 1)
                    # Local policy prefers the capsule nearest the support center.
                    idx = min(
                        range(len(views)),
                        key=lambda i: math.dist(views[i].xy, views[i].plate_xy),
                    )
                self.require("Valid pill selection", 0 <= idx < len(views))
                view = views[idx]
                axis = advice.axis_deg if advice else None
                if advice:
                    self.require(
                        "Image review agrees with the measured orientation",
                        advice.decision == "confirm"
                        and advice.axis_deg is not None
                        and self.checks.same_axis(view.image_axis_deg, advice.axis_deg),
                    )
            view, f = await self.confirm_grasp(f, views, view, axis)
            sample = self.sample(
                f,
                near=(*view.xy, self.rig.geometry.support_z + self.rig.geometry.radius),
                aligned=view.xy,
            )
            return view, sample.cup, f
        raise Unobserved("No unambiguous acquisition")

    def sample(self, frame, *, near=None, aligned=None, retained=False):
        with self.log.timed(self.ctrl.stage, "verification"):
            if aligned is not None and near is None and self.ctrl.stage == "lower":
                near = (
                    *aligned,
                    self.rig.geometry.support_z + self.rig.geometry.radius,
                )
            pill = self.see.spatial(frame, near=near)
            cup = self.see.target(frame)
            self.log.event(
                self.ctrl.stage,
                "objects",
                stamp_ns=frame.stamp_ns,
                support_prior_m=near,
                pill_m=pill,
                cup_m=cup,
                tool_m=self.ctrl.tool,
            )
            if aligned is not None:
                self.require(
                    "Pill aligned on support",
                    self.checks.aligned(pill, aligned),
                    planned_m=aligned,
                )
            if retained:
                ok = self.checks.retained(pill, self.ctrl.tool)
                if (
                    not ok
                    and pill[2]
                    <= self.rig.geometry.support_z
                    + self.rig.geometry.half_length
                    + 0.005
                ):
                    self.failure = (
                        Outcome.LOST if self.picked else Outcome.FAILED_PICKUP
                    )
                self.require(
                    "Pill raised and retained at fingers",
                    ok,
                    distance_m=math.dist(pill, self.ctrl.tool),
                )
            return Sample(frame.stamp_ns, pill, cup)

    def flight(self, frames, start_ns):
        """Read only camera exposures. A bounced resting point cannot set aim."""
        track = []
        moved = False
        previous = start_ns
        complete = True
        iterator = iter(frames)
        while True:
            with self.log.timed("flight", "capture"):
                frame = next(iterator, None)
            if frame is None:
                break
            try:
                frame.check(self.rig.calibration, previous)
                previous = frame.stamp_ns
                self.log.image("flight", frame)
                with self.log.timed("flight", "verification"):
                    cup = self.see.target(frame)
                    moved |= self.checks.moved(self.committed, cup)
                    pill = self.see.spatial(frame)
                    track.append(Sample(frame.stamp_ns, pill, cup))
                    self.log.event(
                        "flight",
                        "objects",
                        stamp_ns=frame.stamp_ns,
                        cup_m=cup,
                        pill_m=pill,
                    )
                    if pill[2] <= self.rig.geometry.rim_z:
                        break
            except Unobserved as exc:
                complete = False
                self.log.event(
                    "flight", "missing", stamp_ns=frame.stamp_ns, issue=str(exc)
                )
        if complete and not moved:
            self.crossing = self.checks.crossing_error(track, self.committed)
        self.log.event(
            "flight",
            "crossing",
            delta_m=self.crossing,
            moved=moved,
            usable_images=len(track),
            observed_without_gaps=complete and bool(track),
        )
        return moved

    async def execute(self):
        ctrl = self.ctrl
        mount = ctrl.mount
        geom = self.rig.geometry
        pill, initial, before = await self.locate()
        with self.log.timed("grasp", "planning"):
            pickup = ctrl.goals.grasp(pill, geom.support_z)
        f = await self.step("open", mount.jaw(mount.pregrasp))
        self.sample(f, aligned=pill.xy)
        refreshed = self.see.candidates(f)
        self.require(
            "Axis unchanged before approach",
            sum(
                math.dist(pill.xy, v.xy) < 0.003
                and self.checks.same_axis(v.image_axis_deg, pill.image_axis_deg)
                for v in refreshed
            )
            == 1,
        )
        for label, q, speed in [
            ("approach", pickup.hover, 0.45),
            ("lower", pickup.pinch, 0.25),
        ]:
            self.sample(await self.step(label, move(q, speed)), aligned=pill.xy)
        f = await self.step("close", mount.jaw(mount.grip))
        contact = self.sample(f)
        self.require(
            "Pill visible between fingers before lift",
            math.dist(contact.pill, ctrl.tool) < 0.013,
        )
        f = await self.step("lift", move(pickup.hover))
        lifted = self.sample(f, retained=True)
        self.require(
            "Pill rose with the tool", lifted.pill[2] - contact.pill[2] > 0.020
        )
        with self.log.timed(ctrl.stage, "verification"):
            overlap = self.see.support_overlap(before, f)
            self.require(
                "Support remained on the table in two views",
                sum(value >= 0.72 for value in overlap.values()) >= 2,
                overlap=overlap,
            )
        self.picked = True
        advice = await self.review(
            "Check that the pill lifted with the fingers and the support stayed behind.",
            {"stage": "lift"},
            f,
        )
        if advice and advice.decision == "stop":
            raise Unobserved("Grasp review requested a stop")
        f = await ctrl.observe("retain", span_ns=150_000_000)
        held = self.sample(f, retained=True)
        if advice and advice.decision == "reobserve":
            confirmation = await self.review(
                "Confirm retention in this fresh second view or stop.",
                {"stage": "retain"},
                f,
            )
            self.require(
                "Fresh grasp review confirmed retention",
                confirmation.decision == "confirm",
            )
            f = await ctrl.observe("retain_after_review")
            held = self.sample(f, retained=True)
        self.require(
            "Retention stable after lift", math.dist(held.pill, lifted.pill) < 0.006
        )
        self.tools.completed(
            "pick_and_verify",
            lift_verified=True,
            retention_verified=True,
            stamp_ns=f.stamp_ns,
            pill_m=held.pill,
        )
        target = held.cup
        if self.checks.moved(initial, target):
            self.log.event("retain", "replan", previous_m=initial, current_m=target)
        reobservations = 0
        for n in range(3):
            if self.full_driver:
                choice = await self.tools.choose(
                    "transport",
                    "transfer_to_cup",
                    {
                        "held_pill_m": held.pill,
                        "cup_m": target,
                        "lift_verified": self.picked,
                        "retention_verified": True,
                        "simulated": True,
                    },
                    images=f.images,
                )
                f = await ctrl.observe(f"transfer_refresh_{n}")
                held = self.sample(f, retained=True)
                if self.checks.moved(target, held.cup):
                    self.log.event(
                        "transport", "replan", previous_m=target, current_m=held.cup
                    )
                    target = held.cup
                if choice.tool == "reobserve":
                    reobservations += 1
                    continue
                reobservations = 0
            with self.log.timed("transport", "planning"):
                aim = self.memory.apply(target)
                q = ctrl.goals.above(aim, geom.rim_z)
            self.log.event("transport", "plan", target_m=target, aim_m=aim)
            f = await self.step(f"transport_{n}", move(q, 0.32))
            current = self.sample(f, retained=True)
            if not self.checks.moved(target, current.cup):
                f = await ctrl.observe(f"pre_release_{n}", span_ns=100_000_000)
                current = self.sample(f, retained=True)
            if self.checks.moved(target, current.cup):
                self.log.event(
                    ctrl.stage, "replan", previous_m=target, current_m=current.cup
                )
                target = current.cup
                held = current
                continue
            self.require(
                "Stationary release aligned",
                self.checks.at_release(current.pill, aim),
                aim_m=aim,
            )
            self.tools.completed(
                "transfer_to_cup",
                retention_verified=True,
                target_refreshed=True,
                stamp_ns=f.stamp_ns,
                cup_m=current.cup,
            )
            if self.full_driver:
                for review in range(2):
                    choice = await self.tools.choose(
                        "pre_release",
                        "release_and_verify",
                        {
                            "held_pill_m": current.pill,
                            "cup_m": current.cup,
                            "retention_verified": True,
                            "stationary_release_aligned": True,
                            "simulated": True,
                        },
                        images=f.images,
                    )
                    f = await ctrl.observe(f"release_refresh_{n}_{review}")
                    current = self.sample(f, retained=True)
                    if self.checks.moved(target, current.cup):
                        break
                    self.require(
                        "Stationary release aligned after model call",
                        self.checks.at_release(current.pill, aim),
                        aim_m=aim,
                    )
                    if choice.tool == "release_and_verify":
                        break
                else:
                    raise Unobserved("Astra requested repeated release reobservation")
                if self.checks.moved(target, current.cup):
                    self.log.event(
                        "pre_release",
                        "replan",
                        previous_m=target,
                        current_m=current.cup,
                    )
                    target = current.cup
                    held = current
                    continue
            self.committed = current.cup
            break
        else:
            if reobservations:
                raise Unobserved(
                    "Astra exhausted the transfer attempts requesting reobservation"
                )
            raise Unobserved("Cup did not remain stationary")
        self.log.event(
            "release", "commit", target_m=self.committed, stamp_ns=f.stamp_ns
        )
        last_held = f.stamp_ns
        self.rig.begin()
        try:
            f = await self.step("release", mount.jaw(mount.release))
        finally:
            recording = self.rig.finish()
        first = self.sample(f)
        self.require(
            "Pill separated from the fingers", math.dist(first.pill, ctrl.tool) > 0.025
        )
        f = await self.step("withdraw", move(mount.observe, 0.45))
        end = [self.sample(f)]
        for i in range(2):
            end.append(
                self.sample(await ctrl.observe(f"landing_{i}", span_ns=80_000_000))
            )
        outcome = self.checks.landing(end, self.committed)
        moved = self.flight(recording, last_held)
        if moved or self.checks.moved(self.committed, first.cup):
            outcome = Outcome.MOVED
        self.error = tuple(
            p - c for p, c in zip(end[-1].pill[:2], end[-1].cup, strict=True)
        )
        self.log.event(
            "landing",
            "verification",
            outcome=outcome,
            delta_m=self.error,
            distance_m=math.hypot(*self.error),
            span_ns=end[-1].stamp_ns - end[0].stamp_ns,
        )
        self.tools.completed(
            "release_and_verify",
            outcome=outcome,
            delta_m=self.error,
            separated=True,
            stamp_ns=end[-1].stamp_ns,
        )
        return outcome

    async def run(self):
        issue = None
        try:
            outcome = await self.execute()
        except Exception as exc:  # noqa: BLE001 - Log the failure and terminate without another job.
            issue = f"{type(exc).__name__}: {exc}"
            self.log.event(self.ctrl.stage, "exception", reason=issue)
            outcome = self.failure
            if self.adviser and self.ctrl.frame and not self.review_stopped:
                await self.review(
                    "Exception review only. No automatic retry.",
                    {"stage": self.ctrl.stage, "exception": type(exc).__name__},
                    self.ctrl.frame,
                )
        memory = self.memory.learn(outcome, self.crossing)
        save(self.log.path / "next.json", asdict(memory))
        return self.log.finish(
            outcome=outcome,
            final_stage=self.ctrl.stage,
            model_requests=getattr(self.tools.driver, "requests", 0)
            - self.request_start,
            issue=issue,
            pick_verified=self.picked,
            committed_target_m=self.committed,
            landing_error_m=self.error,
            crossing_error_m=self.crossing,
            replans=self.log.counts["replan"],
            correction_m=memory.offset_m,
        )
