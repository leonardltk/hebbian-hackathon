"""Observe, decide, act and verify one stationary pick-and-drop."""

import hashlib
import json
import math
from dataclasses import asdict

from ..trials.vision import Unobserved
from .adviser import AstraAdviser
from .controller import Controller
from .decisions import Correction, Outcome, Sample, SimpleDecisions
from .journal import save
from .motion import move
from .perception import Perception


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


class Placement:
    def __init__(
        self,
        controller: Controller,
        *,
        adviser: AstraAdviser | None = None,
        memory: Correction | None = None,
    ):
        self.ctrl = c = controller
        self.rig = c.rig
        self.log = c.log
        self.adviser = adviser
        self.review_stopped = False
        self.checks = SimpleDecisions(c.rig.geometry)
        self.see = Perception(c.rig.calibration, c.rig.geometry)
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
            memory=asdict(self.memory),
        )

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

    async def locate(self):
        for scan in range(2):
            f = await self.ctrl.observe(f"locate_{scan}")
            try:
                with self.log.timed(self.ctrl.stage, "verification"):
                    views = self.see.candidates(f)
                    cup = self.see.target(f)
            except Unobserved as exc:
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
            advice = await self.review(
                "Select the brown pill on the purple plate and confirm its long axis in the overhead image.",
                {"candidates": [{"center_px": v.center_px} for v in views]},
                f,
            )
            if advice and advice.decision == "reobserve" and scan == 0:
                continue
            idx = advice.candidate_index if advice else None
            if idx is None:
                self.require("Unique pill on selected support", len(views) == 1)
                idx = 0
            self.require("Valid pill selection", 0 <= idx < len(views))
            view = views[idx]
            if advice:
                self.require(
                    "Image review agrees with the measured orientation",
                    advice.decision == "confirm"
                    and advice.axis_deg is not None
                    and self.checks.same_axis(view.image_axis_deg, advice.axis_deg),
                )
            self.sample(
                f,
                near=(*view.xy, self.rig.geometry.support_z + self.rig.geometry.radius),
                aligned=view.xy,
            )
            return view, cup, f
        raise Unobserved("No unambiguous acquisition")

    def sample(self, frame, *, near=None, aligned=None, retained=False):
        with self.log.timed(self.ctrl.stage, "verification"):
            pill = self.see.spatial(frame, near=near)
            cup = self.see.target(frame)
            self.log.event(
                self.ctrl.stage,
                "objects",
                stamp_ns=frame.stamp_ns,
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
        target = held.cup
        if self.checks.moved(initial, target):
            self.log.event("retain", "replan", previous_m=initial, current_m=target)
        for n in range(3):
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
                continue
            self.require(
                "Stationary release aligned",
                self.checks.at_release(current.pill, aim),
                aim_m=aim,
            )
            self.committed = current.cup
            break
        else:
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
            issue=issue,
            pick_verified=self.picked,
            committed_target_m=self.committed,
            landing_error_m=self.error,
            crossing_error_m=self.crossing,
            replans=self.log.counts["replan"],
            correction_m=memory.offset_m,
        )
