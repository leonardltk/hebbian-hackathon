"""A single stationary placement with the real bench camera arrangement."""

import asyncio
import math
from dataclasses import asdict, replace

import numpy as np
from hebbian_rua.client.contract.server_api import JobGripper

from ..trials.vision import Unobserved
from .bench_cup import CupObservation, detect_cup, detect_descent
from .bench_evidence import (
    BENCH_MODEL,
    bench_image,
    cup_measurements,
    landing_images,
    pill_measurements,
    telemetry,
)
from .bench_images import registration_score, support, workspace_pills
from .bench_vision import (
    clear_pinch,
    compare_landing,
    compare_retention,
    count_cup_pills,
    detect_purple_plate,
    detect_wrist_pill,
    pickup_choices,
    plate_pills,
    same_cup_view,
)
from .decisions import Outcome, SimpleDecisions
from .loop import DecisionLoop
from .servo import CupMove, Fix, bench_seed, image_shift, pickup_view, pill_shift
from .station import Mark, Registrations, Rim, Station, translate
from .task_tools import TaskTools, silhouette
from .wrist_rim import detect_wrist_rim


def wrist(frame):
    return frame.images["wrist"]


def survey_rim(reference, observed):
    """Check perspective consistency for a displaced cup before empty wrist survey."""
    if (
        not observed.usable
        or observed.visible_fraction < 0.8
        or observed.confidence < 0.85
        or observed.residual_px is None
        or observed.residual_px > 2
    ):
        return None
    # For a horizontal circle in a tilted camera, the apparent width scales
    # approximately with 1/depth and the foreshortened axis with 1/depth².
    # Only use this as a search hypothesis. Wrist registration is mandatory.
    width, height = observed.axes_px
    ratio = width / reference.axes_px[0]
    theta = math.radians(reference.angle_deg)
    dx, dy = np.subtract(observed.center_px, reference.center_px)
    toward_camera = dy * math.cos(theta) - dx * math.sin(theta)
    if (
        not 0.75 <= ratio <= 1.30
        or (ratio - 1) * toward_camera <= 0
        or abs(toward_camera) < reference.axes_px[1] / 2
        or abs(height / (reference.axes_px[1] * ratio**2) - 1) > 0.12
        or abs(math.remainder(observed.angle_deg - reference.angle_deg, 180)) > 10
    ):
        return None
    h, w = observed.image_shape
    x, y = observed.center_px
    if min(x, y, w - x, h - y) <= width / 2:
        return None
    return Rim(
        center_px=observed.center_px,
        axes_px=observed.axes_px,
        angle_deg=observed.angle_deg,
    )


def stable_centers(before, after):
    """Match every capsule in the two fixed views, independent of list order."""
    if not before or len(before) != len(after):
        return False
    remaining = list(after)
    for center in before:
        matches = [p for p in remaining if math.dist(center, p) <= 4]
        if len(matches) != 1:
            return False
        remaining.remove(matches[0])
    return True


def confirm_selection(previous, current, selected):
    """Match the selected capsule and its neighbor after a stationary review."""
    if len(previous) != len(current):
        return None
    remaining = list(current)
    confirmed = None
    for item in previous:
        mark = Mark.measure(item)
        matches = [
            c
            for c in remaining
            if mark.matches(Mark.measure(c), tolerance_px=4, angle_deg=7)
        ]
        if len(matches) != 1:
            return None
        remaining.remove(matches[0])
        if item is selected:
            confirmed = matches[0]
    return confirmed


def contents_match(before, after):
    """Check repeatability relative to the rim, independent of candidate order."""
    if (
        before.status != "observed"
        or after.status != "observed"
        or before.count != after.count
        or math.dist(before.interior.center, after.interior.center) > 6
        or abs(before.interior.radius_px - after.interior.radius_px) > 6
    ):
        return False
    remaining = [np.subtract(c.center, after.interior.center) for c in after.candidates]
    for item in before.candidates:
        p = np.subtract(item.center, before.interior.center)
        matches = [i for i, q in enumerate(remaining) if math.dist(p, q) < 5]
        if len(matches) != 1:
            return False
        remaining.pop(matches[0])
    return not remaining


def grip_region(mark):
    # Follow the current grasp in the wrist frame. Objects outside the jaw
    # neighborhood, including a pill already in the cup, do not establish grip.
    u, v = mark.center_px
    x, y = 1.6 * mark.width_px, 0.95 * mark.length_px
    return (
        max(0, int(u - x)),
        max(0, int(v - y)),
        min(320, math.ceil(u + x)),
        min(240, math.ceil(v + y)),
    )


def grip_coverage(image, mark):
    u, v = map(round, mark.center_px)
    # Sample the upper half of the held silhouette. After opening, a falling
    # pill or one visible on the cup floor can occupy its former lower edge.
    dx, dy = round(mark.width_px * 0.27), round(mark.length_px * 0.17)
    patch = image[v - 2 * dy : v, u - dx : u + dx]
    if dx < 1 or dy < 1 or patch.shape != (dy * 2, dx * 2, 3):
        raise Unobserved("Invalid grip reference")
    return float(np.mean(patch[:, :, 1] < 60))


class BenchPlacement(DecisionLoop):
    grasp_only = False

    def __init__(
        self,
        controller,
        external,
        station: Station,
        *,
        maps=None,
        driver=None,
        grasp_only=False,
    ):
        super().__init__(controller)
        if grasp_only and (not external.survey or not driver):
            raise ValueError(
                "One-call bench operation needs live observations and Astra"
            )
        self.grasp_only = grasp_only
        self.workspace = None
        self.tools = TaskTools(driver, self.log, replay=not external.survey)
        self.tools.grasp_only = grasp_only
        if external.survey and driver:
            self.tools.telemetry = lambda: telemetry(self.ctrl.feedback)
            self.tools.required_model = BENCH_MODEL
            self.tools.acquire_views = self.acquire_views
        self.camera = external
        self.station = station
        self.upright = None
        self.return_kind = None
        self.reset_verified = False
        self.reset_moved = False
        self.maps = maps or Registrations(station_key=station.key)
        self.maps.validate_for(station)
        self.scene_location = None
        self.view_rim = station.rim
        self.target = CupObservation(
            "localized",
            station.rim.center_px,
            station.rim.axes_px,
            station.rim.angle_deg,
            image_shape=(1080, 1920),
        )
        self.committed = None
        self.before = None
        self.survey_frame = None
        self.picked = False
        self.empty_route = []
        self.in_flight = False
        self.close_requested = False
        self.support_seen = False
        self.recent_retention = []
        self.model_verdict = None
        self.aborted = None
        self.released = False
        self.landing_verified = False
        self.home_ready = False
        self.stable = False
        self.outcome = Outcome.UNKNOWN
        self.visible_count = None
        self.entry = None
        self.jaw_roi = None
        self.fix = None
        self.plate_anchor = station.plate_px
        self.support_views = []
        self.start_pills = ()
        self.pair_selected = False
        self.pickup_delta = (0.0, 0.0)
        self.delivery_pose = station.transfer_center
        self.inspection_pose = station.withdraw_confirm
        self.log.event(
            "setup",
            "task",
            station_key=station.key,
            driver=driver.model if driver else "local",
            grasp_only=grasp_only,
            axes="Arm base XYZ up. Pixel origin top left, u right and v down. Image axis clockwise modulo 180 degrees.",
            units="metres, radians, normalized jaw, pixels and image degrees",
            wrist_plane=self.maps.wrist_at_align_center is not None,
            rim_plane=self.maps.bench_at_rim is not None,
            uncertainty="Visual station references. The held tool is not a measured pill center. No force estimate.",
        )

    def wrist_clock(self):
        if getattr(self.camera, "settled_wrist", False):
            return "wrist_receipt_monotonic_ns"
        if getattr(self.camera, "wrist_camera", None) is not None:
            return "wrist_host_pts_ns"
        return "wrist_unix_ns"

    async def acquire_views(self, stage, images):
        rgb = await self.camera.snapshot("astra_" + stage)
        support_center = (
            self.support_views[-1].center_px
            if self.support_views
            else self.plate_anchor
        )
        secondary, exposure = bench_image(
            rgb, self.camera.last_exposure, self.target, support_center
        )
        views = {"secondary_camera": secondary, **images}
        cloud = "camera" in exposure
        if self.ctrl.frame is not None and (cloud or stage != "preflight"):
            if (cloud or self.ctrl.stage != "start") and "wrist" not in views:
                views["wrist"] = wrist(self.ctrl.frame)
            exposure[self.wrist_clock()] = str(self.ctrl.frame.stamp_ns)
        return views, exposure

    async def evaluate(self, stage, options, evidence, *, images=None):
        """Ask Astra for a bounded task decision. RUA alone owns motion."""
        if not self.tools.required_model:
            raise Unobserved("Bench evaluations require Astra 6.3")
        choice = await self.tools.choose(
            stage, options[0], evidence, alternatives=options[1:], images=images
        )
        if choice is None or choice.tool not in options:
            raise Unobserved("No valid bench evaluation")
        self.tools.completed(choice.tool, evaluated_stage=stage)
        return choice.tool

    async def authorize_start(self, state, *, watch_plate=False):
        self.ctrl.feedback = state
        if self.grasp_only:
            previous = self.target
            self.workspace_changed = False
            first = await self.fixed("start_confirmed")
            initial_pills = self.start_pills
            current = await self.fixed("start_confirmed")
            # Absence and ambiguity only permit another idle observation.
            visible = stable_centers(initial_pills, self.start_pills)
            if not visible:
                if not watch_plate:
                    if (
                        self.workspace_changed
                        and getattr(self.camera, "settled_wrist", False) is True
                        and state.mode.value == "disabled"
                    ):
                        retries = getattr(self, "workspace_retries", 0)
                        if retries >= 2:
                            raise Unobserved(
                                "The full camera view still differs from the approved view. Check the keyboard and bench."
                            )
                        self.workspace_retries = retries + 1
                        print(
                            "Workspace changed. Keep hands clear. Rechecking before motion.",
                            flush=True,
                        )
                        self.log.event(
                            "preflight",
                            "workspace_retry",
                            attempt=retries + 1,
                            motion_requested=False,
                        )
                        return False
                    raise Unobserved("Need a stable capsule on the workspace plate")
                self.log.event(
                    "preflight", "waiting_for_pill", motion_requested=False, local=True
                )
                return False
            earlier, latest = self.support_views[-2:]
            if getattr(self, "scene_location", None) is not None:
                from .scene_location import corroborate

                corroborate(self.scene_location, current, latest, self.start_pills)
            self.require(
                "Stationary cup and complete support before handoff",
                not self.moved(previous, first)
                and not self.moved(previous, current)
                and not self.moved(first, current)
                and math.dist(earlier.center_px, latest.center_px) <= 4
                and latest.on_table(earlier.center_px),
            )
            self.log.event(
                "preflight",
                "proposed_plate_search",
                empty_jaw_seed_m=self.plate_seed(latest.center_px),
                center_px=latest.center_px,
                partial=False,
            )
            self.log.event(
                "preflight", "local_start", confirmed=True, centers_px=self.start_pills
            )
            return True
        choice = await self.tools.choose(
            "preflight",
            "begin_placement",
            {
                "operator_confirmed": "Exclusive handoff, supervised bench, empty jaws, clear paths, local stop and support ready.",
                "return_pose": self.return_kind,
                "first_checkpoint": "Verify the empty upright pose before surveying the cup."
                if self.upright
                else "Observe the start.",
                "registered_target": cup_measurements(self.target),
                "purple_support_px": self.support_views[-1].center_px
                if self.support_views
                else None,
                "request": (
                    "Review RUA's stationary start and fresh sensor reports for one attempt. The wrist can face away until the survey. A disabled or holding start is expected. No active motion, trip, fault or unknown outcome is acceptable."
                    + (
                        " Start only when the secondary image clearly shows a brown task pill on the purple plate. If absent or unclear, wait for a pill. Pills in the cup never count as a new task pill."
                        if watch_plate
                        else ""
                    )
                ),
            },
            alternatives=("wait_for_pill",) if watch_plate else (),
        )
        if watch_plate and (
            choice.tool == "wait_for_pill"
            or choice.secondary_assessment["task_pill"] != "on_plate"
            or choice.secondary_assessment["purple_plate"]
            not in ("visible", "partly_visible")
        ):
            self.log.event("preflight", "waiting_for_pill", motion_requested=False)
            return False
        self.require(
            "Astra approved the stationary start", choice.tool == "begin_placement"
        )
        self.tools.completed(choice.tool, evaluated_stage="preflight")
        return True

    async def check_feedback_view(self, stage, point, state, frame):
        """Recheck evidence that can expire while waiting for a model reply."""
        self.ctrl.feedback = state
        self.ctrl.frame = frame
        self.ctrl.tool = self.ctrl.goals.position(state.measured_joints)
        before = point == "before_submission"
        released = self.released or (stage == "release" and not before)
        loaded = self.jaw_roi is not None and not released
        evidence = {
            "stage": stage,
            "checkpoint": point,
            "new_wrist_ns": str(frame.stamp_ns),
            "job_submitted_for_this_step": False if before else None,
            "held_pill_required": loaded,
            "release_already_executed": released,
            "registered_rim": cup_measurements(self.target),
            "criteria": (
                "Assess the new RUA sample and the fresh secondary and wrist images. "
                "Approve continuation only if this stage remains valid. Before submission, "
                "confirm that the planned step is still appropriate. After completion, "
                "resume verification only. Never request a repeat. Before contact, check "
                "that the pill and support have not shifted relative to the prior wrist "
                "when visible. During transfer require visible retention. At a raised "
                "start the wrist may face away. Stop if a load, position or outcome is uncertain."
            ),
        }
        if loaded:
            pill = self.retained(frame, "carry" if self.picked else "close")
            evidence["current_grip"] = pill_measurements(pill)
        if before and stage == "close":
            pill, _ = self.aligned(frame, self.closing_reference, tolerance=7)
            evidence["aligned_on_support"] = pill_measurements(pill)
        if before and stage == "release":
            rim = await self.fixed("recovered_target")
            self.require(
                "Recovered release target is unchanged",
                self.committed is not None and not self.moved(self.committed, rim),
            )
            evidence["current_rim"] = cup_measurements(rim)
        return evidence

    async def review_feedback(self, stage, point, state, frame, reasons):
        """Re-evaluate this exact step after fresh RUA and camera evidence."""
        previous = self.ctrl.frame
        evidence = await self.check_feedback_view(stage, point, state, frame)
        evidence["interruptions"] = list(reasons)
        images = {"wrist": wrist(frame)}
        if previous is not None and point == "before_submission":
            images["prior_wrist"] = wrist(previous)
        await self.evaluate(
            "feedback_recovery", ("resume_after_feedback",), evidence, images=images
        )

    async def step(self, name, action):
        # A failed submission, a controller stop or an uncertain outcome must
        # never trigger automatic motion. Keep only completed empty-hand views.
        if name == "close":
            self.close_requested = True
        self.in_flight = True
        result = await super().step(name, action)
        self.in_flight = False
        if not self.close_requested and not self.aborted:
            if name == "survey_hover":
                self.empty_route.clear()
            self.empty_route.append((name, action))
        return result

    async def return_empty(self, error):
        """Retrace verified empty-hand views on a visual failure before grasp."""
        if (
            self.close_requested
            or self.in_flight
            or self.ctrl.reconcile
            or not self.empty_route
            or self.tools.stopped
            or self.log.counts["accepted"] != self.log.counts["verified"]
            or self.log.counts["wait_interrupted"]
        ):
            return False
        name, _ = self.empty_route[-1]
        if self.empty_route[0][0] not in ("locate", "survey_hover"):
            return False
        previous = self.ctrl.feedback
        await self.ctrl.observe("empty_return_check")
        current = self.ctrl.feedback
        if not (
            SimpleDecisions.pose(previous.measured_joints, current.measured_joints)
            and SimpleDecisions.jaw_opened(
                previous.gripper_opening, current.gripper_opening
            )
        ):
            return False
        self.aborted = str(error)
        if self.grasp_only:
            await self.ctrl.observe("empty_return_confirmed")
            self.require(
                "Empty return hold still matches the reviewed pose",
                SimpleDecisions.pose(
                    current.measured_joints, self.ctrl.feedback.measured_joints
                )
                and SimpleDecisions.jaw_opened(
                    current.gripper_opening, self.ctrl.feedback.gripper_opening
                ),
            )
        elif getattr(self.tools, "required_model", None):
            await self.evaluate(
                "incomplete_pickup",
                ("return_empty",),
                {
                    "issue": self.aborted,
                    "last_completed_view": name,
                    "operator_confirmed_initially_empty": True,
                    "close_requested": self.close_requested,
                    "accepted": self.log.counts["accepted"],
                    "verified": self.log.counts["verified"],
                    "fresh_unchanged_hold": True,
                },
            )
        self.log.event(
            "empty_return_check", "empty_return", reason=str(error), from_stage=name
        )
        # At survey height use the normal clear path. At the plate, retrace
        # the confirmed approach before restoring the original jaw opening.
        if self.empty_route[0][0] == "locate":
            if name.startswith("survey_cup"):
                await self.pose("return_clear", self.station.return_clear, verify=False)
            if name != "locate":
                await self.pose("return_hover", self.station.return_hover)
        else:
            views = [(key, move) for key, move in self.empty_route if key != "open"]
            for key, move in reversed(views[:-1]):
                await self.step("empty_return_" + key, move)
            if any(key == "open" for key, _ in self.empty_route):
                await self.step(
                    "restore",
                    JobGripper(
                        gripper_opening=self.original_opening,
                        max_joint_speed=self.station.restore_speed,
                    ),
                )
        self.require(
            "Verified empty return hover",
            SimpleDecisions.pose(
                self.ctrl.feedback.measured_joints, self.station.return_hover.q
            )
            and SimpleDecisions.jaw_opened(
                self.original_opening, self.ctrl.feedback.gripper_opening
            ),
        )
        self.home_ready = True
        return True

    async def fixed(self, stage, *, check_support=False):
        candidate = None
        for sample in range(3 if self.camera.survey else 1):
            image = await self.camera.snapshot(stage)
            with self.log.timed(stage, "verification"):
                score = registration_score(image, self.station.registration)
                self.require(
                    "Fixed bench landmarks match",
                    score >= 0.85,
                    registration_score=score,
                )
                # A full-frame rim search can take seconds. Keep camera reads live.
                observed = await asyncio.to_thread(detect_cup, image, self.target)
                self.log.event(stage, "rim", sample=sample, **asdict(observed))
                if observed.usable and self.view_rim.same_scale(observed):
                    break
                if (
                    stage == "preflight"
                    and self.camera.survey
                    and self.maps.survey_m_per_px is not None
                    and not self.maps.bench_at_rim
                ):
                    fresh = survey_rim(self.station.rim, observed)
                    if (
                        fresh
                        and candidate
                        and candidate.same_scale(fresh)
                        and math.dist(candidate.center_px, fresh.center_px) <= 4
                    ):
                        self.view_rim = fresh
                        self.log.event(
                            stage,
                            "perspective_rim",
                            center_px=fresh.center_px,
                            axes_px=fresh.axes_px,
                        )
                        break
                    candidate = fresh
        with self.log.timed(stage, "verification"):
            self.require(
                "Selected burgundy rim is visible",
                observed.usable and self.view_rim.same_scale(observed),
            )
            if (
                check_support
                and self.camera.survey
                and stage in ("after_lift_check", "carry_target")
            ):
                # The wrist can mask the plate in the fixed view during lift.
                # Verify separation twice on the wrist, then require a full
                # support footprint in the external view over the cup.
                try:
                    plate = support(image)
                except Unobserved as exc:
                    self.log.event(stage, "support_hidden", detail=str(exc))
                    self.support_seen = False
                else:
                    self.support_seen = plate.on_table(self.plate_anchor)
                    self.log.event(
                        stage,
                        "support_view",
                        **asdict(plate),
                        on_table=self.support_seen,
                    )
                    if plate.fragment():
                        self.require(
                            "Support stays near the recorded pickup",
                            math.dist(plate.center_px, self.plate_anchor)
                            <= max(plate.size_px) * 0.55,
                        )
            elif check_support:
                plate = support(image)
                self.require(
                    "Purple support remains on the table",
                    plate.on_table(self.plate_anchor),
                    **asdict(plate),
                )
                self.support_seen = True
            elif stage == "preflight" and self.grasp_only:
                if self.workspace is None:
                    raise Unobserved("Missing approved workspace reference")
                exposure = self.camera.last_exposure
                if getattr(self.camera, "settled_wrist", False) is True:
                    from .scene_location import corroborate, locate

                    plate = support(image)
                    pills = workspace_pills(image, plate)
                    if not pills:
                        raise Unobserved(
                            "No isolated capsule on the plate for the two-camera check"
                        )
                    print(
                        "Astra is locating the plate, pill, cup and jaws in both views.",
                        flush=True,
                    )
                    with self.log.timed(stage, "inference"):
                        scene, model, reply = await locate(
                            self.tools.driver, image, wrist(self.ctrl.frame)
                        )
                    self.log.models.append(model)
                    self.log.event(
                        stage,
                        "scene_location",
                        actual_model=model,
                        response_id=reply,
                        positions=scene.model_dump(),
                        overhead=exposure["file"],
                        wrist_stamp_ns=self.ctrl.frame.stamp_ns,
                    )
                    relative = corroborate(scene, observed, plate, pills)
                    self.log.event(stage, "relative_positions", **relative)
                    self.scene_location = scene
                    print(
                        "Astra overhead offsets from plate center in pixels (right, down)",
                        flush=True,
                    )
                    print(
                        "Cup",
                        relative["cup_from_plate_px"],
                        "Pill",
                        relative["pill_from_plate_px"],
                        flush=True,
                    )
                    if scene.arm_path == "uncertain":
                        print(
                            "Astra cannot verify clearance. Check the actual cable and full path before START.",
                            flush=True,
                        )
                await self.workspace.authorize(
                    image,
                    (self.station.key, exposure.get("camera")),
                    self.log.path / exposure["file"],
                )
                self.log.event(
                    stage, "workspace_reference", camera=exposure.get("camera")
                )
            elif stage == "start_confirmed":
                self.start_pills = ()
                try:
                    patch = support(image)
                except Unobserved as exc:
                    self.log.event(stage, "support_hidden", detail=str(exc))
                else:
                    if self.workspace is not None and self.workspace.unchanged(
                        image, patch
                    ):
                        self.start_pills = workspace_pills(image, patch)
                    else:
                        self.workspace_changed = True
                        self.log.event(
                            stage, "workspace_changed", motion_requested=False
                        )
                    if self.start_pills:
                        # Idle periods can last for many hours. Bound the history.
                        self.support_views[:] = [*self.support_views[-1:], patch]
                self.log.event(stage, "workspace_pill", centers_px=self.start_pills)
            elif self.camera.survey and stage in (
                "initial",
                "survey_start",
                "survey_target",
                "plate_search",
            ):
                try:
                    patch = support(image)
                except Unobserved as exc:
                    # An occluded support is never a fresh localization.
                    self.log.event(stage, "support_hidden", detail=str(exc))
                    if stage == "plate_search":
                        raise
                else:
                    self.note_support(stage, patch)
            self.target = observed
            return observed

    def note_support(self, stage, patch):
        self.log.event(stage, "support_view", **asdict(patch), search_only=True)
        if patch.fragment():
            self.support_views.append(patch)
        elif stage == "plate_search":
            raise Unobserved("No fresh visible patch of the plate after survey")

    def plate_seed(self, center):
        diff = np.subtract(center, self.station.plate_px)
        if np.linalg.norm(diff) <= 55:
            return (0.0, 0.0)
        if self.maps.survey_m_per_px is None:
            raise Unobserved("Moved plate needs a registered survey estimate")
        return tuple(map(float, np.asarray(self.maps.survey_m_per_px) @ diff))

    async def pick_pose(self, stage, pose, delta, roll=0.0, *, verify=True):
        if not self.camera.survey:
            return await self.pose(stage, pose, delta, roll, verify=verify)
        target = pickup_view(self.ctrl.goals, pose, delta, roll)
        return await self.pose(stage, target, verify=verify)

    def survey_seed(self, rim):
        if self.maps.bench_at_rim or not self.camera.survey:
            return self.offset(rim)
        if self.maps.survey_m_per_px is not None:
            diff = np.subtract(rim.center_px, self.station.rim.center_px)
            seed = tuple(map(float, np.asarray(self.maps.survey_m_per_px) @ diff))
            method = "Local image derivative from the recorded trajectory"
        else:
            seed = bench_seed(self.station.rim, rim)
            method = "Weak perspective with a 40 mm estimated radius"
        self.log.event(
            "survey",
            "initial_estimate",
            center_px=rim.center_px,
            seed_delta_m=seed,
            method=method,
            scope="Search only. Require wrist registration before delivery.",
        )
        return seed

    def offset(self, rim):
        ref = self.station.rim.center_px
        if self.fix is not None and math.dist(self.fix.rim_px, rim.center_px) <= 12:
            return (0.0, 0.0)
        if self.maps.bench_at_rim:
            return self.maps.bench_at_rim.offset(rim.center_px, ref)
        self.require(
            "Cup matches demonstrated location or needs measured registration",
            math.dist(rim.center_px, ref) <= 12,
            center_px=rim.center_px,
            reference_px=ref,
        )
        return (0.0, 0.0)

    def moved(self, old, new):
        plane = self.maps.bench_at_rim
        if plane:
            return SimpleDecisions.moved(
                plane.project(old.center_px), plane.project(new.center_px)
            )
        return math.dist(old.center_px, new.center_px) > 12

    async def pose(self, stage, reference, offset=(0.0, 0.0), roll=0.0, *, verify=True):
        self.ctrl.stage = stage
        with self.log.timed(stage, "planning"):
            action = translate(self.ctrl.goals, reference, offset, roll)
        frame = await self.step(stage, action)
        if verify:
            expected = tuple(
                a + b for a, b in zip(reference.held_tool_m, (*offset, 0), strict=True)
            )
            error = math.dist(self.ctrl.tool, expected)
            if stage == "carry_clear":
                # A higher settled tool clears the support. Check the horizontal
                # position and clearance separately, then inspect the held pill.
                xy_error = math.dist(self.ctrl.tool[:2], expected[:2])
                self.require(
                    "Transfer reaches the observed clearance",
                    xy_error <= 0.006 and self.ctrl.tool[2] >= expected[2] - 0.006,
                    expected_held_tool_m=expected,
                    observed_tool_m=self.ctrl.tool,
                    error_m=error,
                    xy_error_m=xy_error,
                )
            else:
                self.require(
                    "Measured tool matches the demonstrated view",
                    error <= 0.006,
                    expected_held_tool_m=expected,
                    observed_tool_m=self.ctrl.tool,
                    error_m=error,
                )
        return frame

    def count(self, frame, *, stage=None):
        stage = stage or self.ctrl.stage
        with self.log.timed(stage, "verification"):
            result = count_cup_pills(wrist(frame))
        self.log.event(
            stage,
            "contents",
            stamp_ns=frame.stamp_ns,
            status=result.status,
            visible=result.count,
            confidence=result.confidence,
            center_px=result.interior.center,
            radius_px=result.interior.radius_px,
            pills=[asdict(c) for c in result.candidates],
            complete=result.complete,
        )
        return result

    async def register_cup(self, rim, offset, *, loaded=False):
        s = self.station
        g = self.ctrl.goals
        survey = s.withdraw_confirm
        self.require("Survey includes a measured wrist pose", survey.held_q is not None)
        previous_error = math.inf
        for index in range(4):
            change = CupMove.from_offset(g, s.transfer_center, offset)
            proposed = change.goal(g, survey, survey=True)
            stage = ("reobserve_cup" if loaded else "survey_cup") + (
                "" if not index else f"_{index}"
            )
            view = await self.pose(stage, proposed, verify=False)
            if loaded:
                self.retained(view, "carry")
            q = tuple(self.ctrl.feedback.measured_joints)
            with self.log.timed(stage, "verification"):
                fit = detect_wrist_rim(
                    wrist(view),
                    radius_range=(0.70 * s.wrist_radius_px, 1.35 * s.wrist_radius_px),
                )
            self.log.event(
                stage,
                "wrist_rim",
                status=fit.status,
                center_px=fit.center,
                radius_px=fit.radius_px,
                supported_fraction=fit.supported_fraction,
                residual_px=fit.residual_px,
                confidence=fit.confidence,
                tool_m=self.ctrl.tool,
            )
            self.require("Wrist sees the cup rim", fit.status == "observed")
            residual = np.subtract(fit.center, s.wrist_rim_px)
            error = math.hypot(*residual)
            within = error <= 8 and abs(fit.radius_px - s.wrist_radius_px) <= 9
            if self.tools.required_model and not self.grasp_only:
                judgment = await self.evaluate(
                    stage + "_registration",
                    ("use_rim", "center_rim"),
                    {
                        "wrist_center_px": fit.center,
                        "wrist_radius_px": fit.radius_px,
                        "fit_residual_px": fit.residual_px,
                        "supported_fraction": fit.supported_fraction,
                        "center_error_px": error,
                        "radius_error_px": abs(fit.radius_px - s.wrist_radius_px),
                        "criteria": "Use the rim if center error is at most 8 px and radius error is at most 9 px. Otherwise center the view and remeasure. Ignore contents.",
                        "corrections_remaining": 3 - index,
                        "holding_pill": loaded,
                    },
                )
                self.require(
                    "Astra selected a supported rim operation",
                    within == (judgment == "use_rim"),
                )
                within = judgment == "use_rim"
            if within:
                verified = CupMove.from_survey(g, survey, q, survey.held_q)
                fixed = await self.fixed("survey_target")
                self.require(
                    "Cup stayed fixed while registering", not self.moved(rim, fixed)
                )
                self.fix = Fix(fixed.center_px, verified, fit.center, fit.radius_px, q)
                self.delivery_pose = verified.goal(g, s.transfer_center)
                self.inspection_pose = proposed
                self.log.event(
                    stage,
                    "registered",
                    **asdict(self.fix),
                    error_px=error,
                    transfer_goal_rad=self.delivery_pose.q,
                    expected_held_tool_m=self.delivery_pose.held_tool_m,
                )
                return view
            self.require(
                "Wrist registration converges",
                index < 3 and error + 0.25 < previous_error,
            )
            previous_error = error
            delta = image_shift(g, q, residual, 0.040 / fit.radius_px)
            offset = tuple(a + b for a, b in zip(offset, delta, strict=True))
            self.log.event(
                stage,
                "visual_correction",
                delta_m=delta,
                residual_px=residual.tolist(),
                source="Cup radius estimate and current camera pose. A fresh image must verify the correction.",
            )
        raise Unobserved("No registered cup pose")

    async def survey(self, rim, offset):
        # Registration uses the rim. Keep a reference image for the landing
        # check, but never use cup occupancy to decide whether to pick a pill.
        s = self.station
        await self.pose("survey_clear", s.return_clear, verify=False)
        self.survey_frame = await self.register_cup(rim, offset)
        self.log.event(
            "survey",
            "landing_reference",
            stamp_ns=self.survey_frame.stamp_ns,
            purpose="Compare after release only. Cup occupancy does not affect pickup.",
        )
        await self.leave_survey()

    async def leave_survey(self):
        s = self.station
        # The wrist covers the plate at survey_hover. Acquire the fresh
        # support position while the wrist is still over the cup.
        observed = await self.fixed("plate_search")
        self.require(
            "Selected cup still registered",
            self.fix is not None
            and math.dist(observed.center_px, self.fix.rim_px) <= 12,
        )
        self.require(
            "Purple support identified across views", len(self.support_views) >= 2
        )
        # At a low start the wrist can obscure the center of the plate.
        # Use the largest visible footprint for empty-hand acquisition. A
        # complete wrist view must still show the pill on its support.
        best = max(self.support_views, key=lambda p: p.visible_area_px)
        recent = self.support_views[-1]
        self.require(
            "Plate observations agree during survey",
            math.dist(best.center_px, recent.center_px) <= max(best.size_px) * 0.55,
        )
        self.pickup_delta = self.plate_seed(best.center_px)
        if self.pickup_delta != (0.0, 0.0):
            self.plate_anchor = best.center_px
        self.log.event(
            "plate_search",
            "search_goal",
            delta_m=self.pickup_delta,
            center_px=best.center_px,
            visible_area_px=best.visible_area_px,
            scope="Approximate search only. Register the visible pill in the wrist view.",
        )
        await self.pose("survey_return", s.return_clear, verify=False)
        await self.pose("survey_hover", s.return_hover, verify=False)

    def inspect(self, frame, *, held=False):
        with self.log.timed(self.ctrl.stage, "verification"):
            region = self.jaw_roi if held else None
            profile = "grip" if held or self.close_requested else "survey"
            pill = detect_wrist_pill(wrist(frame), roi=region, profile=profile)
            plate = detect_purple_plate(wrist(frame))
        self.log.event(
            self.ctrl.stage,
            "wrist",
            stamp_ns=frame.stamp_ns,
            roi=region,
            pill=asdict(pill),
            plate=asdict(plate),
        )
        return pill, plate

    async def center_candidate(self, frame):
        """Obtain an unclipped view above the support before rolling the wrist."""
        if not self.camera.survey or self.maps.wrist_at_align_center:
            return frame
        for index in range(3):
            pill, plate = self.inspect(frame)
            if plate.selected is not None:
                pill = plate_pills(pill, plate)
            if len(plate.candidates) != 1 or len(pill.candidates) > 1:
                return frame
            item = plate.candidates[0]
            if pill.selected is not None:
                hint = pill.selected
                residual = np.subtract(hint.center, (150, 121))
                scale = 0.026 / hint.length_px
                if plate.selected and math.hypot(*residual) <= 14:
                    return frame
            elif item.clipped:
                residual = np.subtract(item.center, (170, 103))
                scale = 0.026 / 60
            else:
                return frame
            if index == 2:
                return frame
            if self.tools.required_model and not self.grasp_only:
                decision = await self.evaluate(
                    "pill_view",
                    ("center_pill", "evaluate_grasp"),
                    {
                        "wrist_residual_px": residual.tolist(),
                        "support_clipped": item.clipped,
                        "pill": pill_measurements(pill),
                        "criteria": "Recenter the empty wrist for a clipped view or a pill offset exceeding 14 pixels from the survey center. Otherwise evaluate the grasp.",
                    },
                )
                if decision == "evaluate_grasp":
                    return frame
            change = image_shift(
                self.ctrl.goals, self.ctrl.feedback.measured_joints, residual, scale
            )
            self.pickup_delta = tuple(
                a + b for a, b in zip(self.pickup_delta, change, strict=True)
            )
            self.log.event(
                "align_center",
                "visual_correction",
                delta_m=change,
                residual_px=residual.tolist(),
                source="Empty-jaw search from the current wrist view",
            )
            frame = await self.pick_pose(
                f"align_view_{index}",
                self.station.align_center,
                self.pickup_delta,
                verify=False,
            )
        return frame

    async def locate(self, frame):
        for scan in range(2):
            pill, plate = self.inspect(frame)
            pill = plate_pills(pill, plate)
            candidates = pickup_choices(pill)
            if self.grasp_only:
                # Never turn a refused or stale selection into a return command.
                self.tools.stopped = True
                self.require(
                    "One or two complete capsules on the physical support",
                    bool(candidates) and len(candidates) == len(self.start_pills),
                )
            context = {
                "axis_view": "wrist",
                "candidates": [{"center_px": c.center} for c in candidates],
            }
            context.update(
                support_observed=plate.selected is not None,
                evidence="Wrist segmentation. Brown is the observed pill, purple is the plate. Estimate the long axis in this image.",
            )
            advice = await self.tools.choose(
                self.ctrl.stage,
                "pick_and_verify",
                context,
                alternatives=() if self.grasp_only else ("reobserve",),
                images={
                    "wrist": silhouette(wrist(frame), candidates),
                    **(
                        {"wrist_color": wrist(frame)}
                        if self.tools.required_model
                        else {}
                    ),
                },
            )
            if advice and advice.tool == "reobserve" and scan == 0:
                frame = await self.ctrl.observe("locate_repeat")
                continue
            if advice and advice.tool == "reobserve":
                self.log.event(
                    "locate",
                    "unresolved_candidate",
                    eligible=len(candidates),
                    plate_status=plate.status,
                    pill_status=pill.status,
                    reasons=pill.reasons,
                )
                raise Unobserved(
                    "Astra could not confirm an on-plate pill in either wrist view"
                )
            selected = pill.selected
            if advice and advice.candidate_index is not None:
                self.require(
                    "Valid candidate selection",
                    0 <= advice.candidate_index < len(candidates),
                )
                selected = candidates[advice.candidate_index]
            self.require(
                "Selected capsule is on the purple plate with clear finger paths",
                selected is not None
                and plate.selected is not None
                and math.dist(selected.center, plate.selected.center)
                < 0.45 * plate.selected.width_px
                and clear_pinch(wrist(frame), selected, candidates),
            )
            observed = Mark.measure(selected)
            if advice:
                self.require(
                    "Wrist orientation agrees with independent review",
                    advice.tool == "pick_and_verify"
                    and advice.axis_deg is not None
                    and SimpleDecisions.same_axis(observed.axis_deg, advice.axis_deg),
                )
            if advice and self.camera.survey:
                check = await self.ctrl.observe("confirm_candidate")
                fresh, current_plate = self.inspect(check)
                fresh = plate_pills(fresh, current_plate)
                current = pickup_choices(fresh)
                confirmed = confirm_selection(candidates, current, selected)
                self.require(
                    "Selected capsule and surroundings stayed clear and still during review",
                    check.stamp_ns > frame.stamp_ns
                    and current_plate.selected is not None
                    and confirmed is not None
                    and clear_pinch(wrist(check), confirmed, current)
                    and SimpleDecisions.same_axis(confirmed.axis_deg, advice.axis_deg),
                )
                observed = Mark.measure(confirmed)
                if self.grasp_only:
                    self.require(
                        "One independent Astra selection and no contradictory workspace observation",
                        advice.candidate_index is not None
                        and len(self.tools.replies) == 1
                        and advice.secondary_assessment["task_pill"]
                        in ("on_plate", "uncertain"),
                    )
            self.pair_selected = len(candidates) == 2
            plane = self.maps.wrist_at_align_center
            posture, roll = self.station.choose(
                observed, mapped=plane is not None, servo=self.camera.survey
            )
            offset = self.pickup_delta
            if plane:
                self.require(
                    "Wrist plane matches its calibrated pose", offset == (0.0, 0.0)
                )
                offset = plane.offset(observed.center_px, posture.centered.center_px)
            elif self.pair_selected and self.camera.survey:
                # Center the selected capsule before opening. Never let a
                # neighbor nearer the image center become the servo target.
                change = pill_shift(
                    self.ctrl.goals,
                    self.ctrl.feedback.measured_joints,
                    posture.centered,
                    observed,
                )
                offset = tuple(a + b for a, b in zip(offset, change, strict=True))
            if self.camera.survey:
                # A parallel jaw grasp is unchanged by a half turn. Prefer
                # a nearby wrist posture with some travel back toward neutral.
                nominal = (posture.roll or self.station.align_center).q[4]
                current = self.ctrl.feedback.measured_joints[4]
                roll = min(
                    (roll + i * math.pi for i in (-1, 0, 1)),
                    key=lambda r: (
                        (nominal + r - current) ** 2 + 0.2 * (nominal + r) ** 2
                    ),
                )
            self.log.event(
                self.ctrl.stage,
                "grasp_plan",
                observed=observed.model_dump(),
                reference=posture.centered.model_dump(),
                roll_correction_rad=roll,
                translation_m=offset,
                calibration="measured_plane" if plane else "demonstrated_image",
            )
            if self.grasp_only:
                self.tools.stopped = False
            return posture, roll, offset
        raise Unobserved("No verified pickup orientation")

    def approach_view(self, frame, reference, *, closing=False):
        pill, plate = self.inspect(frame)
        self.require("Support visible below the pill", plate.selected is not None)
        if self.pair_selected or pill.selected is None:
            if closing:
                # At contact the fingers hide the lower plate edge. Both
                # recorded grasps project past it. Require overlap plus
                # the calibrated pinch match in each pre-close view.
                left, top, right, bottom = plate.selected.bbox
                on_support = tuple(
                    c
                    for c in pill.candidates
                    if c.bbox[0] < right
                    and c.bbox[2] > left
                    and c.bbox[1] < bottom
                    and c.bbox[3] > top
                )
                candidates = pickup_choices(replace(pill, candidates=on_support))
            else:
                candidates = pickup_choices(plate_pills(pill, plate))
            matches = [
                item
                for item in candidates
                if reference.matches(
                    Mark.measure(item),
                    tolerance_px=reference.length_px * 0.35,
                    angle_deg=20,
                )
            ]
            self.require(
                "Only the selected capsule is at the expected pinch location",
                len(matches) == 1 and (self.pair_selected or len(candidates) == 1),
            )
            pill = replace(pill, status="observed", selected=matches[0], reasons=())
        self.require(
            "No cable or adjacent capsule in the finger paths",
            clear_pinch(wrist(frame), pill.selected, pill.candidates),
        )
        return pill, plate

    def aligned(self, frame, reference, *, tolerance=9):
        pill, plate = self.approach_view(frame, reference, closing=True)
        mark = Mark.measure(pill.selected)
        self.require(
            "Pill position and orientation match this stage",
            reference.matches(mark, tolerance_px=tolerance),
            expected=reference.model_dump(),
            observed=mark.model_dump(),
        )
        return pill, plate

    async def refine_grasp(self, frame, posture, reference, pose, delta, roll, stage):
        # Recenter using the wrist camera above the support. No second grip.
        if not self.camera.survey:
            self.aligned(frame, reference)
            return delta, roll
        previous = math.inf
        for index in range(3):
            pill, _ = self.approach_view(frame, reference)
            observed = Mark.measure(pill.selected)
            x, y = np.subtract(observed.center_px, reference.center_px)
            angle = math.remainder(reference.axis_deg - observed.axis_deg, 180)
            matches = reference.matches(observed, tolerance_px=6, angle_deg=10)
            if self.tools.required_model and not self.grasp_only:
                verdict = await self.evaluate(
                    stage + "_alignment",
                    ("advance_grasp", "adjust_grasp"),
                    {
                        "wrist_reference": reference.model_dump(),
                        "wrist_pill": observed.model_dump(),
                        "center_error_px": math.hypot(x, y),
                        "axis_error_deg": abs(angle),
                        "length_ratio": observed.length_px / reference.length_px,
                        "width_ratio": observed.width_px / reference.width_px,
                        "criteria": "Advance with open jaws only for center error at most 6 px, axis error at most 10 degrees, length ratio 0.8 to 1.2, and width ratio 0.75 to 1.25. Otherwise request a correction when possible.",
                        "corrections_remaining": 2 - index,
                    },
                )
                self.require(
                    "Astra alignment agrees with measured geometry",
                    matches == (verdict == "advance_grasp"),
                )
                matches = verdict == "advance_grasp"
            if matches:
                return delta, roll
            error = math.hypot(x, y, 0.5 * angle)
            self.require(
                "Approach alignment converges",
                index < 2 and error < previous,
                error_px=math.hypot(x, y),
                axis_delta_deg=angle,
            )
            previous = error
            step = pill_shift(
                self.ctrl.goals, self.ctrl.feedback.measured_joints, reference, observed
            )
            delta = tuple(a + b for a, b in zip(delta, step, strict=True))
            roll += math.radians(angle)
            self.log.event(
                stage,
                "visual_correction",
                delta_m=step,
                axis_delta_deg=angle,
                source="Approximate 26 mm pill length for the initial correction. Verify on the next image.",
            )
            frame = await self.pick_pose(
                f"{stage}_center_{index}", pose, delta, roll, verify=False
            )
        raise Unobserved("No verified pre-grasp view")

    def retained(self, frame, stage):
        current, plate = self.inspect(frame, held=True)
        evidence = compare_retention(
            self.closed,
            current,
            reference_plate=self.closed_plate,
            current_plate=plate,
            stage=stage,
        )
        self.log.event(self.ctrl.stage, "retention", **asdict(evidence))
        self.recent_retention.append(
            {
                "stage": stage,
                self.wrist_clock(): str(frame.stamp_ns),
                "held_pill": pill_measurements(current),
                "center_shift_px": evidence.center_shift_px,
                "axis_shift_deg": evidence.axis_shift_deg,
                "scale_ratio": evidence.scale_ratio,
                "support_separation_px": evidence.support_separation_px,
                "tool_rise_m": self.ctrl.tool[2] - self.closed_z,
            }
        )
        if evidence.consistent is False or current.status == "missing":
            self.outcome = Outcome.LOST if self.picked else Outcome.FAILED_PICKUP
        self.require("Pill remains between the fingers", evidence.consistent is True)
        if stage == "lift":
            self.require(
                "Pill clears the support during measured lift",
                evidence.support_separated is True
                and self.ctrl.tool[2] - self.closed_z >= 0.020,
                tool_rise_m=self.ctrl.tool[2] - self.closed_z,
            )
        return current

    async def pickup(self, initial):
        s = self.station
        # The initial image can have a clipped pill. Only center after finding
        # its support. Never close from this first sighting.
        _, plate = self.inspect(initial)
        self.require(
            "One purple support in the survey view",
            len(plate.candidates) == 1
            or (self.camera.survey and len(self.support_views) >= 2),
        )
        centered = await self.pick_pose(
            "align_center", s.align_center, self.pickup_delta
        )
        centered = await self.center_candidate(centered)
        observed, visible = self.inspect(centered)
        self.tools.completed(
            "locate_pill",
            complete_support=visible.selected is not None,
            detected_candidates=len(plate_pills(observed, visible).candidates),
        )
        posture, roll, delta = await self.locate(centered)
        if posture.roll or abs(roll) > math.radians(2) or delta != (0.0, 0.0):
            await self.pick_pose(
                "align_roll", posture.roll or s.align_center, delta, roll
            )
        opened = await self.step("open", s.open.action())
        delta, roll = await self.refine_grasp(
            opened,
            posture,
            posture.aligned,
            posture.roll or s.align_center,
            delta,
            roll,
            "open",
        )
        approach = await self.pick_pose("approach", posture.approach, delta, roll)
        delta, roll = await self.refine_grasp(
            approach,
            posture,
            posture.approached,
            posture.approach,
            delta,
            roll,
            "approach",
        )
        lowered = await self.pick_pose("lower_grip", posture.lower_grip, delta, roll)
        first, _ = self.aligned(lowered, posture.closing, tolerance=7)
        final = await self.ctrl.observe("before_close")
        second, _ = self.aligned(final, posture.closing, tolerance=7)
        if self.tools.required_model and not self.grasp_only:
            await self.evaluate(
                "before_close",
                ("close_once",),
                {
                    "first_wrist": pill_measurements(first),
                    "second_wrist": pill_measurements(second),
                    "reference": posture.closing.model_dump(),
                    "open_jaw_reference": s.open.opening,
                    "criteria": "Confirm a brown capsule at the taught open-jaw pinch location on the purple support in both observations. This is the only close. A hidden plate in the external view is expected near contact.",
                },
                images={"previous_wrist": wrist(lowered)},
            )
        if self.tools.required_model:
            final = await self.ctrl.observe("close_reviewed")
            self.aligned(final, posture.closing, tolerance=7)
        self.require(
            "Jaw still open at the pickup pose",
            SimpleDecisions.jaw_opened(
                s.open.opening, self.ctrl.feedback.gripper_opening
            ),
        )
        self.closing_reference = posture.closing
        closed = await self.step("close", s.close.action())
        self.closed_z = self.ctrl.tool[2]
        if self.pair_selected:
            self.jaw_roi = grip_region(posture.held)
        self.closed, self.closed_plate = self.inspect(closed, held=self.pair_selected)
        self.require(
            "Pill visible in the closed fingers",
            self.closed.selected is not None
            and posture.held.matches(Mark.measure(self.closed.selected)),
        )
        self.jaw_roi = grip_region(Mark.measure(self.closed.selected))
        if self.tools.required_model and not self.grasp_only:
            await self.evaluate(
                "after_close",
                ("test_lift",),
                {
                    "wrist_closed": pill_measurements(self.closed),
                    "reference": posture.held.model_dump(),
                    "jaw_region_px": self.jaw_roi,
                    "criteria": "Confirm that the brown pill is visible between the fingers. Lift for verification only. Jaw state alone cannot establish a pickup.",
                },
                images={"open_wrist": wrist(final)},
            )
        if self.tools.required_model:
            self.retained(await self.ctrl.observe("close_confirmed"), "close")
        lifted = await self.pick_pose("lift_check", posture.lift_check, delta, roll)
        self.retained(lifted, "lift")
        rim = await self.fixed("after_lift_check", check_support=True)
        repeat = await self.ctrl.observe("lift_retained", span_ns=80_000_000)
        self.retained(repeat, "lift")
        await self.select(
            "transfer_to_cup",
            {
                "wrist_observations": self.recent_retention[-2:],
                "cup": cup_measurements(rim),
                "criteria": "Evaluate pickup from the two wrist measurements. Require measured lift of at least 0.020 m, at least 10 px motion relative to the support, and a consistent capsule between the fingers. Only then approve transfer.",
                "plate_on_table": True
                if self.support_seen
                else "external view occluded, wrist separation verified twice; confirm again over cup",
                "cup_visible": True,
                "refresh_target_during_transfer": True,
            },
        )
        if self.tools.driver and self.camera.survey:
            self.retained(await self.ctrl.observe("lift_reviewed"), "lift")
        self.picked = True
        self.tools.completed(
            "pick_and_verify", lift_and_retention=True, support_separate=True
        )
        return rim

    async def transport(self, rim):
        s = self.station
        carry = await self.pose("carry_clear", s.carry_clear)
        self.retained(carry, "carry")
        if self.camera.survey:
            rim = await self.fixed("carry_target", check_support=True)
        for index in range(2):
            moved = bool(self.fix and math.dist(self.fix.rim_px, rim.center_px) > 12)
            if self.tools.required_model and not self.grasp_only:
                decision = await self.evaluate(
                    "carry",
                    ("approach_cup", "register_again"),
                    {
                        "current_rim": cup_measurements(rim),
                        "registered_rim_px": self.fix.rim_px,
                        "movement_px": math.dist(self.fix.rim_px, rim.center_px),
                        "retention": self.recent_retention[-1],
                        "criteria": "Confirm retention and approach the cup if the external center is within 12 pixels of the registered position. Request registration again for a larger movement.",
                    },
                )
                self.require(
                    "Astra evaluated the current target displacement",
                    moved == (decision == "register_again"),
                )
                moved = decision == "register_again"
                self.retained(await self.ctrl.observe("carry_reviewed"), "carry")
            if moved:
                await self.register_cup(rim, self.survey_seed(rim), loaded=True)
            delta = self.offset(rim)
            transfer = await self.pose(
                "transfer_center" if index == 0 else "reposition",
                self.delivery_pose,
                delta,
            )
            self.retained(transfer, "carry")
            candidate = await self.fixed("before_release", check_support=True)
            frame = await self.ctrl.observe("before_release")
            held = self.retained(frame, "pre_release")
            if not self.moved(rim, candidate):
                self.tools.completed(
                    "transfer_to_cup",
                    stationary=True,
                    retained=True,
                    target_refreshed=True,
                )
                await self.select(
                    "release_and_verify",
                    {
                        "current_rim": cup_measurements(candidate),
                        "prior_rim": cup_measurements(rim),
                        "retention": self.recent_retention[-2:],
                        "criteria": "Evaluate actual held-state feedback, retention and the two fresh rim observations before authorizing one stationary jaw release. A partly occluded rim can be registered across both views.",
                        "released": False,
                        "verify_fresh_landing": True,
                    },
                )
                if self.tools.driver and self.camera.survey:
                    candidate = await self.fixed("release_target", check_support=True)
                    frame = await self.ctrl.observe("release_hold")
                    held = self.retained(frame, "pre_release")
            if not self.moved(rim, candidate):
                self.offset(candidate)
                self.committed = candidate
                self.log.event(
                    "before_release",
                    "commit",
                    target_px=candidate.center_px,
                    held_stamp_ns=frame.stamp_ns,
                    held_tool_m=self.ctrl.tool,
                    offset_m=delta,
                )
                return frame, Mark.measure(held.selected), delta
            self.require(
                "Cup stopped moving before release",
                index == 0
                and (self.camera.survey or self.maps.bench_at_rim is not None),
            )
            delta = self.survey_seed(candidate)
            self.log.event(
                "before_release",
                "replan",
                previous_px=rim.center_px,
                current_px=candidate.center_px,
                offset_m=delta,
            )
            rim = candidate
        raise Unobserved("Target not stationary")

    async def drop(self, frame, held, delta):
        s = self.station
        before = tuple(self.ctrl.feedback.measured_joints)
        await self.camera.begin()
        try:
            released = await self.step("release", s.release.action())
        finally:
            stamps, sequence = await self.camera.finish()
        after = tuple(self.ctrl.feedback.measured_joints)
        with self.log.timed("release", "verification"):
            self.entry = detect_descent(sequence, self.committed)
            coverage = (
                grip_coverage(wrist(frame), held),
                grip_coverage(wrist(released), held),
            )
        self.log.event(
            "release",
            "entry",
            **asdict(self.entry),
            frame_count=len(stamps),
            **{
                (
                    getattr(self.camera, "release_clock", "rua_capture_ns")
                    if getattr(self.camera, "name", None)
                    else "host_pts_ns"
                ): [stamps[p[0]] for p in self.entry.track_px]
            },
            grip_coverage=coverage,
        )
        self.require(
            "Stationary jaw release and cleared fingers",
            math.dist(before, after) <= 0.01
            and coverage[0] > 0.65
            and coverage[1] < 0.2,
            before_rad=before,
            after_rad=after,
        )
        self.released = True
        if self.tools.required_model and not self.grasp_only:
            await self.evaluate(
                "release_check",
                ("inspect_landing",),
                {
                    "joint_change_norm_rad": math.dist(before, after),
                    "grip_dark_fraction_before_after": coverage,
                    "descent": asdict(self.entry),
                    "criteria": "Check stationary release and empty fingers using the jaw images and decreased dark coverage. Withdraw for observation even if landing is uncertain. Do not infer a hit from release alone.",
                },
                images={"wrist_before_release": wrist(frame)},
            )
        if self.survey_frame is not None:
            self.before = self.count(self.survey_frame, stage="landing_reference")
        try:
            post = await self.fixed("after_release")
            changed = self.moved(self.committed, post)
        except Unobserved as exc:
            self.log.event("after_release", "target_unverified", reason=str(exc))
            changed = None
        if changed:
            self.outcome = Outcome.MOVED
        view = await self.pose("withdraw_confirm", self.inspection_pose, delta)
        a = self.count(view)
        middle = await self.ctrl.observe("before_restore", span_ns=80_000_000)
        b = self.count(middle)
        restored = await self.step(
            "restore",
            JobGripper(
                gripper_opening=self.original_opening, max_joint_speed=s.restore_speed
            ),
        )
        c = self.count(restored)
        self.require(
            "Starting jaw opening restored",
            SimpleDecisions.jaw_opened(
                self.original_opening, self.ctrl.feedback.gripper_opening
            ),
        )
        # Receipt times cannot measure the interval between exposures.
        timed = not getattr(self.camera, "settled_wrist", False)
        stable = (
            timed
            and restored.stamp_ns - view.stamp_ns >= 150_000_000
            and all(
                contents_match(x, y) or same_cup_view(x, y)
                for x, y in ((a, b), (b, c), (a, c))
            )
        )
        if stable and not (
            contents_match(a, b) and contents_match(b, c) and contents_match(a, c)
        ):
            c = replace(c, count=None, status="low_confidence")
        self.stable = stable
        self.tools.completed(
            "release_and_verify",
            released=True,
            descent=self.entry.status,
            stable=stable,
            observed_count=c.count,
        )
        landing = compare_landing(
            self.before,
            c,
            withdrawn=True,
            entry_observed=self.entry.status == "descent_observed",
        )
        self.visible_count = c.count
        if self.tools.required_model and not self.grasp_only:
            self.model_verdict = await self.evaluate(
                "landing",
                ("placed", "unverified", "target_moved"),
                {
                    "target_moved": changed,
                    "descent": asdict(self.entry),
                    "fixed_rim_at_release": cup_measurements(self.committed),
                    "settled_span_ms": (restored.stamp_ns - view.stamp_ns) / 1e6,
                    "stable_visible_contents": stable,
                    "visible_change": landing.visible_count_change,
                    "comparison": landing.reasons,
                    "criteria": "Compare before and after masks and wrist evidence. Existing pills are allowed. Require a new arrival, independently observed descent, stable observations for at least 150 ms and an unchanged target to report placed. Otherwise report unverified or target_moved. All three finish with normal empty return.",
                },
                images=landing_images(self.before, c),
            )
            if self.model_verdict == "target_moved":
                self.outcome = Outcome.MOVED
        if (
            changed is False
            and stable
            and landing.landed is True
            and (
                (self.grasp_only and self.entry.status == "descent_observed")
                or not self.tools.required_model
                or self.model_verdict == "placed"
            )
        ):
            self.outcome = Outcome.PLACED
            self.landing_verified = True
        self.log.event(
            "landing",
            "placement_evidence",
            stable=stable,
            span_ns=restored.stamp_ns - view.stamp_ns if timed else None,
            before_count=self.before.count if self.before else None,
            after_count=c.count,
            target_moved=changed,
            **asdict(landing),
        )
        await self.pose("return_clear", s.return_clear, verify=False)
        await self.pose("return_hover", s.return_hover)
        self.home_ready = True

    async def select(self, tool, evidence):
        if self.grasp_only:
            if tool not in (
                "survey_cup",
                "locate_pill",
                "transfer_to_cup",
                "release_and_verify",
            ):
                raise Unobserved("No local verification for the requested task")
            self.log.event(self.ctrl.stage, "local_selection", task=tool)
            return
        choice = await self.tools.choose(self.ctrl.stage, tool, evidence)
        if not choice or choice.tool == tool:
            return
        if not self.camera.survey:
            raise Unobserved("No unused archive frame for a requested reobservation")
        image = await self.ctrl.observe(tool + "_reobserve")
        if self.picked:
            self.retained(image, "carry")
        current = await self.fixed(tool + "_reobserve")
        choice = await self.tools.choose(
            self.ctrl.stage,
            tool,
            {**evidence, "new_sample": True, "target_visible": current.usable},
        )
        self.require("New observation resolves uncertainty", choice.tool == tool)

    async def reset_to_upright(self):
        """Start each survey from the same recorded five-joint configuration."""
        ref = self.upright
        before = self.ctrl.feedback
        matched = ref.matches(before)
        self.log.event(
            "reset",
            "reset_plan",
            already_upright=matched,
            current=telemetry(before),
            reference=asdict(ref),
            return_kind=self.return_kind,
        )
        if not matched:
            self.require(
                "Empty jaw matches the upright reference",
                SimpleDecisions.jaw_opened(ref.jaw_normalized, before.gripper_opening),
            )
            if self.grasp_only:
                await self.ctrl.observe("reset_confirmed")
                current = self.ctrl.feedback
                self.require(
                    "Empty start stayed fixed before reset",
                    SimpleDecisions.pose(
                        before.measured_joints, current.measured_joints
                    )
                    and SimpleDecisions.jaw_opened(
                        ref.jaw_normalized, current.gripper_opening
                    ),
                )
            else:
                choice = await self.tools.choose(
                    "reset",
                    "reset_to_upright",
                    {
                        "target_joints_rad": ref.joints_rad,
                        "target_tool_m": ref.tool_m,
                        "operator_confirmed_empty": True,
                        "return_pose": self.return_kind,
                        "criteria": "Approve one empty-arm move to the calibrated upright pose before survey. Keep the jaw unchanged. The wrist may face away from the work surface. Stop if the observed state conflicts with the empty start.",
                    },
                    alternatives=(),
                )
                self.require(
                    "Astra approved the upright reset",
                    choice.tool == "reset_to_upright",
                )
            await self.step("reset_upright", ref.action())
            self.reset_moved = True
        # Whether RUA had to move or not, only fresh measurements count.
        await self.ctrl.observe("upright_check")
        sample = self.ctrl.feedback
        self.require(
            "RUA reached the recorded upright pose",
            ref.matches(sample),
            measured=telemetry(sample),
            target_tool_m=ref.tool_m,
        )
        if not self.grasp_only:
            await self.evaluate(
                "upright_check",
                ("confirm_upright",),
                {
                    "target_joints_rad": ref.joints_rad,
                    "target_tool_m": ref.tool_m,
                    "target_jaw_normalized": ref.jaw_normalized,
                    "motion_needed": self.reset_moved,
                    "return_pose": self.return_kind,
                    "criteria": "Confirm RUA reports a stationary empty upright start matching the recorded pose. The wrist faces upwards. Use RUA for pose and the secondary camera for the workspace. This is not pickup or landing evidence.",
                },
            )
        await self.ctrl.observe("upright_confirmed")
        self.require(
            "Upright pose remains stable after review",
            ref.matches(self.ctrl.feedback),
        )
        self.empty_route.clear()
        self.reset_verified = True
        self.log.event(
            "reset",
            "reset_verified",
            moved=self.reset_moved,
            measured=telemetry(self.ctrl.feedback),
            command_id=self.log.last_id,
        )

    async def execute(self):
        await self.ctrl.observe("start")
        self.original_opening = self.ctrl.feedback.gripper_opening
        if self.upright:
            await self.reset_to_upright()
        initial = await self.fixed("initial")
        await self.select(
            "survey_cup",
            {
                "fresh_registered_view": True,
                "fixed_rim": cup_measurements(initial),
                "selected_cup_visible": True,
                "empty_jaws": True,
                "survey_required": True,
                "previous_location_valid": False,
                "occupied_cup_allowed": True,
            },
        )
        if self.camera.survey and self.tools.driver:
            initial = await self.fixed("survey_start")
        offset = self.survey_seed(initial)
        locate = await self.pose("locate", self.station.locate)
        if self.camera.survey:
            await self.survey(initial, offset)
            locate = self.ctrl.frame
        else:
            self.log.event(
                "survey",
                "archive_gap",
                reason="No same-run wrist view inside cup before pickup",
            )
        return await self.place_from_survey(initial, locate)

    async def place_from_survey(self, initial, locate):
        self.tools.completed(
            "survey_cup",
            selected_rim_observed=True,
            occupied_cup_allowed=True,
        )
        await self.select(
            "locate_pill",
            {
                "empty_jaws": True,
                "survey_complete": True,
                "fixed_rim": cup_measurements(self.target),
                "plate_center_px": self.plate_anchor,
                "wrist_view_requested": "Find the pill on the purple plate before grasping.",
            },
        )
        current = await self.pickup(locate)
        if self.moved(initial, current):
            self.log.event(
                "lift_check",
                "replan",
                previous_px=initial.center_px,
                current_px=current.center_px,
            )
        frame, held, delta = await self.transport(current)
        await self.drop(frame, held, delta)
        return self.outcome

    def report(self):
        return {
            "outcome": self.outcome,
            "final_stage": self.ctrl.stage,
            "pick_verified": self.picked,
            "reset_verified": self.reset_verified,
            "reset_moved": self.reset_moved,
            "release_verified": self.released,
            "landing_verified": self.landing_verified,
            "ready_for_normal_return": self.home_ready,
            "committed_target_px": self.committed.center_px if self.committed else None,
            "observed_descent": self.entry.status if self.entry else None,
            "before_count": self.before.count if self.before else None,
            "after_count": self.visible_count,
            "contents_stable": self.stable,
            "astra_landing_verdict": self.model_verdict,
            "grasp_only": self.grasp_only,
            "secondary_assessments": len(self.tools.assessments),
            "replans": self.log.counts["replan"],
            "landing_error_m": None,
            "correction_applied": False,
        }
