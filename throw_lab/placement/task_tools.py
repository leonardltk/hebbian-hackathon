"""Bind Astra task calls to the current verified RUA acquisition and journal."""

import numpy as np

from ..trials.vision import Unobserved
from .react import valid_scene


def silhouette(rgb, candidates):
    """Export only segmented pixels, without the room, faces or raw photographs."""
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    out = np.full_like(rgb, 235)
    plate = (r > g + 17) & (b > g + 13) & (b >= r * 0.68) & (b < r * 1.35)
    out[plate] = [150, 80, 160]
    for candidate in candidates:
        left, top, right, bottom = candidate.bbox
        area = np.s_[top:bottom, left:right]
        dark = (g[area] < 45) & (r[area] > g[area])
        out[area][dark] = [70, 32, 16]
    return out


class TaskTools:
    def __init__(self, driver, log, *, replay=False, simulation=False, telemetry=None):
        if replay and simulation:
            raise ValueError("Replay and live simulation are distinct sources")
        self.simulation = simulation
        self.driver = driver
        self.log = log
        self.replay = replay
        self.history = []
        self.stopped = False
        self.telemetry = telemetry
        self.required_model = None
        self.acquire_views = None
        self.last_exposure = None
        self.assessments = []
        self.replies = set()
        self.grasp_only = False
        self.grasp_requested = False
        # These policies exist only in the isolated simulator benchmark.
        self.benchmark = (
            getattr(driver, "benchmark_policy", None) if simulation else None
        )
        self.wrist_pending = False

    async def choose(
        self, stage, tool, context, *, images=None, alternatives=("reobserve",)
    ):
        """The caller must obtain a fresh observation after a reobserve call."""
        wrist = tool == "measure_orientation"
        if self.grasp_only:
            first = (
                "select_candidate"
                if self.benchmark == "astra-split"
                else "pick_and_verify"
            )
            admissible = (
                self.wrist_pending and wrist if self.grasp_requested else tool == first
            )
            if (
                not admissible
                or alternatives
                or (wrist and self.stopped)
                or not self.driver
            ):
                self.stopped = True
                raise Unobserved("Only one Astra grasp request is allowed")
            # Consume the request even if the camera, network or validation fails.
            self.grasp_requested = True
            self.wrist_pending = False
        if not self.driver:
            if self.required_model:
                raise Unobserved("Astra is required for bench decisions")
            return None
        allowed = (tool, *alternatives, "stop")
        evidence = {
            "task": (
                "Pick up one capsule from the raised support and drop it into the selected cup once."
                if self.simulation
                else "Pick up one brown capsule from the purple plate and drop it into the selected burgundy cup once. The cup can already contain pills. Verify the new arrival separately."
            ),
            "mode": (
                "closed-loop MuJoCo simulation via the RUA controller, no physical execution"
                if self.simulation
                else "offline replay of recorded observations, no physical execution"
                if self.replay
                else "supervised stationary placement"
            ),
            "verified_prior_tools": list(self.history),
            "current_observation": context,
            "next_available_task": tool,
            "candidates": context.get("candidates", []),
        }
        if self.grasp_only and not wrist:
            evidence["assess_scene"] = True
        if wrist:
            # The centered image is sufficient. Do not send earlier predictions.
            evidence["verified_prior_tools"] = []
        if self.telemetry:
            evidence["rua_report"] = self.telemetry()
        if self.required_model:
            if not self.acquire_views:
                raise Unobserved("Astra requires the selected secondary camera")
            images, exposure = await self.acquire_views(stage, images or {})
            clock = (
                "received_monotonic_ns"
                if exposure and "received_monotonic_ns" in exposure
                else "captured_at_unix_ns"
                if exposure and "camera" in exposure
                else "host_pts_ns"
            )
            if (
                "secondary_camera" not in images
                or not exposure
                or (
                    self.last_exposure
                    and (
                        exposure["index"] <= self.last_exposure["index"]
                        or clock not in self.last_exposure
                        or exposure[clock] <= self.last_exposure[clock]
                    )
                )
            ):
                raise Unobserved("No fresh secondary image for Astra")
            self.last_exposure = exposure
            evidence["secondary_camera_required"] = True
            evidence["secondary_camera"] = exposure
            evidence["image_names"] = list(images)
        if alternatives != ("reobserve",):
            evidence.pop("next_available_task")
            evidence["evaluation"] = stage
        with self.log.timed(stage, "inference"):
            choice = await self.driver.choose(allowed, evidence, images or {})
        self.log.event(
            stage,
            "advice",
            reason=tool,
            decision=choice.tool,
            actual_model=choice.actual_model,
            response_id=choice.response_id,
            call_id=choice.call_id,
            axis_deg=choice.axis_deg,
            candidate_index=choice.candidate_index,
            secondary_assessment=choice.secondary_assessment,
            scene_assessment=choice.scene_assessment,
            context=evidence,
        )
        if (
            self.grasp_only
            and not wrist
            and not valid_scene(
                choice.scene_assessment,
                pick=choice.tool in ("pick_and_verify", "select_candidate"),
            )
        ):
            self.stopped = True
            raise Unobserved("Missing or unsafe single-call scene assessment")
        if self.required_model and (
            choice.actual_model != self.required_model
            or not choice.response_id
            or not choice.call_id
            or not choice.secondary_assessment
            or choice.response_id in self.replies
        ):
            self.stopped = True
            raise Unobserved(
                "Missing or unexpected Astra 6.3 response. No fallback decision."
            )
        self.replies.add(choice.response_id)
        if choice.secondary_assessment:
            self.assessments.append(choice.secondary_assessment)
        if choice.tool not in allowed or choice.tool == "stop":
            self.stopped = True
            raise Unobserved("Astra did not select a verified next step")
        self.wrist_pending = (
            self.grasp_only
            and self.benchmark in ("astra-split", "astra-adaptive")
            and not wrist
        )
        return choice

    def completed(self, tool, **verified):
        if not self.driver:
            return
        result = {"tool": tool, **verified}
        self.history.append(result)
        self.log.event(tool, "tool_result", **result)
