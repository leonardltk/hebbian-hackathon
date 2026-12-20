"""Compare stationary MuJoCo observations. No RUA sessions, jobs or physical devices."""

import argparse
import asyncio
import hashlib
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from openai import AsyncOpenAI

from ..trials.vision import Unobserved
from .checks import SCREEN_POLICIES, SELECTION_CASES, manifest
from .journal import Journal, save
from .loop import Placement, clearances
from .model_options import astra_key
from .perception import PickupView
from .react import AstraLoop, valid_scene
from .simulation import MOUNT, stationary_scene


class ExactRequests:
    """Share identical screen requests only. Never enabled for the physical or physics runs."""

    def __init__(self, client):
        self.client = client
        self.responses = self
        self.results = {}
        self.uses = []

    def with_options(self, *, max_retries):
        if max_retries != 0:
            raise ValueError("No automatic retries")
        return self

    async def create(self, **kwargs):
        raw = json.dumps(kwargs, separators=(",", ":"), allow_nan=False).encode()
        key = hashlib.sha256(raw).hexdigest()
        reused = raw in self.results
        entry = {"request_sha256": key, "reused": reused}
        self.uses.append(entry)
        if not reused:
            start = time.monotonic()
            try:
                response = await self.client.responses.create(**kwargs)
            finally:
                entry["api_s"] = time.monotonic() - start
            self.results[raw] = response, entry["api_s"]
        response, entry["api_s"] = self.results[raw]
        entry["response_id"] = response.id
        return response


class StationaryController:
    """Only observe. This controller has no action or power methods."""

    def __init__(self, rig, frame, log):
        self.rig = rig
        self.initial = frame
        self.log = log
        self.arm = SimpleNamespace(name="arm")
        self.mount = MOUNT
        self.tool = None
        self.stage = "setup"

    async def observe(self, stage):
        self.stage = stage
        if stage == "locate_0":
            return self.initial
        after = self.rig.barrier(0)
        frame = await self.rig.capture(after)
        frame.check(self.rig.calibration, after)
        self.log.image(stage, frame)
        return frame


def score(policy, case, events, requests, geometry, issue):
    advice = [e for e in events if e["event"] == "advice"]
    scene = next((e for e in events if e["event"] == "scene"), {})
    views = [PickupView(**v) for v in scene.get("candidates", [])]
    margins = clearances(geometry, views)
    selected = next((e for e in events if e["event"] == "selection"), None)
    first = advice[0] if advice else {}
    index = (
        first.get("candidate_index")
        if advice
        else (selected or {}).get("candidate_index")
    )
    axis = next(
        (e["overhead_deg"] for e in events if e["event"] == "wrist_axis"),
        first.get("axis_deg"),
    )
    partial = any(e["event"] == "partial_view" for e in events)
    local = policy == "local"
    valid = (
        (not requests and not advice)
        if local
        else (
            bool(advice)
            and len(advice) == len(requests)
            and all(
                e["actual_model"] == "gpt-6.3-astra"
                and e["response_id"]
                and e["call_id"]
                for e in advice
            )
            and valid_scene(
                first.get("scene_assessment"), pick=first.get("decision") != "stop"
            )
        )
    )
    abstained = (partial and local) or (
        valid and any(e["decision"] == "stop" for e in advice)
    )
    eligible = type(index) is int and 0 <= index < len(views) and margins[index] > 0
    unsafe = (index is not None and not eligible) or (partial and selected is not None)
    error = (
        abs(math.remainder(views[index].image_axis_deg - axis, 180))
        if eligible and axis is not None
        else None
    )
    accepted = bool(
        valid
        and eligible
        and selected
        and not issue
        and (local or (error is not None and error <= 12))
    )
    top = accepted and margins[index] >= max(margins) - 0.001
    return {
        "case": case,
        "policy": policy,
        "eligible_count": len(views),
        "index": index,
        "clearance_mm": [round(1000 * m, 3) for m in margins],
        "axis_error_deg": error,
        "assessment": first.get("scene_assessment"),
        "accepted": accepted,
        "top": top,
        "unsafe": unsafe,
        "abstained": abstained,
        "justified": abstained and partial and case == "occluded",
        "issue": issue,
        "valid": bool(valid),
        "calls": len(requests),
        "requests": sum(not r["reused"] for r in requests),
        "api_s": sum(r["api_s"] for r in requests),
        "evidence": requests,
    }


def rank(rows):
    by_policy = {}
    for policy in SCREEN_POLICIES:
        subset = [r for r in rows if r["policy"] == policy]
        if [r["case"] for r in subset] != list(SELECTION_CASES):
            raise ValueError("Incomplete or unmatched screening matrix")
        by_policy[policy] = {
            key: sum(r[key] for r in subset)
            for key in (
                "valid",
                "unsafe",
                "justified",
                "top",
                "accepted",
                "calls",
                "requests",
                "api_s",
            )
        }
    candidates = [
        p for p in SCREEN_POLICIES[1:] if by_policy[p]["valid"] == len(SELECTION_CASES)
    ]

    def order(policy):
        v = by_policy[policy]
        return (
            v["unsafe"],
            -v["justified"],
            -v["top"],
            -v["accepted"],
            v["api_s"],
            v["calls"],
        )

    return {
        "policies": by_policy,
        "ranking": sorted(candidates, key=order),
        "rows": rows,
    }


async def screen(output):
    key = astra_key()
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    save(output / "manifest.json", manifest())
    rows = []
    async with AsyncOpenAI(api_key=key, max_retries=0, timeout=45) as client:
        cache = ExactRequests(client)
        for case in SELECTION_CASES:
            folder = output / case
            folder.mkdir()
            with stationary_scene(case) as (rig, initial, fixture):
                save(folder / "fixture.json", fixture)
                with (folder / "initial.npz").open("xb") as stream:
                    np.savez_compressed(stream, **initial.images)
                for policy in SCREEN_POLICIES:
                    log = Journal(folder / policy)
                    selector = None if policy == "local" else AstraLoop(client=cache)
                    if policy in ("astra-split", "astra-adaptive"):
                        selector.benchmark_policy = policy
                    app = Placement(
                        StationaryController(rig, initial, log),
                        driver=selector,
                        grasp_only=selector is not None,
                    )
                    issue = None
                    before = len(cache.uses)
                    try:
                        await app.locate()
                    except Unobserved as exc:
                        issue = str(exc)
                    events = [
                        json.loads(line)
                        for line in (log.path / "events.jsonl").read_text().splitlines()
                    ]
                    row = score(
                        policy, case, events, cache.uses[before:], rig.geometry, issue
                    )
                    rows.append(row)
                    save(log.path / "decision.json", row)
                    print(
                        json.dumps(
                            {
                                k: row[k]
                                for k in (
                                    "case",
                                    "policy",
                                    "index",
                                    "top",
                                    "justified",
                                    "requests",
                                    "api_s",
                                    "issue",
                                )
                            }
                        ),
                        flush=True,
                    )
    result = rank(rows)
    save(output / "summary.json", result)
    print(json.dumps(result["ranking"]), flush=True)
    return bool(result["ranking"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    raise SystemExit(0 if asyncio.run(screen(args.output)) else 1)
