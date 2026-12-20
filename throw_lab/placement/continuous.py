"""Shared idle wait and continuation checks for supervised, autonomous placement."""

import asyncio
import math

from .bench_evidence import BENCH_MODEL


async def wait_for_pill(ready, refresh, *, pause_s=5.0):
    """Poll local observations. A fault propagates to the caller and ends the wait."""
    while not await ready():
        await asyncio.sleep(pause_s)
        await refresh()


def next_cycle(result, *, full_driver=False):
    """Return the verified park reference, or prohibit another cycle."""
    joints = result.get("parked_joints_rad")
    if not (
        result.get("parked") is True
        and result.get("park_command")
        and result.get("return_kind")
        and joints
        and len(joints) == 5
        and all(math.isfinite(q) for q in joints)
        and result.get("last_observed_mode") == "disabled"
        and result.get("jobs", 0) > 0
        and result["jobs"] == result.get("verified_jobs")
        and result.get("outcome") == "placed"
        and result.get("pick_verified") is True
        and result.get("release_verified") is True
        and result.get("landing_verified") is True
        and not result.get("issue")
        and not result.get("task_issue")
        and not result.get("cancelled")
        and not result.get("unknown_command")
        and not result.get("needs_operator_review")
        and not result.get("retries")
    ):
        return None
    if full_driver:
        if result.get("astra_landing_verdict") != "placed":
            return None
    elif result.get("reviews") != 1 or result.get("runtime_models") != [BENCH_MODEL]:
        return None
    return {
        "command": result["park_command"],
        "joints_rad": joints,
        "kind": result["return_kind"],
    }
