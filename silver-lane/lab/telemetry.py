"""Read the current RUA observation without consuming a backlogged event stream."""

import asyncio
import time

from hebbian_rua import RuaClient
from hebbian_rua.client.contract.server_api import ObservationRequest

from cup_tracker.feed import SERIAL, WORKSPACE, require
from silver_lane import INVENTORY, ARM_ID, ROBOT, ROLE


class BenchClient(RuaClient):
    """One in-flight state request shared by the monitor and console.

    Local copies last at most 100 ms. Callers still check the original server
    sample timestamp, never a fresh local timestamp for an old sample.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._reading = asyncio.Lock()
        self._sample = None
        self._arrived = 0
        self._request = ObservationRequest(arms=[ROLE])

        self._last_bound = None

    async def state(self):
        async with self._reading:
            if self._sample is None or time.monotonic() - self._arrived >= 0.1:
                await self._pair()
            return self._sample

    async def inventory_state(self):
        """Admission needs a current inventory even on a cache hit."""
        async with self._reading:
            return await self._pair()

    async def uncached_state(self):
        """Resume already measured inventory. Never publish a raw read in the cache."""
        async with self._reading:
            self._sample = None
            return await self._capture()

    async def _capture(self):
        result = (
            await asyncio.wait_for(self.capture_observation(self._request), 1.4)
        ).root
        require(result.status == "observation_captured", "No current SDK observation")
        state = result.state
        require(
            state.robot == SERIAL
            and len(state.arms) == 1
            and state.arms[0].arm == ROLE,
            "Observation identity mismatch",
        )
        return state

    async def _pair(self):
        self._sample = None
        start = time.monotonic_ns()
        rows = await self.list_robots()
        matches = [r for r in rows if r.id == ROBOT and r.workspace_id == WORKSPACE]
        require(
            len(matches) == 1 and len(matches[0].arms) == 1,
            "Observation identity mismatch",
        )
        entry = matches[0].arms[0]
        require(
            (entry.id, entry.role, entry.name) == (ARM_ID, ROLE, INVENTORY),
            "Observation identity mismatch",
        )
        ms = getattr(entry, "feedback_age_ms", None)
        require(
            entry.feedback_fresh and (ms is None or (type(ms) is int and ms >= 0)),
            "Missing or invalid feedback",
        )
        state = await self._capture()
        arm = state.arms[0]
        if ms is not None and arm.sampled_unix_nano is not None:
            stamp = int(arm.sampled_unix_nano.root)
            # Include both calls and round integer milliseconds up. Preserve
            # a larger local age. Never re-date a repeated sensor reading.
            earliest = min(
                start - (ms + 1) * 1_000_000,
                time.monotonic_ns() - (time.time_ns() - stamp),
            )
            if self._last_bound:
                previous, prior = self._last_bound
                require(stamp >= previous, "Joint timestamps reversed")
                if previous == stamp:
                    earliest = min(earliest, prior)
            self._last_bound = (stamp, earliest)
            object.__setattr__(arm, "_feedback_bound", self._last_bound)
        self._arrived = time.monotonic()
        self._sample = state
        return rows, state
