"""Replace failed *viewers* only. A step keeps its original stream until it exits."""

import asyncio
import time
from contextlib import asynccontextmanager

from cup_tracker.feed import Wrist, require


class WarmWrist:
    def __init__(self, client):
        self.client = client
        self.stream = None
        self.generation = 0
        self.total = 0
        self.lock = asyncio.Lock()

    @property
    def latest(self):
        return self.stream.latest if self.stream else None

    @property
    def error(self):
        return self.stream.error if self.stream else "reconnecting"

    @property
    def info(self):
        return (
            f"connection {self.generation} {getattr(self.stream, 'info', 'starting')}"
        )

    @property
    def count(self):
        return self.total + (self.stream.count if self.stream else 0)

    @asynccontextmanager
    async def pin(self):
        async with self.lock:
            require(
                not self.error and self.latest and 0 <= self.latest.age_ms < 500,
                "No current wrist view",
            )
            yield self.stream

    async def run(self):
        while True:
            async with Wrist(self.client) as stream:
                self.generation += 1
                self.stream = stream
                started = time.monotonic()
                while True:
                    await asyncio.sleep(0.25)
                    async with self.lock:
                        dead = (stream.latest and stream.latest.age_ms > 2500) or (
                            not stream.latest and time.monotonic() - started > 30
                        )
                        if stream.error or dead:
                            self.stream = None
                            self.total += stream.count
                            break
            await asyncio.sleep(1)

    async def __aenter__(self):
        self.task = asyncio.create_task(self.run())
        return self

    async def __aexit__(self, *exc):
        self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)
        self.stream = None
