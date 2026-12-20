"""Drive WarmWrist on a virtual clock with local fake video contexts."""

import asyncio
import unittest
from contextlib import asynccontextmanager
from types import SimpleNamespace as NS
from unittest.mock import patch

try:
    from lab import video
except ModuleNotFoundError as exc:
    if exc.name not in {"aiohttp", "cv2", "numpy"}:
        raise
    raise unittest.SkipTest("Install cup_tracker dependencies") from exc


class WarmWristTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.now = 0
        self.waits = asyncio.Queue()

        async def pause(seconds):
            resume = asyncio.Event()
            self.waits.put_nowait((seconds, resume))
            await resume.wait()

        @asynccontextmanager
        async def viewer(client):
            stream = NS(latest=None, count=0, error=None, closed=False)
            try:
                yield stream
            finally:
                stream.closed = True

        # Patch the module's clock and task helpers only. The event loop and
        # test timeouts use real asyncio, even when the fake viewer is paused.
        scheduler = NS(
            Lock=asyncio.Lock,
            create_task=asyncio.create_task,
            gather=asyncio.gather,
            sleep=pause,
        )
        self.enterContext(patch.object(video, "Wrist", viewer))
        self.enterContext(patch.object(video, "asyncio", scheduler))
        self.enterContext(patch.object(video, "time", NS(monotonic=lambda: self.now)))

    async def paused(self, expected_seconds=0.25):
        seconds, resume = await asyncio.wait_for(self.waits.get(), timeout=1)
        self.assertEqual(seconds, expected_seconds)
        return resume

    async def test_pin_requires_current_view_and_exit_closes_viewer(self):
        async with video.WarmWrist(object()) as warm:
            await self.paused()
            stream = warm.stream
            for latest, error in (
                (None, None),
                (NS(age_ms=500), None),
                (NS(age_ms=1), "lost"),
            ):
                stream.latest, stream.error = latest, error
                with self.assertRaisesRegex(RuntimeError, "No current wrist view"):
                    async with warm.pin():
                        self.fail("Pinned an invalid stream")
            stream.latest, stream.error = NS(age_ms=499), None
            async with warm.pin() as pinned:
                self.assertIs(pinned, stream)
        self.assertTrue(stream.closed)
        self.assertTrue(warm.task.done())
        self.assertIsNone(warm.latest)

    async def test_failed_stream_stays_pinned_until_step_exits(self):
        async with video.WarmWrist(object()) as warm:
            poll = await self.paused()
            first = warm.stream
            first.latest, first.count = NS(age_ms=1), 12
            async with warm.pin() as stream:
                stream.error = "disconnected"
                poll.set()
                await asyncio.sleep(0)
                self.assertIs(warm.stream, first)
                self.assertEqual(warm.error, "disconnected")
                self.assertFalse(first.closed)
            retry = await self.paused(1)
            self.assertTrue(first.closed)
            self.assertIsNone(warm.latest)
            self.assertEqual(warm.error, "reconnecting")
            self.assertEqual(warm.count, 12)
            retry.set()
            await self.paused()
            self.assertEqual(warm.generation, 2)
            self.assertIsNot(warm.stream, first)
            self.assertIsNone(warm.latest)
            warm.stream.count = 4
            warm.stream.latest = NS(age_ms=2)
            self.assertEqual(warm.count, 16)
            async with warm.pin() as pinned:
                self.assertIs(pinned, warm.stream)

    async def test_startup_timeout_and_stalled_frames_replace_idle_viewer(self):
        async with video.WarmWrist(object()) as warm:
            poll = await self.paused()
            first = warm.stream
            self.now = 29
            poll.set()
            poll = await self.paused()
            self.assertIs(warm.stream, first)
            self.now = 31
            poll.set()
            retry = await self.paused(1)
            self.assertTrue(first.closed)
            retry.set()
            poll = await self.paused()
            second = warm.stream
            second.latest = NS(age_ms=2501)
            poll.set()
            await self.paused(1)
            self.assertTrue(second.closed)
            self.assertIsNone(warm.stream)
        self.assertTrue(warm.task.done())
