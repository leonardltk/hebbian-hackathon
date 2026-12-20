"""Exercise the app's registration transaction without opening a real client."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Bag
from unittest.mock import AsyncMock, Mock, patch

from ..trials.vision import Unobserved
from . import home


class HomeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.base = root / "new"
        self.path = root / "config"
        self.config = dict(
            station="old",
            station_key="key",
            rehearsal="old/rehearsal-1",
            robot="robot",
            workspace_camera="overhead",
        )
        self.path.write_text(json.dumps(self.config))
        self.station = Bag(key="key")
        self.new = Bag(key="new-key")
        self.maps = Mock()
        self.enterContext(patch.object(home, "RuaClient"))
        self.enterContext(patch.object(home, "credentials"))
        self.enterContext(patch.object(home, "reviewed_start"))
        self.enterContext(patch.object(home, "same_start", return_value=False))
        self.candidate = self.enterContext(
            patch.object(home, "candidate", new_callable=AsyncMock)
        )
        self.candidate.return_value = self.new, self.maps
        self.reset = self.enterContext(
            patch.object(home, "startup_reset", side_effect=self.reset_action)
        )

    async def reset_action(self, *args, register):
        await register(object())
        self.assertEqual(json.loads(self.path.read_bytes()), self.config)

    async def prepare(self):
        return await home.prepare(
            self.path, self.config, self.station, self.maps, self.base
        )

    async def test_activate_after_final_read(self):
        config, station, maps = await self.prepare()
        self.assertEqual(config, json.loads(self.path.read_bytes()))
        self.assertEqual(config["station_key"], station.key)
        self.assertEqual(config["workspace_camera"], "overhead")
        self.assertIs(maps, self.maps)
        self.assertEqual(
            json.loads((self.base / "previous-config.json").read_bytes()), self.config
        )
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)

    async def test_no_commit_after_failed_last_sample(self):
        async def drift(*args, register):
            await register(object())
            raise Unobserved("changed")

        self.reset.side_effect = drift
        with self.assertRaises(Unobserved):
            await self.prepare()
        self.assertEqual(json.loads(self.path.read_bytes()), self.config)

    async def test_rehearsal_failure_keeps_previous_home(self):
        self.candidate.side_effect = ValueError("incomplete")
        with self.assertRaises(ValueError):
            await self.prepare()
        self.assertEqual(json.loads(self.path.read_bytes()), self.config)

    async def test_preserve_concurrent_config_change(self):
        self.base.mkdir()
        self.path.write_text("{}")
        with self.assertRaises(Unobserved):
            home.activate(self.path, self.config, self.base, self.new)
        self.assertEqual(self.path.read_text(), "{}")
