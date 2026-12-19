import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from connection import DEFAULT_URL, fresh_state, require_simulator, settings


def sample(stamp=1, name="so101-mujoco"):
    arm = SimpleNamespace(
        arm="arm",
        measured_joints=[0.2],
        sampled_unix_nano=stamp,
        mode=SimpleNamespace(value="disabled"),
        fault=None,
        interlocks=[],
        active_trip=None,
    )
    return SimpleNamespace(robot=name, arms=[arm])


class ConnectionTests(unittest.IsolatedAsyncioTestCase):
    @patch("connection.load_dotenv")
    @patch.dict(os.environ, {}, clear=True)
    def test_explicit_endpoint(self, loader):
        self.assertEqual(settings(), (DEFAULT_URL, None, None))
        os.environ.update(RUA_API_URL="https://robots.example.org/", RUA_ROBOT="demo")
        self.assertEqual(settings(), ("https://robots.example.org", "demo", None))
        self.assertTrue(loader.call_args.args[0].is_absolute())

    @patch("connection.load_dotenv")
    @patch.dict(os.environ, {}, clear=True)
    def test_invalid_endpoint_never_falls_back(self, _):
        for url in (
            "",
            "broken",
            "http://user:pass@localhost",
            "https://example.org/v1",
        ):
            os.environ["RUA_API_URL"] = url
            with self.assertRaises(ValueError):
                settings()

    def test_simulator_guard(self):
        require_simulator(sample())
        for invalid in (sample(name="so101"), sample(name=None), sample()):
            if invalid.robot == "so101-mujoco":
                invalid.arms[0].interlocks = ["disconnected"]
            with self.assertRaises(RuntimeError):
                require_simulator(invalid)
        faulted = sample()
        faulted.arms[0].fault = "fault"
        with self.assertRaises(RuntimeError):
            require_simulator(faulted)

    async def test_waits_for_fresh_feedback(self):
        client = AsyncMock()
        client.state.side_effect = [sample(), sample(), sample(2)]
        result = await fresh_state(client)
        self.assertEqual(result.arms[0].sampled_unix_nano, 2)
        self.assertEqual(client.state.await_count, 3)
