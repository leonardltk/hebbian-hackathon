"""Verify explicit model selection without a renderer, server, or model request."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from .continuous_sim import ScriptedSelection, main


class ContinuousSimulationCliTests(unittest.TestCase):
    def test_default_selects_requested_live_model(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch(
                "throw_lab.placement.continuous_sim.astra_key", return_value="test-key"
            ),
            patch("throw_lab.placement.continuous_sim.AstraLoop") as model,
            patch(
                "throw_lab.placement.continuous_sim.exercise",
                new_callable=AsyncMock,
                return_value={"passed": True},
            ),
            patch("builtins.print"),
        ):
            self.assertEqual(main(["--output", str(Path(folder) / "unused")]), 0)
            model.assert_called_once_with("gpt-6.3-astra", api_key="test-key")

    def test_scripted_mode_never_resolves_credentials_or_model(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("throw_lab.placement.continuous_sim.astra_key") as key,
            patch("throw_lab.placement.continuous_sim.AstraLoop") as model,
            patch(
                "throw_lab.placement.continuous_sim.exercise",
                new_callable=AsyncMock,
                return_value={"passed": True},
            ) as exercise,
            patch("builtins.print"),
        ):
            self.assertEqual(
                main(["--output", str(Path(folder) / "unused"), "--scripted"]), 0
            )
            key.assert_not_called()
            model.assert_not_called()
            self.assertIsInstance(exercise.call_args.args[1], ScriptedSelection)
            self.assertTrue(exercise.call_args.kwargs["scripted"])


if __name__ == "__main__":
    unittest.main()
