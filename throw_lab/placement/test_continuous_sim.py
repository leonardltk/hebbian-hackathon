"""Verify explicit model selection without a renderer, server, or model request."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from .continuous_sim import ScriptedSelection, main, verified_arrival


class ContinuousSimulationCliTests(unittest.TestCase):
    def test_false_placement_or_missing_descent_cannot_restart(self):
        placed = {
            "outcome": "placed",
            "committed_target_m": [0.3, 0.1],
            "crossing_error_m": [0, 0],
        }
        truth = {"contained": True, "settled_ms": 150, "lifted_between_fingers": True}
        audited = {"outcome": "placed", "contained": True}
        self.assertTrue(verified_arrival(placed, truth, audited))
        for override in (
            {"contained": False, "settled_ms": 0},
            {"settled_ms": 149},
            {"lifted_between_fingers": False},
        ):
            self.assertFalse(verified_arrival(placed, truth | override, audited))
        self.assertFalse(verified_arrival(placed, truth, {}))
        self.assertFalse(
            verified_arrival(placed | {"crossing_error_m": None}, truth, audited)
        )
        self.assertFalse(
            verified_arrival(placed | {"outcome": "unverified"}, truth, audited)
        )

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
