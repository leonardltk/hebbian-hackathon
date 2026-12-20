"""Offline checks for the physical app launcher. Never connect to a bench."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import operator_run as app


class LauncherTests(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        config = directory / "bench.json"
        config.write_text(
            json.dumps(
                {
                    "station": "station",
                    "station_key": "abc",
                    "robot": "robot",
                    "label": "Bench",
                    "rehearsal": "rehearsal",
                    "upright_reference": "upright",
                }
            )
        )
        (directory / "station").mkdir()
        (directory / "station/survey.json").write_text("{}")
        self.enterContext(patch.object(app, "CONFIG", config))
        self.enterContext(patch.object(app, "RUNS", directory))
        self.tty = self.enterContext(patch("sys.stdin.isatty", return_value=True))
        self.enterContext(patch("builtins.print"))
        self.input = self.enterContext(
            patch("builtins.input", side_effect=AssertionError("Unexpected prompt"))
        )
        self.confirm = self.enterContext(
            patch.object(app, "read_confirmation", return_value=False)
        )
        self.enterContext(
            patch.dict(
                os.environ,
                OPENAI_API_KEY="unused",
                OPENAI_BASE_URL="https://api.openai.com/v1",
            )
        )
        self.enterContext(patch.object(app.shutil, "which", return_value="rua"))
        self.enterContext(patch.object(app, "AstraLoop"))
        self.enterContext(patch.object(app, "Registrations"))
        station = self.enterContext(patch.object(app.Station, "load")).return_value
        station.identity.robot_id = "robot"
        station.key = "abc"
        self.bench = self.enterContext(
            patch.object(app, "bench", side_effect=self.stopped_cycle)
        )

    async def stopped_cycle(self, station, output, **options):
        self.assertTrue(options["supervised"])
        if options["grasp_only"]:
            self.workspace = await options["workspace"].confirm(output / "view.jpg")
        self.raised = await options["confirm_raised"]((0, 0, 0.527))
        return {
            "outcome": "stopped",
            "verified_jobs": 0,
            "jobs": 0,
            "feedback_recoveries": 0,
            "feedback_interruptions": 0,
        }

    def test_launch_confirmation_never_prompts_or_retries_a_failed_cycle(self):
        for driver in ("astra-grasp", "astra"):
            with self.subTest(driver=driver):
                self.assertEqual(app.main(["--supervised", "--driver", driver]), 1)
                self.assertTrue(self.raised)
                if driver == "astra-grasp":
                    self.assertTrue(self.workspace)
                self.bench.assert_awaited_once()
                self.bench.reset_mock()
        self.input.assert_not_called()
        self.confirm.assert_not_awaited()

    def test_guided_launch_still_requires_explicit_answers(self):
        self.assertEqual(app.main([]), 1)
        self.assertFalse(self.workspace)
        self.assertFalse(self.raised)
        self.assertEqual(
            [c.args for c in self.confirm.await_args_list], [("START",), ("UPRIGHT",)]
        )
        self.input.side_effect = [""]
        self.assertEqual(app.main(["--driver", "astra"]), 0)
        self.bench.assert_awaited_once()

    def test_no_abbreviated_or_noninteractive_confirmation(self):
        with patch("sys.stderr"), self.assertRaises(SystemExit) as error:
            app.main(["--super"])
        self.assertEqual(error.exception.code, 2)
        self.tty.return_value = False
        with self.assertRaisesRegex(SystemExit, "interactive terminal"):
            app.main(["--supervised"])
        self.bench.assert_not_awaited()

    def test_preflight_is_noninteractive_and_never_loads_astra(self):
        self.tty.return_value = False
        self.bench.side_effect = None
        self.bench.return_value = {
            "preflight_passed": False,
            "issue": "Camera timing unavailable",
            "last_observed_mode": "holding",
        }
        with (
            patch.dict(os.environ, clear=True),
            patch.object(app, "dotenv_values", side_effect=AssertionError),
        ):
            self.assertEqual(app.main(["--preflight"]), 1)
        self.assertFalse(self.bench.await_args.kwargs["execute"])
        self.assertNotIn("driver", self.bench.await_args.kwargs)
        self.input.assert_not_called()
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            app.main(["--preflight", "--supervised"])
        self.bench.assert_awaited_once()
