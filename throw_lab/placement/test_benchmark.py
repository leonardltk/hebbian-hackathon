"""Offline benchmark checks. Never start a model, simulator, or controller."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from .benchmark import compare, main, run, snapshot, write_comparison


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def suite(root, driver, names, *, candidate=None):
    folder = root / "measurements" / driver
    save(
        folder / "settings.json",
        {
            "driver": driver,
            "expected": dict.fromkeys(names, "unverified"),
            "sha256": {},
            "assembly_sha256": "assembly",
            "server_sha256": "server",
            "versions": {"offline": "1"},
        },
    )
    save(
        folder / "summary.json",
        {
            "passed": True,
            "unchanged": True,
            "runs": [{"case": name, "pass": True} for name in names],
        },
    )
    for name in names:
        case = folder / name
        case.mkdir()
        advice = []
        events = []
        if driver != "local":
            if candidate is not None:
                events.append(
                    {
                        "stage": "locate_0",
                        "event": "scene",
                        "candidates": [
                            {"image_axis_deg": 10},
                            {"image_axis_deg": 71},
                        ],
                    }
                )
            advice.append(
                {
                    "stage": "locate_0",
                    "event": "advice",
                    "decision": "pick_and_verify" if candidate is not None else "stop",
                    "candidate_index": candidate,
                    "axis_deg": 70,
                    "actual_model": "offline",
                    "response_id": f"{driver}-{name}",
                    "call_id": "call",
                    "context": {
                        "current_observation": {
                            "candidates": [{"center_px": [1, 2]}, {"center_px": [3, 4]}]
                        }
                    },
                }
            )
        events.extend(advice)
        (case / "events.jsonl").write_text(
            "".join(json.dumps(event) + "\n" for event in events)
        )
        save(
            case / "result.json",
            {
                "outcome": "unverified",
                "reviews": len(advice),
                "runtime_models": ["offline"] if advice else [],
                "jobs": 0,
                "verified_jobs": 0,
                "replans": 0,
                "feedback_interruptions": 0,
                "crossing_error_m": None,
                "landing_error_m": None,
                "timing_s": {"inference": len(advice)},
            },
        )
        save(
            case / "audit.json",
            {
                "outcome": "unverified",
                "contained": False,
                "samples": 5,
                "jobs": 0,
                "execution_s": 0,
                "application_s": 2 + len(advice),
                "through_shutdown_s": 3 + len(advice),
            },
        )
        save(
            case / "evaluation.json",
            {
                "simulated": True,
                "contained": False,
                "matched_samples": 5,
                "sample_count": 5,
                "overruns": 0,
                "lifted_between_fingers": False,
                "settled_ms": 0,
            },
        )
        save(case / "fixture.json", {"case": name})
        save(case / "calibration.json", {"id": "offline"})
    return folder


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_cli_requires_new_output_root(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(["run"])
        with patch("subprocess.run") as process, self.assertRaises(FileExistsError):
            run(self.root, selected=["local"])
        process.assert_not_called()

    def test_snapshot_preserves_source_and_rejects_overwrite(self):
        source = self.root / "repo"
        save(source / "throw_lab/placement/checks.py", "saved-source")
        save(source / "throw_lab/placement/__pycache__/cached.pyc", "ignored")
        save(source / ".env.local", "never-copy")
        for name in (
            "rua-build/target/debug/hebbian-rua-server",
            "robot-soft-gripper-camera.xml",
        ):
            save(source / ".local" / name, "offline")
        (self.root / "rua/robots/so101").mkdir(parents=True)
        output = self.root / "trial"
        project = snapshot(output, source, source)
        self.assertEqual(
            (project / "throw_lab/placement/checks.py").read_text(), '"saved-source"'
        )
        self.assertFalse((project / ".env.local").exists())
        self.assertFalse((project / "throw_lab/placement/__pycache__").exists())
        self.assertEqual((output / "rua").resolve(), (self.root / "rua").resolve())
        with self.assertRaises(FileExistsError):
            snapshot(output, source, source)

    def test_driver_failure_does_not_skip_other_drivers(self):
        output = self.root / "new"
        project = output / "source"

        def freeze(*args):
            project.mkdir(parents=True)
            return project

        with (
            patch.dict("os.environ", {"OPENAI_API_KEY": "offline", "RUA_ROBOT": ""}),
            patch(
                "throw_lab.placement.benchmark.snapshot", side_effect=freeze
            ) as freeze_call,
            patch(
                "throw_lab.placement.benchmark.subprocess.run",
                side_effect=[
                    SimpleNamespace(returncode=1),
                    SimpleNamespace(returncode=0),
                ],
            ) as process,
            patch(
                "throw_lab.placement.benchmark.compare", return_value={"passed": False}
            ),
            patch("throw_lab.placement.benchmark.write_comparison"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertFalse(run(output, selected=["astra-grasp", "local"]))
        self.assertEqual(freeze_call.call_count, 1)
        self.assertEqual(process.call_count, 2)
        for call in process.call_args_list:
            self.assertEqual(call.args[0][4], str(project))
        self.assertEqual(
            json.loads((output / "astra-grasp-exit.json").read_text())["returncode"], 1
        )

    def test_dynamic_cases_and_early_stops_without_jobs(self):
        names = ["multiple", "during_inference"]
        suite(self.root, "local", names)
        suite(self.root, "astra-grasp", names)
        report = compare(self.root)
        self.assertTrue(report["passed"], report)
        pair = report["pairs"]["local_vs_astra-grasp"]
        self.assertEqual(pair["matched_cases"], names)
        self.assertEqual(pair["saved_cycle_s"], -2)
        self.assertIsNone(report["cases"]["multiple"]["local"]["carry_s"])

    def test_selection_uses_actual_candidate_index(self):
        suite(self.root, "astra-grasp", ["multiple"], candidate=1)
        report = compare(self.root)
        self.assertTrue(report["passed"], report)
        self.assertEqual(
            report["cases"]["multiple"]["astra-grasp"]["selections"],
            [{"candidate_index": 1, "axis_error_deg": 1}],
        )

    def test_failed_or_unmatched_cases_have_no_claimed_savings(self):
        suite(self.root, "local", ["multiple", "during_inference"])
        folder = suite(self.root, "astra", ["multiple", "during_inference"])
        summary = json.loads((folder / "summary.json").read_text())
        summary["passed"] = summary["runs"][0]["pass"] = False
        save(folder / "summary.json", summary)
        save(folder / "during_inference/fixture.json", {"case": "changed"})
        report = compare(self.root)
        self.assertFalse(report["passed"])
        pair = report["pairs"]["astra_vs_local"]
        self.assertEqual(pair["matched_cases"], [])
        self.assertIsNone(pair["saved_cycle_s"])
        self.assertIsNone(pair["mean_paired_s"])

    def test_comparison_regeneration_preserves_previous_reports(self):
        suite(self.root, "local", ["multiple"])
        report = compare(self.root)
        with contextlib.redirect_stdout(io.StringIO()):
            first = write_comparison(self.root, report)
            second = write_comparison(self.root, report)
        self.assertEqual(first.name, "comparison.json")
        self.assertEqual(second.name, "comparison-001.json")
        self.assertEqual(first.read_bytes(), second.read_bytes())

    def test_process_failure_before_measurements_is_reported(self):
        save(self.root / "astra-exit.json", {"returncode": 1})
        report = compare(self.root)
        self.assertFalse(report["passed"])
        self.assertFalse(report["suites"]["astra"]["passed"])
        self.assertIn("FileNotFoundError", report["suites"]["astra"]["issues"][0])


if __name__ == "__main__":
    unittest.main()
