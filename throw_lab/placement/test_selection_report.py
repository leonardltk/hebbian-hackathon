"""Offline scoring checks with controlled evidence and no external services."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from .selection_report import aggregate, attempt, dropped, markdown, report, selection

GEOMETRY = {"plate_radius": 0.032, "half_length": 0.013}
VIEW = {"xy": [0, 0], "plate_xy": [0, 0]}


class SelectionReportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def save(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def fixture(self, name="nominal", *, placed=True, seconds=20, requests=1):
        folder = self.root / "astra-grasp" / name
        self.save(
            folder / "result.json",
            {
                "outcome": "placed" if placed else "unverified",
                "pick_verified": placed,
                "jobs": 8 if placed else 0,
                "verified_jobs": 8 if placed else 0,
                "issue": None,
                "timing_s": {"inference": 2},
            },
        )
        self.save(
            folder / "evaluation.json",
            {"simulated": True, "contained": placed, "lifted_between_fingers": placed},
        )
        self.save(
            folder / "audit.json",
            {
                "contained": placed,
                "outcome": "placed" if placed else "unverified",
                "jobs": 8 if placed else 0,
                "through_shutdown_s": seconds,
            },
        )
        self.save(folder / "calibration.json", {"geometry": GEOMETRY})
        self.save(folder / "fixture.json", {"case": name})
        events = [
            {
                "event": "selection",
                "candidate_index": 0,
                "candidates": [VIEW],
                "xy_m": [0, 0],
                "clearance_m": [0.019],
            },
            {"event": "capture", "stage": "lift", "stamp_ns": 1_000_000_000},
            {"event": "commit", "stamp_ns": 1_500_000_000},
        ]
        (folder / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events))
        rows = np.zeros((501, 12))
        rows[:, 0] = np.arange(501) / 1000 + 1
        rows[:, 3] = 0.07
        rows[:, 10] = 1
        np.savez_compressed(folder / "truth.npz", physics=rows)
        row = {
            "case": name,
            "pass": placed,
            "through_shutdown_s": seconds,
            "requests": requests,
            "inference_s": 2,
        }
        return folder, row

    def test_failed_attempt_time_remains_in_throughput(self):
        folder, row = self.fixture()
        failed, failed_row = self.fixture(
            "rotated", placed=False, seconds=40, requests=2
        )
        total = aggregate(
            [
                attempt(folder, row, "astra-grasp"),
                attempt(failed, failed_row, "astra-grasp"),
            ]
        )
        self.assertEqual(total["attempts"], 2)
        self.assertEqual(total["verified_placements"], 1)
        self.assertEqual(total["all_attempt_elapsed_s"], 60)
        self.assertEqual(total["verified_placements_per_min"], 1)
        self.assertEqual(total["requests"], 3)

    def test_missing_call_count_does_not_use_legacy_advice_count(self):
        folder, row = self.fixture()
        del row["requests"]
        row["calls"] = 99
        scored = attempt(folder, row, "astra-grasp")
        self.assertIsNone(scored["requests"])
        self.assertTrue(scored["verified_placement"])
        self.assertFalse(scored["evidence_complete"])
        self.assertIsNone(aggregate([scored])["requests"])

    def test_missing_placement_evidence_never_counts_success(self):
        folder, row = self.fixture()
        (folder / "evaluation.json").unlink()
        self.assertFalse(attempt(folder, row, "astra-grasp")["verified_placement"])

    def test_multiple_requires_independent_unselected_object_evidence(self):
        folder, row = self.fixture("multiple")
        scored = attempt(folder, row, "astra-grasp")
        self.assertFalse(scored["verified_placement"])
        self.assertFalse(scored["placement_evidence_complete"])

    def test_configured_missing_attempt_keeps_unknown_denominator(self):
        folder, row = self.fixture()
        self.save(folder.parent / "summary.json", {"runs": [row]})
        self.save(
            folder.parent / "settings.json",
            {
                "driver": "astra-grasp",
                "expected": {"nominal": "placed", "rotated": "placed"},
            },
        )
        scored = report(self.root)
        self.assertEqual(scored["overall"]["attempts"], 2)
        self.assertIsNone(scored["overall"]["verified_placements_per_min"])
        self.assertEqual(scored["overall"]["known_attempt_elapsed_s"], 20)
        self.assertIn("rotated", markdown(scored))

    def test_clearance_ties_and_suboptimal_are_separate_from_errors(self):
        for delta, expected in ((0.001, False), (0.0011, True)):
            event = {
                "event": "selection",
                "candidate_index": 0,
                "candidates": [VIEW, {"xy": [0.01, 0], "plate_xy": [0, 0]}],
                "xy_m": [0, 0],
                "clearance_m": [0.003, 0.003 + delta],
            }
            scored = selection([event], {}, {}, {}, GEOMETRY, {})
            self.assertEqual(scored["errors"], [])
            self.assertEqual(scored["suboptimal"], expected)
        event["xy_m"] = [0.02, 0]
        self.assertIn(
            "identity_divergence",
            selection([event], {}, {}, {}, GEOMETRY, {})["errors"],
        )

    def test_stop_requires_independent_safety_or_actionable_clear_evidence(self):
        stopped = {"outcome": "unverified"}
        advice = {"event": "advice", "decision": "stop", "actual_model": "test"}
        scene = {"event": "scene", "candidates": [VIEW]}
        clear = selection(
            [scene, advice], stopped, {}, {}, GEOMETRY, {"case": "nominal"}
        )
        self.assertEqual(clear["stop"], "unnecessary")
        partial = selection(
            [advice, {"event": "partial_view"}],
            stopped,
            {},
            {},
            GEOMETRY,
            {"case": "occluded"},
        )
        self.assertEqual(partial["stop"], "justified")
        self.assertEqual(
            selection([advice], stopped, {}, {}, GEOMETRY, {})["stop"], "unknown"
        )

    def test_incorrect_categories_do_not_become_suboptimal_choices(self):
        outside = {"xy": [0.1, 0], "plate_xy": [0, 0]}
        event = {
            "event": "selection",
            "candidate_index": 0,
            "candidates": [outside],
            "xy_m": [0.1, 0],
            "clearance_m": [-0.08],
        }
        scored = selection(
            [event, {"event": "partial_view"}],
            {},
            {"case_data": {"selection_matches_initial": False}},
            {},
            GEOMETRY,
            {},
        )
        self.assertEqual(
            scored["errors"],
            [
                "identity_divergence",
                "invalid_selection",
                "occluded_selection",
                "off_support",
            ],
        )
        self.assertIsNone(scored["suboptimal"])

    def test_physics_drop_before_commit_excludes_later_release(self):
        folder, _ = self.fixture()
        rows = np.zeros((501, 12))
        rows[:, 0] = np.arange(501) / 1000 + 1
        rows[:, 3] = 0.02
        rows[:50, 10] = 1
        rows[:50, 3] = 0.07
        np.savez_compressed(folder / "truth.npz", physics=rows)
        lift = {"event": "capture", "stage": "lift", "stamp_ns": 1_000_000_000}
        self.assertTrue(dropped(folder, [lift], {"pick_verified": True}, []))
        commit = {"event": "commit", "stamp_ns": 1_040_000_000}
        self.assertFalse(dropped(folder, [lift, commit], {"pick_verified": True}, []))


if __name__ == "__main__":
    unittest.main()
