"""Offline task-selection checks. These do not measure live model performance."""

import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from .__main__ import main, parse
from .checks import assess
from .decisions import Outcome
from .loop import Placement
from .perception import PartialView, PickupView
from .react import AstraLoop, Choice
from .test_loop import ScriptedController
from .test_react import SCENE, FakeClient, call, response


class Driver:
    model = "test-model"

    def __init__(self, *, stop=None, reobserve=None):
        self.stop = stop
        self.reobserve = reobserve
        self.calls = []

    async def choose(self, allowed, context, images):
        tool = allowed[0]
        self.calls.append((tool, context, images))
        decision = "stop" if tool == self.stop else tool
        if tool == self.reobserve:
            self.reobserve = None
            decision = "reobserve"
        return Choice(
            decision,
            self.model,
            f"response_{len(self.calls)}",
            "call",
            32.5,
            0,
            scene_assessment=SCENE,
        )


class SimulationDriverTests(unittest.IsolatedAsyncioTestCase):
    def app(self, driver, *, grasp_only=False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        ctrl = ScriptedController(Path(tmp.name) / "run")
        app = Placement(ctrl, driver=driver, grasp_only=grasp_only)
        view = PickupView((0.22, 0.01), 0.2, 32.5, (0.22, 0.01), (5.0, 8.0))
        app.see = SimpleNamespace(
            candidates=lambda frame: [view],
            target=lambda frame: (0.355, 0.078),
            spatial=lambda *args, **kwargs: (
                (0.355, 0.078, 0.011) if "release" in ctrl.actions else ctrl.tool
            ),
            support_overlap=lambda *args: {"front": 0.9, "side": 0.95},
        )
        return app, ctrl

    def test_grasp_mode_is_explicit(self):
        args = parse(["simulate", "--output", "unused", "--driver", "astra-grasp"])
        self.assertEqual(args.driver, "astra-grasp")
        self.assertEqual(parse(["simulate", "--output", "unused"]).driver, "local")

    def test_grasp_mode_excludes_replay_and_extra_advice(self):
        for mode in ("replay", "simulate"):
            args = [mode, "--driver", "astra-grasp", "--output", "unused"]
            if mode == "simulate":
                args.extend(["--adviser", "astra"])
            with (
                self.subTest(mode=mode),
                patch("sys.stderr", new_callable=io.StringIO) as err,
            ):
                with self.assertRaises(SystemExit):
                    parse(args)
                message = (
                    "Select one Astra interface"
                    if mode == "simulate"
                    else "invalid choice"
                )
                self.assertIn(message, err.getvalue())

    def test_simulate_cli_passes_one_call_policy_to_simulator(self):
        run = {"result": {"outcome": "placed"}, "evaluation": {"contained": True}}
        with (
            patch("throw_lab.placement.__main__.astra_key", return_value="unused"),
            patch(
                "throw_lab.placement.__main__.simulate", return_value=run
            ) as simulate,
            patch("builtins.print"),
        ):
            self.assertEqual(
                main(["simulate", "--output", "unused", "--driver", "astra-grasp"]), 0
            )
        self.assertTrue(simulate.await_args.kwargs["grasp_only"])
        self.assertIsInstance(simulate.await_args.kwargs["driver"], AstraLoop)

    def test_simulation_checks_require_exactly_one_real_review(self):
        run = {
            "result": {
                "jobs": 8,
                "verified_jobs": 8,
                "retries": 0,
                "correction_m": [0, 0],
                "outcome": "placed",
            },
            "evaluation": {"contained": True},
        }
        for calls, models, passed in (
            (0, [], False),
            (1, [], False),
            (1, ["actual"], True),
            (2, ["actual"] * 2, False),
        ):
            run["result"].update(reviews=calls, runtime_models=models)
            self.assertEqual(assess("nominal", run, driver="astra-grasp"), passed)
            self.assertEqual(assess("nominal", run), calls == 0)

    async def test_grasp_only_sends_no_measured_axis_and_keeps_local_checks(self):
        client = FakeClient(
            response(
                output=[
                    call(
                        arguments=json.dumps(
                            {
                                "scene_assessment": SCENE,
                                "candidate_index": 0,
                                "axis_deg": 31.5,
                            }
                        )
                    )
                ]
            )
        )
        app, ctrl = self.app(AstraLoop(client=client), grasp_only=True)
        result = await app.run()
        self.assertEqual(result["outcome"], Outcome.PLACED)
        self.assertTrue(result["pick_verified"])
        self.assertEqual(result["reviews"], 1)
        self.assertEqual(len(client.requests), 1)
        request = client.requests[0]
        self.assertEqual(
            [tool["name"] for tool in request["tools"]], ["pick_and_verify", "stop"]
        )
        content = request["input"][0]["content"]
        context = json.loads(content[0]["text"])
        self.assertEqual(context["candidates"], [{"center_px": [5.0, 8.0]}])
        self.assertNotIn("axis_deg", content[0]["text"])
        self.assertNotIn("heading_rad", content[0]["text"])
        self.assertEqual(len(app.tools.history), 5)
        self.assertEqual(
            ctrl.actions,
            [
                "open",
                "approach",
                "lower",
                "close",
                "lift",
                "transport_0",
                "release",
                "withdraw",
            ],
        )

    async def test_missing_candidates_reobserve_once_locally(self):
        driver = Driver()
        app, ctrl = self.app(driver, grasp_only=True)
        app.see.candidates = Mock(return_value=[])
        result = await app.run()
        self.assertEqual(result["outcome"], Outcome.UNKNOWN)
        self.assertEqual(app.see.candidates.call_count, 2)
        self.assertEqual(driver.calls, [])
        self.assertEqual(ctrl.actions, [])

    async def test_partial_view_allows_assessment_but_never_motion(self):
        for stop in (True, False):
            scene = (
                SCENE
                | {"selection": "none_accessible", "visibility": "partly_occluded"}
                if stop
                else SCENE
            )
            args = {"scene_assessment": scene}
            if not stop:
                args.update(candidate_index=0, axis_deg=32.5)
            client = FakeClient(
                response(
                    output=[
                        call("stop" if stop else "pick_and_verify", json.dumps(args))
                    ]
                )
            )
            app, ctrl = self.app(AstraLoop(client=client), grasp_only=True)
            app.see.candidates = Mock(side_effect=PartialView((17.0, 18.0)))
            result = await app.run()
            self.assertEqual(result["outcome"], Outcome.UNKNOWN)
            self.assertEqual(len(client.requests), 1)
            self.assertEqual(ctrl.actions, [])
            self.assertIn("did not select" if stop else "vetoed", result["issue"])

    async def test_empty_first_view_allows_one_later_selection(self):
        driver = Driver()
        app, _ = self.app(driver, grasp_only=True)
        visible = app.see.candidates(None)
        app.see.candidates = Mock(side_effect=[[], visible, visible, visible])
        result = await app.run()
        self.assertEqual(result["outcome"], Outcome.PLACED)
        self.assertEqual(len(driver.calls), 1)

    async def test_unconfirmed_grasp_never_opens_jaws(self):
        mismatch = call(
            arguments=json.dumps(
                {"scene_assessment": SCENE, "candidate_index": 0, "axis_deg": 70}
            )
        )
        for client in (
            FakeClient(response(output=[mismatch])),
            FakeClient(error=TimeoutError("unavailable")),
        ):
            app, ctrl = self.app(AstraLoop(client=client), grasp_only=True)
            result = await app.run()
            self.assertEqual(result["outcome"], Outcome.UNKNOWN)
            self.assertEqual(len(client.requests), 1)
            self.assertEqual(ctrl.actions, [])

    async def test_changed_pill_during_review_stops_before_motion(self):
        for change in ("moved", "rotated", "ambiguous", "missing"):
            with self.subTest(change=change):
                driver = Driver()
                app, ctrl = self.app(driver, grasp_only=True)
                view = app.see.candidates(None)[0]
                after = {
                    "moved": [replace(view, xy=(0.24, 0.01))],
                    "rotated": [replace(view, image_axis_deg=75.0)],
                    "ambiguous": [view, replace(view, xy=(0.221, 0.01))],
                    "missing": [],
                }[change]
                app.see.candidates = Mock(side_effect=[[view], after])
                result = await app.run()
                self.assertEqual(result["outcome"], Outcome.UNKNOWN)
                self.assertEqual(len(driver.calls), 1)
                self.assertEqual(ctrl.actions, [])

    async def test_grasp_only_never_retries_or_falls_back(self):
        for driver in (
            Driver(stop="pick_and_verify"),
            Driver(reobserve="pick_and_verify"),
        ):
            app, ctrl = self.app(driver, grasp_only=True)
            result = await app.run()
            self.assertEqual(result["outcome"], Outcome.UNKNOWN)
            self.assertEqual(len(driver.calls), 1)
            self.assertEqual(ctrl.actions, [])

    async def test_grasp_only_replans_locally(self):
        driver = Driver()
        app, ctrl = self.app(driver, grasp_only=True)
        app.see.target = lambda frame: (
            (0.365, 0.078) if "transport_0" in ctrl.actions else (0.355, 0.078)
        )
        result = await app.run()
        self.assertEqual(result["outcome"], Outcome.PLACED)
        self.assertEqual(result["replans"], 1)
        self.assertEqual(len(driver.calls), 1)
        self.assertIn("transport_1", ctrl.actions)

    async def test_five_task_calls_govern_a_verified_placement(self):
        driver = Driver()
        app, ctrl = self.app(driver)
        result = await app.run()
        self.assertEqual(result["outcome"], Outcome.PLACED)
        self.assertEqual(
            [call[0] for call in driver.calls],
            [
                "survey_cup",
                "locate_pill",
                "pick_and_verify",
                "transfer_to_cup",
                "release_and_verify",
            ],
        )
        self.assertEqual(result["reviews"], 5)
        self.assertEqual(len(app.tools.history), 5)
        self.assertEqual(
            driver.calls[2][1]["current_observation"]["axis_view"], "overhead"
        )
        self.assertTrue(all("simulation" in call[1]["mode"] for call in driver.calls))
        events = [
            json.loads(line)
            for line in (ctrl.log.path / "events.jsonl").read_text().splitlines()
        ]
        self.assertTrue(
            any(
                e["stage"] == "release_refresh_0_0" and e["event"] == "objects"
                for e in events
            )
        )

    async def test_survey_stop_submits_no_motion(self):
        app, ctrl = self.app(Driver(stop="survey_cup"))
        result = await app.run()
        self.assertEqual(result["outcome"], Outcome.UNKNOWN)
        self.assertEqual(ctrl.actions, [])

    async def test_release_stop_preserves_held_object(self):
        app, ctrl = self.app(Driver(stop="release_and_verify"))
        result = await app.run()
        self.assertTrue(result["pick_verified"])
        self.assertNotIn("release", ctrl.actions)
        self.assertEqual(result["outcome"], Outcome.UNKNOWN)

    async def test_reobserve_captures_a_new_frame_before_selection(self):
        driver = Driver(reobserve="survey_cup")
        app, _ctrl = self.app(driver)
        result = await app.run()
        self.assertEqual(result["outcome"], Outcome.PLACED)
        self.assertIsNot(driver.calls[0][2]["overhead"], driver.calls[1][2]["overhead"])
        self.assertEqual(result["reviews"], 6)

    async def test_moved_target_replans_with_current_held_pill_evidence(self):
        driver = Driver()
        app, ctrl = self.app(driver)
        app.see.target = lambda frame: (
            (0.365, 0.078) if "transport_0" in ctrl.actions else (0.355, 0.078)
        )
        result = await app.run()
        self.assertEqual(result["outcome"], Outcome.PLACED)
        transfers = [
            context["current_observation"]
            for tool, context, _ in driver.calls
            if tool == "transfer_to_cup"
        ]
        self.assertEqual(len(transfers), 2)
        self.assertEqual(transfers[1]["cup_m"], (0.365, 0.078))
        self.assertEqual(transfers[1]["held_pill_m"], (0.355, 0.078, 0.18))
        self.assertEqual(result["replans"], 1)

    async def test_repeated_transfer_reobservation_reports_the_cause(self):
        class Hesitant(Driver):
            async def choose(self, allowed, context, images):
                if allowed[0] == "transfer_to_cup" and any(
                    c[0] == "transfer_to_cup" for c in self.calls
                ):
                    self.reobserve = allowed[0]
                return await super().choose(allowed, context, images)

        app, ctrl = self.app(Hesitant())
        app.see.target = lambda frame: (
            (0.365, 0.078) if "transport_0" in ctrl.actions else (0.355, 0.078)
        )
        result = await app.run()
        self.assertEqual(result["outcome"], Outcome.UNKNOWN)
        self.assertIn("requesting reobservation", result["issue"])
        self.assertNotIn("release", ctrl.actions)
        self.assertEqual(result["replans"], 1)

    async def test_second_candidate_survives_reordered_confirmation(self):
        class Second(Driver):
            async def choose(self, allowed, context, images):
                return replace(
                    await super().choose(allowed, context, images), candidate_index=1
                )

        app, ctrl = self.app(Second(), grasp_only=True)
        selected = app.see.candidates(None)[0]
        other = replace(selected, xy=(0.19, 0.015), center_px=(16, 22))
        app.see.candidates = Mock(
            side_effect=[[other, selected], [selected, other], [other, selected]]
        )
        app.see.track_selected = Mock()
        ctrl.goals.grasp = Mock(wraps=ctrl.goals.grasp)
        result = await app.run()
        self.assertEqual(result["outcome"], Outcome.PLACED)
        app.see.track_selected.assert_called_once_with([other, selected], selected)
        self.assertIs(ctrl.goals.grasp.call_args.args[0], selected)
        self.assertEqual(result["reviews"], 1)

    async def test_full_driver_also_confirms_the_selected_pill_before_motion(self):
        app, ctrl = self.app(Driver())
        view = app.see.candidates(None)[0]
        app.see.candidates = Mock(
            side_effect=[[view], [view], [replace(view, xy=(0.24, 0.01))]]
        )
        result = await app.run()
        self.assertEqual(result["outcome"], Outcome.UNKNOWN)
        self.assertIn("Unique selected pill", result["issue"])
        self.assertEqual(ctrl.actions, [])
