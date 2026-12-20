"""Offline function-selection contract tests. No API or equipment access."""

import asyncio
import json
import unittest
from dataclasses import FrozenInstanceError
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

from .react import AstraLoop

SCENE = {
    "support": "on_plate",
    "visibility": "complete",
    "clearance": "clear",
    "selection": "only_accessible",
    "distractors": "absent",
}


def call(name="pick_and_verify", arguments=None, **changes):
    values = {
        "type": "function_call",
        "name": name,
        "arguments": (
            json.dumps({"axis_deg": 31.5, "candidate_index": 0})
            if arguments is None
            else arguments
        ),
        "call_id": "call_fake",
        "status": "completed",
    }
    values.update(changes)
    return NS(**values)


def response(**changes):
    values = {
        "model": "actual-snapshot",
        "id": "resp_fake",
        "status": "completed",
        "output": [NS(type="reasoning"), call()],
    }
    values.update(changes)
    return NS(**values)


class FakeClient:
    def __init__(self, result=None, error=None):
        self.result = response() if result is None else result
        self.error = error
        self.options = []
        self.requests = []
        self.closed = False
        self.responses = self

    def with_options(self, **kwargs):
        self.options.append(kwargs)
        return self

    async def create(self, **kwargs):
        self.requests.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.result

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        self.closed = True


class LoopTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.allowed = ("pick_and_verify", "reobserve", "stop")
        self.context = {"candidates": [{"pixel": [20, 30]}], "prior_results": []}
        self.images = {"wrist": np.zeros((3, 4, 3), dtype=np.uint8)}

    async def choose(self, client):
        return await AstraLoop(client=client).choose(
            self.allowed, self.context, self.images
        )

    async def test_single_pick_and_request_contract(self):
        client = FakeClient()
        choice = await self.choose(client)
        self.assertEqual(choice.tool, "pick_and_verify")
        self.assertEqual(choice.axis_deg, 31.5)
        self.assertEqual(choice.candidate_index, 0)
        self.assertEqual(choice.actual_model, "actual-snapshot")
        self.assertEqual(choice.response_id, "resp_fake")
        self.assertEqual(choice.call_id, "call_fake")
        with self.assertRaises(FrozenInstanceError):
            choice.tool = "stop"
        self.assertEqual(client.options, [{"max_retries": 0}])
        self.assertFalse(client.closed)
        request = client.requests[0]
        self.assertEqual(request["model"], "gpt-6.3-astra")
        self.assertFalse(request["store"])
        self.assertFalse(request["parallel_tool_calls"])
        self.assertEqual(request["tool_choice"], "required")
        self.assertNotIn("previous_response_id", request)
        self.assertEqual([t["name"] for t in request["tools"]], list(self.allowed))
        for tool in request["tools"]:
            self.assertTrue(tool["strict"])
            self.assertFalse(tool["parameters"]["additionalProperties"])
        pick = request["tools"][0]["parameters"]
        self.assertEqual(pick["required"], ["axis_deg", "candidate_index"])
        content = request["input"][0]["content"]
        self.assertEqual(json.loads(content[0]["text"]), self.context)
        self.assertEqual(content[1]["text"], "Image: wrist")
        self.assertTrue(content[2]["image_url"].startswith("data:image/png;base64,"))

    async def test_all_no_argument_task_tools(self):
        names = (
            "survey_cup",
            "locate_pill",
            "transfer_to_cup",
            "release_and_verify",
            "reobserve",
            "stop",
        )
        for name in names:
            with self.subTest(name=name):
                client = FakeClient(response(output=[call(name, "{}")]))
                choice = await AstraLoop("configured-model", client=client).choose(
                    (name,), {}, {}
                )
                self.assertEqual(choice.tool, name)
                self.assertIsNone(choice.axis_deg)
                self.assertEqual(client.requests[0]["model"], "configured-model")
                self.assertEqual(
                    client.requests[0]["tools"][0]["parameters"]["properties"], {}
                )

    async def test_rejected_incomplete_unknown_or_multiple_calls_stop(self):
        bad = [
            response(status="incomplete"),
            response(status="failed"),
            response(error={"message": "private"}),
            response(incomplete_details={"reason": "length"}),
            response(model=""),
            response(id=None),
            response(output=[]),
            response(output=[call(), call()]),
            response(output=[call("unknown", "{}")]),
            response(output=[call(call_id="")]),
            response(output=[call(status="in_progress")]),
            response(output=[NS(type="message", content=[NS(type="refusal")])]),
            response(
                output=[call(), NS(type="message", content=[NS(type="output_text")])]
            ),
        ]
        for result in bad:
            with self.subTest(response=result):
                choice = await self.choose(FakeClient(result))
                self.assertEqual(choice.tool, "stop")
                self.assertIsNone(choice.axis_deg)
                self.assertIsNone(choice.candidate_index)

    async def test_invalid_or_ambiguous_arguments_stop(self):
        bad = [
            "not json",
            "null",
            "[]",
            "{}",
            '{"axis_deg": 31, "axis_deg": 32, "candidate_index": 0}',
            '{"axis_deg": NaN, "candidate_index": 0}',
        ]
        for args in (
            {"axis_deg": 180, "candidate_index": 0},
            {"axis_deg": -1, "candidate_index": 0},
            {"axis_deg": True, "candidate_index": 0},
            {"axis_deg": 30, "candidate_index": True},
            {"axis_deg": "30", "candidate_index": 0},
            {"axis_deg": 30, "candidate_index": 1},
            {"axis_deg": 30, "candidate_index": -1},
            {"axis_deg": 30, "candidate_index": 0, "x": 0.3},
        ):
            bad.append(json.dumps(args))
        for arguments in bad:
            with self.subTest(arguments=arguments):
                result = response(output=[call(arguments=arguments)])
                self.assertEqual((await self.choose(FakeClient(result))).tool, "stop")
        result = response(output=[call("reobserve", '{"x": 3}')])
        self.assertEqual((await self.choose(FakeClient(result))).tool, "stop")

    async def test_pick_requires_wrist_image_and_candidates(self):
        for context, images in (({}, self.images), (self.context, {})):
            choice = await AstraLoop(client=FakeClient()).choose(
                self.allowed, context, images
            )
            self.assertEqual(choice.tool, "stop")

    async def test_bad_inputs_do_not_call_api(self):
        inputs = [
            ((), {}, {}),
            (("unknown",), {}, {}),
            (("stop", "stop"), {}, {}),
            (("stop",), {"x": float("nan")}, {}),
            (("stop",), {}, {"wrist": np.zeros((3, 4))}),
        ]
        for allowed, context, images in inputs:
            client = FakeClient()
            choice = await AstraLoop(client=client).choose(allowed, context, images)
            self.assertEqual(choice.tool, "stop")
            self.assertEqual(client.requests, [])

    async def test_api_exception_stops_without_retry_or_error_text(self):
        client = FakeClient(error=RuntimeError("private secret"))
        choice = await self.choose(client)
        self.assertEqual(choice.tool, "stop")
        self.assertEqual(choice.actual_model, "")
        self.assertEqual(len(client.requests), 1)
        self.assertNotIn("secret", repr(choice))

    async def test_cancellation_propagates(self):
        with self.assertRaises(asyncio.CancelledError):
            await self.choose(FakeClient(error=asyncio.CancelledError()))

    async def test_owned_client_cleanup(self):
        for error in (None, RuntimeError("offline")):
            client = FakeClient(error=error)
            with patch(
                "throw_lab.placement.react.AsyncOpenAI", return_value=client
            ) as factory:
                await AstraLoop().choose(self.allowed, self.context, self.images)
            factory.assert_called_once_with(max_retries=0, timeout=45)
            self.assertTrue(client.closed)

    async def test_scene_is_required_and_cannot_approve_a_blocked_grasp(self):
        for scene in (
            None,
            SCENE | {"clearance": "obstructed"},
            SCENE | {"visibility": "partly_occluded"},
            SCENE | {"support": "off_plate"},
            SCENE | {"selection": "ambiguous"},
            SCENE | {"unexpected": "field"},
        ):
            args = json.dumps(
                {"scene_assessment": scene, "candidate_index": 0, "axis_deg": 10}
            )
            client = FakeClient(response(output=[call(arguments=args)]))
            result = await AstraLoop(client=client).choose(
                ("pick_and_verify", "stop"),
                self.context | {"assess_scene": True},
                self.images,
            )
            self.assertEqual(result.tool, "stop")
            self.assertIsNone(result.scene_assessment)
            self.assertEqual(len(client.requests), 1)

    def test_model_identifier_required(self):
        with self.assertRaises(ValueError):
            AstraLoop("")


if __name__ == "__main__":
    unittest.main()
