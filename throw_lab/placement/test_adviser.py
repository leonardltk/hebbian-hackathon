"""Offline adviser contract checks with fake Responses clients only."""

import asyncio
import base64
import struct
import unittest
import zlib
from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from .adviser import Advice, AstraAdviser, _png_data_url


def response(**changes):
    values = {
        "status": "completed",
        "model": "actual-model-snapshot",
        "id": "resp_fake",
        "output": [
            SimpleNamespace(
                type="message", content=[SimpleNamespace(type="output_text")]
            )
        ],
        "output_parsed": {
            "decision": "confirm",
            "summary": "The visible pill axis is clear.",
            "axis_deg": 32.5,
            "candidate_index": 0,
        },
    }
    values.update(changes)
    return SimpleNamespace(**values)


class FakeClient:
    def __init__(self, result=None, error=None):
        self.result = result if result is not None else response()
        self.error = error
        self.requests = []
        self.options = []
        self.closed = False
        self.responses = self

    def with_options(self, **options):
        self.options.append(options)
        return self

    async def parse(self, **request):
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        return self.result

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        self.closed = True


class AdviserTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.image = np.zeros((3, 4, 3), dtype=np.uint8)
        self.context = {"candidates": [{"label": "pill"}]}

    async def review(self, client):
        return await AstraAdviser(client=client).review(
            "Select the pill and estimate its axis.",
            self.context,
            {"overhead": self.image},
        )

    async def test_structured_multimodal_contract_and_metadata(self):
        client = FakeClient()
        advice = await self.review(client)
        self.assertEqual(advice.decision, "confirm")
        self.assertEqual(advice.axis_deg, 32.5)
        self.assertEqual(advice.candidate_index, 0)
        self.assertEqual(advice.actual_model, "actual-model-snapshot")
        self.assertEqual(advice.response_id, "resp_fake")
        with self.assertRaises(FrozenInstanceError):
            advice.decision = "stop"
        self.assertEqual(client.options, [{"max_retries": 0}])
        self.assertFalse(client.closed)
        self.assertEqual(len(client.requests), 1)
        request = client.requests[0]
        self.assertEqual(request["model"], "gpt-6.3-astra")
        self.assertFalse(request["store"])
        self.assertEqual(request["tools"], [])
        self.assertEqual(request["tool_choice"], "none")
        content = request["input"][0]["content"]
        self.assertIn("Select the pill", content[0]["text"])
        self.assertIn('"candidates"', content[0]["text"])
        self.assertEqual(content[1]["text"], "Image: overhead")
        self.assertTrue(content[2]["image_url"].startswith("data:image/png;base64,"))

    async def test_exception_review_without_images(self):
        result = response(
            output_parsed={
                "decision": "stop",
                "summary": "Operator review is required.",
                "axis_deg": None,
                "candidate_index": None,
            }
        )
        client = FakeClient(result)
        advice = await AstraAdviser("configured-model", client=client).review(
            "Feedback was interrupted.", {"job_id": "job_fake"}, {}
        )
        self.assertEqual(advice.decision, "stop")
        self.assertEqual(advice.actual_model, "actual-model-snapshot")
        self.assertEqual(client.requests[0]["model"], "configured-model")
        self.assertEqual(len(client.requests[0]["input"][0]["content"]), 1)

    async def test_invalid_incomplete_or_rejected_output_never_confirms(self):
        bad_responses = [
            response(status="incomplete"),
            response(status="failed"),
            response(error={"message": "private details"}),
            response(incomplete_details={"reason": "max_output_tokens"}),
            response(output_parsed=None),
            response(output_parsed="not structured"),
            response(output_parsed={"decision": "confirm"}),
            response(output=[]),
            response(model=None),
            response(id=""),
            response(output=[SimpleNamespace(type="function_call")]),
            response(
                output=[
                    SimpleNamespace(
                        type="message", content=[SimpleNamespace(type="refusal")]
                    )
                ]
            ),
        ]
        for bad in bad_responses:
            with self.subTest(response=bad):
                advice = await self.review(FakeClient(bad))
                self.assertEqual(advice.decision, "stop")
                self.assertIsNone(advice.axis_deg)
                self.assertIsNone(advice.candidate_index)
                self.assertEqual(
                    advice.summary, "Adviser review unavailable or invalid."
                )

    async def test_invalid_fields_never_confirm(self):
        invalid_fields = [
            {"decision": "execute"},
            {"summary": "  "},
            {"axis_deg": float("nan")},
            {"axis_deg": float("inf")},
            {"axis_deg": -1.0},
            {"axis_deg": 180.0},
            {"candidate_index": -1},
            {"candidate_index": 1},
            {"candidate_index": True},
            {"candidate_index": "0"},
            {"decision": "reobserve"},
            {"unexpected": "extra"},
        ]
        for fields in invalid_fields:
            with self.subTest(fields=fields):
                parsed = dict(response().output_parsed, **fields)
                advice = await self.review(FakeClient(response(output_parsed=parsed)))
                self.assertEqual(advice.decision, "stop")

    async def test_axis_requires_explicit_overhead_image(self):
        advice = await AstraAdviser(client=FakeClient()).review(
            "Estimate axis.", self.context, {"wrist": self.image}
        )
        self.assertEqual(advice.decision, "stop")

    async def test_wrist_axis_requires_explicit_image_frame(self):
        for name, expected in (("wrist", "confirm"), ("side", "stop")):
            advice = await AstraAdviser(client=FakeClient()).review(
                "Estimate the image axis.",
                dict(self.context, axis_view=name),
                {name: self.image},
            )
            self.assertEqual(advice.decision, expected)

    async def test_nonfinite_context_and_invalid_images_make_no_request(self):
        for image in (
            np.zeros((2, 3, 3)),
            np.zeros((2, 3), dtype=np.uint8),
            np.zeros((0, 3, 3), dtype=np.uint8),
            np.zeros((2, 3, 4), dtype=np.uint8),
        ):
            client = FakeClient()
            advice = await AstraAdviser(client=client).review(
                "Review.", self.context, {"overhead": image}
            )
            self.assertEqual(advice.decision, "stop")
            self.assertEqual(client.requests, [])
        client = FakeClient()
        advice = await AstraAdviser(client=client).review(
            "Review.", {"x": float("nan")}, {}
        )
        self.assertEqual(advice.decision, "stop")
        self.assertEqual(client.requests, [])

    async def test_api_error_is_redacted_and_not_retried(self):
        client = FakeClient(error=RuntimeError("secret token, speculative diagnosis"))
        advice = await self.review(client)
        self.assertEqual(advice.decision, "stop")
        self.assertNotIn("secret", advice.summary)
        self.assertEqual(advice.actual_model, "")
        self.assertEqual(advice.response_id, "")
        self.assertEqual(len(client.requests), 1)

    async def test_cancellation_propagates(self):
        with self.assertRaises(asyncio.CancelledError):
            await self.review(FakeClient(error=asyncio.CancelledError()))

    async def test_created_client_closes_on_success_and_failure(self):
        for error in (None, RuntimeError("offline failure")):
            client = FakeClient(error=error)
            with patch(
                "throw_lab.placement.adviser.AsyncOpenAI", return_value=client
            ) as constructor:
                await self.review_created_client()
            constructor.assert_called_once_with(max_retries=0, timeout=45)
            self.assertTrue(client.closed)

    async def review_created_client(self):
        return await AstraAdviser().review(
            "Review.", self.context, {"overhead": self.image}
        )

    def test_png_is_lossless_rgb_including_noncontiguous_input(self):
        rgb = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)[:, ::-1]
        png = base64.b64decode(_png_data_url(rgb).split(",", 1)[1])
        self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
        offset = 8
        compressed = b""
        while offset < len(png):
            length = struct.unpack("!I", png[offset : offset + 4])[0]
            kind = png[offset + 4 : offset + 8]
            payload = png[offset + 8 : offset + 8 + length]
            crc = struct.unpack("!I", png[offset + 8 + length : offset + 12 + length])[
                0
            ]
            self.assertEqual(crc, zlib.crc32(kind + payload))
            if kind == b"IHDR":
                self.assertEqual(
                    struct.unpack("!IIBBBBB", payload), (4, 3, 8, 2, 0, 0, 0)
                )
            if kind == b"IDAT":
                compressed += payload
            offset += length + 12
        self.assertEqual(
            zlib.decompress(compressed), b"".join(b"\0" + row.tobytes() for row in rgb)
        )

    def test_model_required(self):
        with self.assertRaises(ValueError):
            AstraAdviser("")
        self.assertEqual(Advice("stop", "Stopped.", "", "").axis_deg, None)


if __name__ == "__main__":
    unittest.main()
