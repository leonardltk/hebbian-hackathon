"""Validate the wire formats without issuing a paid request or starting Codex."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from throwing import coach
from throwing.lane import fresh, practice


def lane():
    s = fresh("sim", 1.8)
    s["drops"] = 0
    practice(s)
    return s


class CoachTransports(unittest.IsolatedAsyncioTestCase):
    async def test_responses_schema_and_payload(self):
        state = lane()
        session = MagicMock()
        client = session.return_value.__aenter__.return_value
        client.post = MagicMock()
        reply = client.post.return_value.__aenter__.return_value
        reply.status = 200
        reply.json = AsyncMock(
            return_value={
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {
                                "type": "output_text",
                                "text": '{"policy":"balanced","reason":"One miss."}',
                            }
                        ],
                    }
                ],
            }
        )
        with (
            patch.dict(os.environ, {"OPENAI_API_KEY": "mock-key"}),
            patch.object(coach, "ClientSession", session),
        ):
            answer = await coach.advise(state, "openai")
        self.assertEqual(answer["policy"], "balanced")
        args, kwargs = client.post.call_args
        self.assertEqual(args[0], "https://api.openai.com/v1/responses")
        self.assertFalse(kwargs["allow_redirects"])
        self.assertFalse(kwargs["json"]["store"])
        self.assertTrue(kwargs["json"]["text"]["format"]["strict"])
        self.assertEqual(json.loads(kwargs["json"]["input"]), coach.packet(state))
        self.assertNotIn("mock-key", json.dumps(kwargs["json"]))

    async def test_local_command_is_ephemeral_and_uses_only_numeric_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp) / "fixture"
            stub.write_text(
                f"#!{Path(sys.executable).resolve()}\n"
                + """
import os,sys,json,pathlib
argv=sys.argv[1:]
assert argv[0]=="exec" and argv[-1]=="-"
assert all(arg in argv for arg in ("--ephemeral","--no-subagents","--ignore-user-config","--skip-git-repo-check"))
assert argv[argv.index("--sandbox")+1]=="read-only"
assert "RUA_API_TOKEN" not in os.environ and "OPENAI_API_KEY" not in os.environ
assert not pathlib.Path(".env").exists()
info=json.loads(sys.stdin.read().splitlines()[-1])
assert len(info["throws"])==1 and len(info["candidates"])==4
schema=pathlib.Path(argv[argv.index("--output-schema")+1])
assert not json.loads(schema.read_text())["additionalProperties"]
pathlib.Path(argv[argv.index("-o")+1]).write_text(json.dumps({"policy":"gentle","reason":"Stable."}))
"""
            )
            stub.chmod(0o700)
            with (
                patch.dict(
                    os.environ, {"RUA_API_TOKEN": "test", "OPENAI_API_KEY": "dummy"}
                ),
                patch.object(coach.shutil, "which", return_value=str(stub)),
            ):
                advice = await coach.advise(lane(), "codex")
            self.assertEqual(advice["engine"], "codex")
            self.assertEqual(advice["policy"], "gentle")
