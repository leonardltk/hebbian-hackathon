"""Optional OpenAI feedback. A model chooses a bounded strategy, never a command."""

import asyncio
import json
import os
import shutil
import tempfile
from pathlib import Path

from aiohttp import ClientSession, ClientTimeout

from .lane import Problem, check
from .learning import next_plan

MODEL = "gpt-6.3-astra"
POLICIES = ["gentle", "balanced", "decisive", "repeat"]
SCHEMA = {
    "type": "object",
    "properties": {
        "policy": {"type": "string", "enum": POLICIES},
        "reason": {"type": "string"},
    },
    "required": ["policy", "reason"],
    "additionalProperties": False,
}
INSTRUCTION = """You coach Throw Again, an SO-101 throwing a lightweight prop into a box.
Choose one of the four provided corrections using the measured landing history.
Use gentle for scatter or alternating misses, balanced for a normal miss, decisive
for consistent misses, repeat when near centre. x is forward and y is left in mm.
Positive aim turns right in degrees. Speed is a rad/s cap. Release is the percent
of the swing when opening starts. Do not issue commands, request tools or change
limits. Explain your choice in one sentence under 105 characters, referencing the
measurements. Do not claim success on a future throw. Return only the JSON answer."""


def packet(state):
    rows = [
        {
            "point": r["point"],
            "hit": r["hit"],
            "target": r["target"],
            "plan": {k: r["plan"][k] for k in ("speed", "release", "aim")},
        }
        for r in state["records"]
        if r["plan"]["kind"] == "throw" and r["point"] is not None
    ][-10:]
    check(rows and not state["drops"], "Score a measured throw before asking Astra.")
    return {
        "source": state["mode"],
        "target": state["target"],
        "throws": rows,
        "candidates": {p: next_plan(state, p) for p in POLICIES},
    }


def parse_answer(raw, engine):
    data = json.loads(raw)
    check(
        isinstance(data, dict)
        and set(data) == {"policy", "reason"}
        and data["policy"] in POLICIES
        and isinstance(data["reason"], str)
        and 0 < len(data["reason"].strip()) <= 220,
        "Invalid model answer. Local feedback is unchanged.",
    )
    return {**data, "engine": engine, "model": MODEL}


async def responses(payload):
    key = os.environ.get("OPENAI_API_KEY")
    check(key, "Set OPENAI_API_KEY on the laptop to use the Responses API.")
    body = {
        "model": MODEL,
        "store": False,
        "instructions": INSTRUCTION,
        "input": json.dumps(payload),
        "text": {
            "format": {
                "type": "json_schema",
                "name": "throw_advice",
                "schema": SCHEMA,
                "strict": True,
            }
        },
    }
    async with (
        ClientSession(timeout=ClientTimeout(total=22)) as session,
        session.post(
            "https://api.openai.com/v1/responses",
            json=body,
            headers={"Authorization": f"Bearer {key}"},
            allow_redirects=False,
        ) as r,
    ):
        check(
            r.status == 200,
            f"OpenAI returned HTTP {r.status}. Local feedback is unchanged.",
        )
        reply = await r.json()
    check(
        reply["status"] == "completed",
        "OpenAI did not finish. Local feedback is unchanged.",
    )
    return "".join(
        c["text"]
        for v in reply["output"]
        if v["type"] == "message"
        for c in v["content"]
        if c["type"] == "output_text"
    )


async def codex(payload):
    # An ephemeral, read-only invocation in a separate directory. Never pass
    # credentials, paths, webcam frames or user-provided prompts to the coach.
    executable = shutil.which("codex")
    check(executable, "Codex CLI unavailable. Use local feedback or the Responses API.")
    env = {
        k: os.environ[k]
        for k in ("HOME", "PATH", "TMPDIR", "LANG", "CODEX_HOME")
        if k in os.environ
    }
    with tempfile.TemporaryDirectory(prefix="throw-coach-") as work:
        schema = Path(work) / "schema.json"
        out = Path(work) / "answer.json"
        schema.write_text(json.dumps(SCHEMA))
        process = await asyncio.create_subprocess_exec(
            executable,
            "exec",
            "--ephemeral",
            "--no-subagents",
            "--ignore-user-config",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
            "--model",
            MODEL,
            "--output-schema",
            str(schema),
            "-o",
            str(out),
            "-",
            env=env,
            cwd=work,
            stdin=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
        )
        try:
            await asyncio.wait_for(
                process.communicate(
                    (INSTRUCTION + "\n" + json.dumps(payload)).encode()
                ),
                45,
            )
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()
        check(
            process.returncode == 0 and out.exists(),
            "Codex CLI failed. Check sign-in. Local feedback is unchanged.",
        )
        return out.read_text()


async def advise(state, engine):
    check(engine in ("codex", "openai"), "Choose a configured coach.")
    payload = packet(state)
    try:
        raw = await (codex if engine == "codex" else responses)(payload)
        return parse_answer(raw, engine)
    except Problem:
        raise
    except Exception as exc:
        raise Problem("Astra unavailable. Local feedback is unchanged.") from exc
