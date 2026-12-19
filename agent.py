"""A bounded OpenAI Responses loop for one verified SO-101 MuJoCo arm."""

import argparse
import asyncio
import json
import os

from hebbian_rua import HttpError, RobotTools, RuaClient
from hebbian_rua.client.llm.openai import OpenAIRobotTools
from openai import APIError, APIStatusError, AsyncOpenAI

from connection import describe, fresh_state, require_simulator, settings


async def run_task(
    server: RuaClient, model: str, task: str, cameras: list[str]
) -> None:
    robot = RobotTools(server, "arm", required_cameras=cameras)
    adapter = OpenAIRobotTools(robot)
    instructions = (
        "Control the simulated SO-101 using the supplied tools. "
        "Follow the task precisely. Use a single short action at a time. "
        "Read the result and new state before acting again. "
        "Do not repeat a successful action. Report the measured result and stop. "
        "If blocked, explain the problem. Robot context: "
        + json.dumps(await robot.context())
    )
    messages = [{"role": "user", "content": task}]
    previous = None
    arm = server.arm("arm")
    if (await arm.state()).mode.value != "holding" and not (
        await arm.enable()
    ).completed:
        raise RuntimeError("Simulator rejected enable.")
    try:
        async with AsyncOpenAI(timeout=45, max_retries=0) as ai:
            for step in range(1, 7):
                require_simulator(await fresh_state(server))
                obs = await adapter.observe()
                response = await ai.responses.create(
                    model=model,
                    tools=adapter.tools,
                    instructions=instructions,
                    input=[*messages, obs.message],
                    previous_response_id=previous,
                    store=True,
                    parallel_tool_calls=False,
                )
                if response.status != "completed":
                    raise RuntimeError(f"Model response was {response.status}.")
                if not adapter.tool_calls(response):
                    print(response.output_text)
                    return
                require_simulator(await fresh_state(server))
                turn = await adapter.execute(
                    response,
                    expected_revisions=obs.revisions,
                    include_model_output=False,
                )
                for result in turn.results:
                    print(
                        f"Turn {step} | {result.call.name} | "
                        f"{'error' if result.is_error else 'ok'} | {result.text[:280]}",
                        flush=True,
                    )
                if turn.should_stop:
                    raise RuntimeError("RUA halted or interrupted a tool call.")
                describe(await fresh_state(server))
                previous, messages = response.id, turn.messages
        raise RuntimeError("Six-turn limit reached. Check the arm before retrying.")
    finally:
        await robot.cancel_active_jobs()


async def main() -> None:
    url, robot, token = settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task")
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL") or "gpt-6.3-astra")
    parser.add_argument(
        "--camera", choices=["sim_overview", "sim_wrist"], action="append", default=[]
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        required=True,
        help="Confirm you have verified the target is a simulator.",
    )
    args = parser.parse_args()
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit(
            "The agent needs OPENAI_API_KEY. The connection check does not."
        )
    print(f"Simulation | {url} | {robot or '(auto)'} | {args.model}", flush=True)
    async with (
        asyncio.timeout(120),
        RuaClient(url, robot=robot, bearer_token=token) as server,
    ):
        state = await fresh_state(server)
        require_simulator(state)
        describe(state)
        async with server.session(record=False):
            await run_task(server, args.model, args.task, args.camera)
        describe(await fresh_state(server))


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except APIStatusError as error:
        raise SystemExit(
            f"OpenAI API returned {error.status_code} ({error.code})."
        ) from None
    except TimeoutError:
        raise SystemExit("Timed out. Recheck the simulator and model access.") from None
    except (RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from None
    except (HttpError, OSError, APIError) as error:
        raise SystemExit(
            f"{type(error).__name__}. Check the connection and model settings."
        ) from None
