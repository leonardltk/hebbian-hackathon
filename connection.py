"""Read only this checkout's configuration. Never auto-discover a parent .env."""

import asyncio
import os
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv
from hebbian_rua import RobotState, RuaClient

DEFAULT_URL = "http://127.0.0.1:8792"


def settings() -> tuple[str, str | None, str | None]:
    load_dotenv(Path(__file__).with_name(".env"), override=False, interpolate=False)
    url = os.getenv("RUA_API_URL", DEFAULT_URL).strip().rstrip("/")
    parsed = urlsplit(url)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(
            "RUA_API_URL must be an HTTP(S) origin without credentials or a path."
        )
    token = os.getenv("RUA_API_TOKEN") or None
    if (
        token
        and parsed.scheme != "https"
        and parsed.hostname not in {"127.0.0.1", "::1", "localhost"}
    ):
        raise ValueError("Use HTTPS for an authenticated remote server.")
    return url, os.getenv("RUA_ROBOT") or None, token


async def fresh_state(client: RuaClient) -> RobotState:
    """Require two distinct samples. A responding HTTP port alone isn't enough."""
    first = await client.state()
    stamps = {a.arm: a.sampled_unix_nano for a in first.arms}
    for _ in range(20):
        await asyncio.sleep(0.1)
        state = await client.state()
        if state.arms and all(
            arm.measured_joints
            and arm.sampled_unix_nano is not None
            and arm.sampled_unix_nano != stamps.get(arm.arm)
            for arm in state.arms
        ):
            return state
    raise RuntimeError(
        "No fresh joint feedback. Check the selected controller and simulator."
    )


def describe(state: RobotState) -> None:
    print(f"Profile {state.robot} | joints {', '.join(state.joint_names)}")
    for arm in state.arms:
        print(
            f"{arm.arm} {arm.mode.value}  {[round(q, 4) for q in arm.measured_joints]}"
            f"  gripper={arm.gripper_opening}  fault={arm.fault}"
        )


def require_simulator(state: RobotState) -> None:
    if state.robot != "so101-mujoco" or [arm.arm for arm in state.arms] != ["arm"]:
        raise RuntimeError("Agent requires the single-arm SO-101 MuJoCo simulator.")
    arm = state.arms[0]
    if (
        arm.fault
        or arm.interlocks
        or arm.active_trip
        or arm.mode.value not in {"disabled", "holding"}
    ):
        raise RuntimeError(
            "The simulated arm is not ready. Check feedback, faults and active jobs."
        )
