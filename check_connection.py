"""Read the robot inventory and current joint positions, without taking control."""

import asyncio

from hebbian_rua import HttpError, RuaClient

from connection import describe, fresh_state, settings


async def check() -> None:
    url, robot, token = settings()
    print(f"Checking {url}  robot={robot or '(auto)'}", flush=True)
    async with (
        asyncio.timeout(10),
        RuaClient(url, robot=robot, bearer_token=token) as client,
    ):
        robots = await client.list_robots()
        if not robots:
            raise RuntimeError(
                "No accessible robots. Check the endpoint and credentials."
            )
        if not robot and len(robots) != 1:
            raise RuntimeError(
                "Set RUA_ROBOT to one of " + ", ".join(r.id for r in robots)
            )
        state = await fresh_state(client)
        print(f"Connected to {robot or robots[0].id}")
        describe(state)


if __name__ == "__main__":
    try:
        asyncio.run(check())
    except TimeoutError:
        raise SystemExit(
            "Connection timed out. Check RUA_API_URL and the controller."
        ) from None
    except (ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from None
    except (HttpError, OSError) as error:
        raise SystemExit(
            f"{type(error).__name__}. Check RUA_API_URL, RUA_ROBOT and access."
        ) from None
