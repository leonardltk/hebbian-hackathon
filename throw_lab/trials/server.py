"""Own one private RUA simulator process. Never attach to a configured endpoint."""

import asyncio
import gzip
import json
import os
import shutil
import socket
import subprocess
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from hebbian_rua import RuaClient
from hebbian_rua.client.contract.server_api import ArmMode, ControllerKind

from ..physics import ROBOT, ROOT

RUA = ROBOT.parents[1]
SERVER = ROOT / ".local/rua-build/target/debug/hebbian-rua-server"
PROFILE_PATH = "examples/mujoco_sim/profiles/single.toml"


def configure(directory):
    """Resolve the checkout's flat and nested layouts without modifying it."""
    robots = directory / "robots"
    arm = robots / "so101"
    shutil.copytree(ROBOT / "profiles", arm / "profiles")
    assets = (
        ROBOT / "model" if (ROBOT / "model/robot-assemblies.toml").is_file() else ROBOT
    )
    (arm / "model").symlink_to(assets, target_is_directory=True)
    (directory / "controllers").mkdir()
    config = directory / "server.json"
    config.write_text(json.dumps({"files_directory": str(RUA)}))
    controller = {
        "controller": "main",
        "revision": 1,
        "provisioning": {
            "deployment": {"mode": "simulator"},
            "arms": {
                "arm": {
                    "source": "profile",
                    "profile": PROFILE_PATH,
                    "profile_arm": "arm",
                }
            },
        },
    }
    (directory / "controllers/main.json").write_text(json.dumps(controller))
    options = [
        "--local-only-no-remote-cameras",
        "--config",
        str(config),
        "--configuration-directory",
        str(directory),
    ]
    env = {k: os.environ[k] for k in ("PATH", "LANG", "TMPDIR") if k in os.environ}
    env.update(
        HOME=str(directory),
        HEBBIAN_PROFILE_DIRECTORY=str(robots),
        RUA_WORKSPACE_DATABASE=str(directory / "workspace.sqlite3"),
        TOKIO_WORKER_THREADS="2",
        RAYON_NUM_THREADS="2",
    )
    return options, env


def check_setup(directory, options, env):
    if not SERVER.is_file():
        raise FileNotFoundError(f"Build the local RUA server first. Expected {SERVER}")
    check = subprocess.run(
        [SERVER, "check-setup", *options],
        cwd=directory,
        env=env,
        capture_output=True,
        timeout=30,
        text=True,
        check=False,
    )
    if check.returncode:
        raise RuntimeError(f"RUA check-setup failed: {check.stderr or check.stdout}")
    setup = json.loads(check.stdout)
    if set(setup["groups"]) != {"main"}:
        raise RuntimeError("Unexpected RUA controller configuration")
    return setup


def addresses():
    with socket.socket() as api, socket.socket() as media:
        api.bind(("127.0.0.1", 0))
        media.bind(("127.0.0.1", 0))
        return tuple(f"127.0.0.1:{sock.getsockname()[1]}" for sock in (api, media))


def check_process(process, log):
    if process.returncode is not None:
        raise RuntimeError(
            f"Local simulator exited ({process.returncode}): {log.read_text()[-3000:]}"
        )


async def ready(client, process, plant, log):
    previous = None
    async with asyncio.timeout(35):
        while True:
            check_process(process, log)
            plant.check()
            try:
                state = await client.state()
            except (OSError, ConnectionError):
                await asyncio.sleep(0.1)
                continue
            if state.robot != "so101-mujoco" or [a.arm for a in state.arms] != ["arm"]:
                raise RuntimeError("Unexpected simulator identity")
            arm = state.arms[0]
            stamp = arm.sampled_unix_nano
            if (
                stamp
                and previous
                and previous != stamp
                and arm.measured_joints is not None
            ):
                if arm.mode != ArmMode.disabled or arm.controller != ControllerKind.ik:
                    raise RuntimeError(
                        "Expected a disabled SO-101 simulator with planned joint control"
                    )
                if arm.fault or arm.active_trip or arm.interlocks or arm.active_command:
                    raise RuntimeError(
                        f"Simulator unavailable: {arm.fault} {arm.active_trip} {arm.interlocks}"
                    )
                return arm
            previous = stamp
            await asyncio.sleep(0.1)


@asynccontextmanager
async def simulator(plant, output):
    """Start and stop the server, plant transport, and local SDK session together."""
    if os.environ.get("RUA_ROBOT"):
        raise RuntimeError("Unset RUA_ROBOT for an isolated simulator run")
    output.mkdir(parents=True, exist_ok=False)
    log = output / "server.log"
    with (
        tempfile.TemporaryDirectory(prefix="throw-", dir="/tmp") as folder,
        log.open("xb") as stream,
    ):
        directory = Path(folder)
        options, env = configure(directory)
        setup = check_setup(directory, options, env)
        (output / "setup.json").write_text(json.dumps(setup, indent=2))
        work = directory / "run"
        work.mkdir()
        address, media = addresses()
        process = await asyncio.create_subprocess_exec(
            SERVER,
            "serve",
            *options,
            "--work-directory",
            str(work),
            "--http-address",
            address,
            "--media-address",
            media,
            "--simulator-connect-seconds",
            "60",
            cwd=directory,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
        try:
            async with asyncio.timeout(30):
                while not (work / "arm.plant.sock").is_socket():
                    check_process(process, log)
                    await asyncio.sleep(0.05)
            if json.loads((work / ".simulator-arms.json").read_text()) != ["arm"]:
                raise RuntimeError("Unexpected simulator manifest")
            plant.start(work)
            async with RuaClient(f"http://{address}") as client:
                initial = await ready(client, process, plant, log)
                async with client.session(record=False):
                    arm = client.arm("arm")
                    enabled = await arm.enable(expected_revision=initial.revision)
                    if not enabled.completed:
                        raise RuntimeError(f"Simulator enable failed: {enabled}")
                    try:
                        async with asyncio.timeout(2):
                            while (await arm.state()).mode == ArmMode.disabled:
                                await asyncio.sleep(0.02)
                        yield client
                    finally:
                        # A placement rehearsal can exercise a normal return itself.
                        if (await arm.state()).mode != ArmMode.disabled:
                            disabled = await arm.disable(immediately=True)
                            if not disabled.completed:
                                raise RuntimeError(
                                    f"Simulator disable failed: {disabled}"
                                )
        finally:
            if process.returncode is None:
                process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), 5)
                except TimeoutError:
                    process.kill()
                    await process.wait()
            plant.join()
            for trace in (directory / "recordings/api-groups/traces/main").glob(
                "*.jsonl"
            ):
                with (
                    trace.open("rb") as source,
                    gzip.open(
                        output / (trace.name + ".gz"), "wb", compresslevel=1
                    ) as dest,
                ):
                    shutil.copyfileobj(source, dest)
