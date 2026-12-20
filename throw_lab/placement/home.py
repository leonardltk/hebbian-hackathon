"""Prepare a supported low start under the placement launcher's exclusive lock."""

import json
import os
from tempfile import NamedTemporaryFile

from hebbian_rua import RuaClient

from ..trials.vision import Unobserved
from .bench_sdk import CLOUD, credentials, reviewed_start
from .journal import Journal, save
from .rehearsal import rehearse
from .startup import startup_reset
from .station import Registrations, Start, Station, same_start


async def candidate(folder, base, station, maps, state):
    new = Station.model_validate(
        {
            **station.model_dump(),
            "rest": state.measured_joints,
            "rest_opening": state.gripper_opening,
        }
    )
    updated = Registrations.model_validate(
        {**maps.model_dump(), "station_key": new.key}
    )
    updated.validate_for(new)
    start = Start.measured(new, state)
    save(base / "station.json", new.model_dump())
    save(base / "survey.json", updated.model_dump())
    save(base / "start.json", start.model_dump())
    for i in (1, 2):
        name = f"plan-{i}.json"
        plan = json.loads((folder / name).read_bytes())
        if plan["station_key"] != station.key:
            raise Unobserved("The rehearsal plan belongs to another station")
        plan["station_key"] = new.key
        for step in plan["actions"]:
            if step["stage"] == "restore":
                step["action"]["gripper_opening"] = start.jaw
        save(base / name, plan)
        output = base / f"rehearsal-{i}"
        print(
            f"Simulating empty-arm route {i} of 2. Keep the arm disabled.", flush=True
        )
        await rehearse(new, base / name, output, start=start)
        if reviewed_start(output, new) != start:
            raise Unobserved("The rehearsal did not verify the measured home")
    return new, updated


def activate(path, config, base, station):
    updated = dict(
        config,
        station=base.name,
        station_key=station.key,
        rehearsal=f"{base.name}/rehearsal-1",
        upright_reference=None,
    )
    save(base / "previous-config.json", config)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        json.dump(updated, stream, indent=2)
        stream.write("\n")
    if json.loads(path.read_bytes()) != config:
        os.unlink(stream.name)
        raise Unobserved("Bench settings changed during registration")
    os.replace(stream.name, path)
    return updated


async def prepare(path, config, station, maps, base):
    runs = base.parent
    maps.validate_for(station)
    reviewed_start(runs / config["rehearsal"], station)
    log = Journal(base)
    updated = None

    async def register(state):
        nonlocal updated
        if same_start(station, state):
            save(base / "start.json", Start.measured(station, state).model_dump())
        else:
            updated = await candidate(
                runs / config["station"], base, station, maps, state
            )

    async with RuaClient(
        CLOUD, robot=config["robot"], bearer_token=credentials(True)
    ) as client:
        await startup_reset(client, station, None, log, register=register)
    if updated:
        station, maps = updated
        config = activate(path, config, base, station)
    print("Measured home verified. Keep hands out of both camera views.", flush=True)
    return config, station, maps
