"""Inspect the interval between two saved preflight samples without taking control."""

import argparse
import asyncio
import json
from pathlib import Path

from hebbian_rua import RuaClient
from hebbian_rua.client.contract.server_api import HistoryQuery, SessionQuery, UnixNanos

from .bench_sdk import CLOUD, credentials
from .journal import save
from .station import Station


def sample(source, station):
    if Station.load(source / "station.json").key != station.key:
        raise ValueError("The observation does not belong to the specified station")
    events = [
        json.loads(line) for line in (source / "events.jsonl").read_text().splitlines()
    ]
    (observed,) = (
        e["state"]
        for e in events
        if e["event"] == "feedback" and e["stage"] == "preflight"
    )
    if (
        observed["arm"] != station.identity.arm
        or observed["revision"] != station.identity.revision
    ):
        raise ValueError("Expected the same arm and revision")
    return {
        "time": observed["sampled_unix_nano"],
        "mode": observed["mode"],
        "command": (observed.get("last_command") or {}).get("command_id"),
        "joints_rad": observed["measured_joints"],
        "tool_m": observed["tool"]["position"],
    }


async def inspect(client, robot, before, after):
    if not int(before["time"]) < int(after["time"]):
        raise ValueError("Expected two time-ordered observations")
    bounds = {
        "from_unix_nano": UnixNanos(before["time"]),
        "until_unix_nano": UnixNanos(after["time"]),
    }
    sessions = await client.search_sessions(SessionQuery(**bounds))
    jobs = await client.search_history(HistoryQuery(**bounds, robot_id=robot))
    return {
        "mode": "read_only_history",
        "physical_commands": 0,
        "before": before,
        "after": after,
        "sessions_truncated": sessions.truncated,
        "history_truncated": jobs.truncated,
        "sessions": [
            {
                "id": s.id,
                "start_ns": s.started_unix_nano,
                "phase": s.phase.model_dump(mode="json"),
            }
            for s in sessions.sessions
            if s.robot_id == robot
        ],
        "jobs": [
            {
                "id": j.run_id,
                "submitted_ns": j.submitted_unix_nano,
                "session": j.session_id,
                "state": getattr(j.phase, "state", None),
            }
            for j in jobs.jobs
            if j.robot_id in (robot, None)
        ],
        "scope": "Session and job history cannot establish the motor power state, cause of a disable, or every direct control action.",
    }


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("station", "before", "after", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--robot", required=True)
    parser.add_argument("--use-rua-login", action="store_true")
    args = parser.parse_args()
    station = Station.load(args.station)
    if args.robot != station.identity.robot_id:
        parser.error("Select the exact station robot")
    before, after = (sample(path, station) for path in (args.before, args.after))
    args.output.mkdir(parents=True, exist_ok=False, mode=0o700)
    async with RuaClient(
        CLOUD, robot=args.robot, bearer_token=credentials(args.use_rua_login)
    ) as client:
        report = await inspect(client, args.robot, before, after)
    save(args.output / "history.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
