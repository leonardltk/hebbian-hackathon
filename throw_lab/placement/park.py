"""Complete the normal RUA return from a verified empty survey hover."""

import argparse
import asyncio
import json
from pathlib import Path

from hebbian_rua import RuaClient
from hebbian_rua.client.contract.server_api import ArmState

from ..trials.vision import Unobserved
from .bench_sdk import CLOUD, BenchSession, credentials
from .decisions import SimpleDecisions
from .journal import Journal, save
from .station import Start, Station


class ReturnOnly:
    survey = True


class EmptyHover(BenchSession):
    async def preflight(self):
        existing = await self.client.get_session()
        if existing and existing.phase.state != "ended":
            raise Unobserved("A session is already active")
        verified = await self.client.inspect_run(self.previous_job)
        if (
            verified.phase.state != "completed"
            or verified.steps[0][0].record.command_id != self.expected.command_id
        ):
            raise Unobserved("Unverified hover job")
        state = await self.ctrl.arm.state()
        if not self.expected.matches(self.station, state):
            raise Unobserved("Hover has changed")
        state, _ = await self.view(
            "empty_hover", int(state.sampled_unix_nano.root), disabled=False
        )
        self.needs_rehearsal = True
        self.preflight_ok = True
        return state

    async def verify_hover(self):
        await self.ctrl.observe("return_hover")
        if not self.expected.matches(self.station, self.ctrl.feedback):
            raise Unobserved("Expected the original empty hover")
        self.app.original_opening = self.expected.jaw
        self.app.home_ready = True

    async def finish_return(self, previous):
        result = json.loads((previous / "result.json").read_text())
        events = list(
            map(json.loads, (previous / "events.jsonl").read_text().splitlines())
        )
        stages = [r["stage"] for r in events if r["event"] == "accepted"]
        if (
            stages != ["survey_return", "survey_hover"]
            or result["verified_jobs"] != 2
            or result["pick_verified"]
            or result["final_stage"] != "survey_hover"
        ):
            raise Unobserved("Expected only an empty-hand return from survey")
        self.previous_job = result["last_accepted_job"]
        lower = next(
            e["feedback"]
            for e in events
            if e["event"] == "state" and e["stage"] == "inspection"
        )
        self.expected = Start.measured(self.station, ArmState.model_validate(lower))
        if (
            self.expected.mode != "holding"
            or not self.expected.rest
            or not SimpleDecisions.pose(self.expected.q, self.station.return_hover.q)
            or not SimpleDecisions.jaw_opened(
                self.station.rest_opening, self.expected.jaw
            )
        ):
            raise Unobserved("No confirmed empty hand at return clearance")
        self.log.event(
            "recovery",
            "return_only",
            source=previous.name,
            previous_job=self.previous_job,
        )
        self.app.execute = self.verify_hover
        await self.run(self.expected)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supervised", required=True, action="store_true")
    parser.add_argument("--previous", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--robot", required=True)
    args = parser.parse_args()
    station = Station.load(args.previous / "station.json")
    if args.robot != station.identity.robot_id:
        parser.error("Wrong station robot")
    log = Journal(args.output)
    save(args.output / "station.json", station.model_dump())
    async with RuaClient(
        CLOUD, robot=args.robot, bearer_token=credentials(True)
    ) as client:
        session = EmptyHover(client, ReturnOnly(), station, log)
        try:
            await session.finish_return(args.previous)
        finally:
            result = log.finish(
                mode="verified_empty_return",
                parked=session.parked,
                stage_before_exit=session.ctrl.stage,
                previous=args.previous.name,
            )
            print(json.dumps(result))


if __name__ == "__main__":
    asyncio.run(main())
