"""Exercise the standalone policy against immutable recorded observations.

The policy never receives the historical action as a goal. This adapter compares
its proposal to the archived action before revealing the next recorded image.
A different proposal has no observed consequence and terminates the replay.
"""

from pathlib import Path

from hebbian_rua.client.contract.server_api import JobMove

from ..trials.jobs import ready
from ..trials.vision import Unobserved
from .bench import BenchPlacement
from .journal import Journal, save
from .motion import Goals
from .recordings import Recording
from .sensors import Frame
from .station import Station, same_start


class ArchivedCamera:
    survey = False

    def __init__(self, recording, log):
        self.recording = recording
        self.log = log
        self.previous = 0
        self.started = False

    async def snapshot(self, stage):
        with self.log.timed(stage, "capture"):
            segment, row, skew = self.recording.nearest(stage)
            if row["host_pts_s"] <= self.previous:
                raise Unobserved("External recording has no new exposure")
            if stage != "initial" and abs(skew) > 0.1:
                raise Unobserved("External recording does not cover this stage")
            self.previous = row["host_pts_s"]
            self.log.event(
                stage,
                "external",
                segment=segment,
                **row,
                local_offset_s=skew,
                synchronized=False,
            )
            return self.recording.external(segment, row)

    async def begin(self):
        self.started = True

    async def finish(self):
        if not self.started:
            raise ValueError("No release window")
        self.started = False
        frames = self.recording.burst()
        self.log.event(
            "release",
            "archive_window",
            segment="usb-drop",
            frames=[r["file"] for r in frames],
            synchronized=False,
        )
        return [round(r["host_pts_s"] * 1e9) for r in frames], (
            self.recording.external("usb-drop", r) for r in frames
        )


class RecordedController:
    reconcile = False

    def __init__(self, recording, log):
        self.recording = recording
        self.log = log
        self.goals = Goals()
        self.feedback = None
        self.tool = None
        self.frame = None
        self.stage = "setup"
        self.used = []
        self.proposals = []
        self.last_sample = 0

    async def observe(self, stage, *, span_ns=0):
        recheck = (
            "reconfirmed_lift"
            if "reconfirmed_lift" in self.recording.observations
            else "before_carry"
        )
        name = {"start": "enabled", "lift_retained": recheck}.get(stage, stage)
        return self.read(stage, name, span_ns)

    def read(self, stage, name, span_ns=0):
        self.stage = stage
        r = self.recording
        with self.log.timed(stage, "capture"):
            if name not in r.observations:
                raise Unobserved(f"No fresh historical view for {stage}")
            state = r.state(name)
            stamp = int(r.observations[name]["frame_ns"])
            sample = int(state.sampled_unix_nano.root)
            if (
                not ready(state)
                or sample <= self.last_sample
                or (self.frame and stamp <= self.frame.stamp_ns + span_ns)
                or not state.last_command
                or stamp <= int(state.last_command.phase.completion.finished_unix_nano)
            ):
                raise Unobserved("Recorded hold or frame is stale")
            self.last_sample = sample
            self.feedback = state
            self.tool = tuple(state.tool.position)
            self.frame = Frame(stamp, {"wrist": r.wrist(name)})
        self.log.event(
            stage, "capture", stamp_ns=stamp, file=name + ".jpg", archived=True
        )
        self.log.event(
            stage,
            "state",
            revision=state.revision,
            feedback_ns=sample,
            joints_rad=state.measured_joints,
            tool_m=self.tool,
            jaw_normalized=state.gripper_opening,
            command_id=state.last_command.command_id,
        )
        return self.frame

    async def act(self, stage, action):
        self.stage = stage
        r = self.recording
        label = "carry" if stage == "carry_clear" and stage not in r.jobs else stage
        if label not in r.jobs or label in self.used:
            raise Unobserved(f"No independent recorded action for {stage}")
        recorded = r.action(label)
        job = r.jobs[label]
        rec = job.steps[0][0].record
        if int(rec.accepted_unix_nano) <= self.last_sample:
            raise Unobserved("Out-of-order recorded job")
        self.log.event(stage, "proposal", action=action.model_dump(mode="json"))
        if isinstance(action, JobMove) and isinstance(recorded, JobMove):
            difference = max(
                abs(a - b)
                for a, b in zip(action.goal.joints, recorded.goal.joints, strict=True)
            )
            equal = difference <= 0.01
        elif action.kind == recorded.kind == "gripper":
            difference = abs(action.gripper_opening - recorded.gripper_opening)
            equal = difference <= 0.001
        else:
            difference = None
            equal = False
        self.log.event(
            stage,
            "comparison",
            source_stage=label,
            archived_job_id=job.id,
            archived_command_id=rec.command_id,
            matched_endpoint=equal,
            endpoint_delta=difference,
            requested=recorded.model_dump(mode="json"),
            admitted=rec.command.model_dump(mode="json"),
            achieved=rec.phase.achieved.model_dump(mode="json")
            if rec.phase.achieved
            else None,
            speed_delta=action.max_joint_speed - recorded.max_joint_speed,
        )
        if not equal:
            raise Unobserved(f"Proposed {stage} has no matching recorded endpoint")
        if stage == "carry_clear" and "reconfirmed_lift" in r.observations:
            # A reported interruption never constitutes authorization to replay a
            # physical command. Confirm no original carry submission was accepted.
            lifted = r.jobs["lift_check"]
            held = r.state("reconfirmed_lift")
            if (
                "carry" in r.jobs
                or held.last_command.command_id != lifted.steps[0][0].record.command_id
                or not any(
                    e["event"] == "reconciled" and e["job_id"] == lifted.id
                    for e in r.events
                )
            ):
                raise Unobserved("Unreconciled recorded interruption")
            self.log.event(
                stage,
                "historical_interruption",
                prior_job_id=lifted.id,
                restored_frame="reconfirmed_lift.jpg",
                new_submission=False,
            )
        self.used.append(label)
        self.proposals.append(
            {"stage": stage, "action": action.model_dump(mode="json")}
        )
        return self.read(stage, "after_" + label)


async def replay(path: Path, station: Station, output: Path, *, maps=None, driver=None):
    """Offline only. Save observations, proposed actions and their limitations."""
    log = Journal(output)
    r = Recording(path)
    log.event(
        "setup",
        "archive",
        recording=path.name,
        source_session=r.session["id"],
        used_as_reference=r.session["id"] in station.sources,
        uncertainty="Discrete archival views. USB and controller clocks are not synchronized.",
    )
    if r.identity != station.identity or not same_start(
        station, r.state("confirmed_start")
    ):
        raise ValueError("Recording does not match this station")
    ctrl = RecordedController(r, log)
    app = BenchPlacement(
        ctrl, ArchivedCamera(r, log), station, maps=maps, driver=driver
    )
    issue = None
    try:
        await app.execute()
    except Exception as exc:  # noqa: BLE001 - preserve the exact stopping point in the local report.
        issue = f"{type(exc).__name__}: {exc}"
        log.event(ctrl.stage, "exception", reason=issue)
    evidence = app.report()
    settled = app.stable
    result = log.finish(
        **evidence,
        mode="archive_replay",
        physical_commands=0,
        issue=issue,
        matched_proposals=len(ctrl.used),
        recorded_jobs=len(r.jobs),
        skipped_recorded_stages=[s for s in r.jobs if s not in ctrl.used],
        used_as_reference=r.session["id"] in station.sources,
        replay_complete=app.home_ready and issue is None,
        archive_evidence=bool(
            app.picked
            and app.released
            and app.entry
            and app.entry.status == "descent_observed"
            and app.visible_count
            and settled
        ),
        historical_interruption=bool(log.counts["historical_interruption"]),
    )
    save(
        output / "proposals.json",
        {"station_key": station.key, "actions": ctrl.proposals},
    )
    save(output / "sources.json", r.digests)
    return result
