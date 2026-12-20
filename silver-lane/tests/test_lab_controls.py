"""Offline tabletop interlocks. No RUA client, camera, token or motors."""

import asyncio
import time
import unittest
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

try:
    from hebbian_rua.client.contract import server_api as sdk

    from cup_tracker import safety
    from cup_tracker.feed import CAMERA, JOINTS, SERIAL, WORKSPACE
    from lab import control, feedback, geometry, preview
    from silver_lane import ROBOT, ROLE
except ModuleNotFoundError as exc:
    if exc.name not in {"aiohttp", "cv2", "hebbian_rua", "numpy"}:
        raise
    raise unittest.SkipTest("Install RUA and cup_tracker dependencies") from exc

import numpy as np

START = [0.1, -0.8, 1.0, 1.15, -1.4]
END = [0.22, *START[1:]]


def arm(q=START, **changes):
    xyz = geometry.frames(q)[geometry.TOOL][:3, 3].tolist()
    a = NS(
        arm=ROLE,
        controller="ik",
        mode="holding",
        revision=7,
        rest_pose=START.copy(),
        measured_joints=list(q),
        measured_joint_velocities=[0.0] * 5,
        gripper_opening=0.2,
        tool=NS(position=xyz),
        active_command=None,
        active_trip=None,
        interlocks=[],
        fault=None,
        recovery_issue=None,
        sampled_unix_nano=NS(root=str(time.time_ns())),
    )
    vars(a).update(changes)
    return a


def state(a):
    return NS(
        robot=SERIAL,
        joint_names=JOINTS,
        arms=[a],
        surface_guard=NS(surface_height_meters=0.0, leeway_meters=0.005),
    )


def session():
    return NS(
        id="session",
        robot_id=ROBOT,
        workspace_id=WORKSPACE,
        recording=True,
        phase=NS(state="active"),
        clients=[NS(client=feedback.CLIENT, disconnected_unix_nano=None)],
    )


def video():
    return NS(error=None, count=0, latest=NS(age_ms=10))


@unittest.skipUnless(geometry.URDF.exists(), "Requires local SO-101 assets")
class FeedbackTests(unittest.IsolatedAsyncioTestCase):
    def test_hardware_trip_tool_and_pose_checks(self):
        for bad in [
            arm(active_trip="joint"),
            arm(interlocks=["blocked"]),
            arm(measured_joints=[float("nan")] * 5),
            arm(gripper_opening=1.01),
            arm(tool=NS(position=[0.0] * 3)),
        ]:
            with self.subTest(bad=bad), self.assertRaises(RuntimeError):
                feedback.check_state(state(bad))
        with self.assertRaisesRegex(RuntimeError, "joint position"):
            feedback.close_to(arm(END), START, 0.2)
        with self.assertRaisesRegex(RuntimeError, "jaw opening"):
            feedback.close_to(arm(), START, 0.3)

    def test_only_one_live_owner(self):
        s = session()
        with self.assertRaises(RuntimeError):
            feedback.check_session(s)
        s.clients.append(NS(client="observer", disconnected_unix_nano="12"))
        feedback.check_session(s, s.id)
        with self.assertRaises(RuntimeError):
            feedback.check_session(s, "other session")
        s.clients[-1].disconnected_unix_nano = None
        with self.assertRaises(RuntimeError):
            feedback.check_session(s, s.id)

    async def observe(self, fault=None):
        # One virtual 80 ms tick per sample. Both receipt and sample time
        # come from this clock so stale/duplicate cases need no real sleeps.
        v = video()
        tick = 0
        clock = NS(monotonic=lambda: tick * 0.08, time_ns=lambda: tick * 80_000_000)

        async def read():
            nonlocal tick
            tick += 1
            a = arm()
            a.sampled_unix_nano.root = str(clock.time_ns())
            if fault == "duplicate":
                a.sampled_unix_nano.root = "80000000"
            if fault == "stale joints":
                a.sampled_unix_nano.root = str(clock.time_ns() - 401_000_000)
            if fault == "stale camera":
                v.latest.age_ms = 380
            if fault != "frozen camera":
                v.count += 1
            if fault == "revision":
                a.revision += 1
            return state(a)

        with (
            patch.object(feedback, "time", clock),
            patch.object(safety, "time", clock),
            patch.object(
                feedback, "asyncio", NS(wait_for=asyncio.wait_for, sleep=AsyncMock())
            ),
        ):
            return await feedback.still(
                NS(state=read), v, arm(), START, "holding", timeout=0.8
            )

    async def test_lock_requires_new_frames_and_distinct_fresh_joint_samples(self):
        result = await self.observe()
        self.assertEqual(int(result.sampled_unix_nano.root), 320_000_000)
        for fault in ("duplicate", "stale joints", "stale camera", "frozen camera"):
            with (
                self.subTest(fault=fault),
                self.assertRaisesRegex(RuntimeError, "lock"),
            ):
                await self.observe(fault)
        with self.assertRaisesRegex(RuntimeError, "revision"):
            await self.observe("revision")


def compiled(source):
    """Construct a typed SDK compiler response, independently of the preview checks."""
    move = source.steps[0].arms[ROLE]
    limits = sdk.TrajectoryLimits(
        acceleration_limit=move.max_joint_acceleration, jerk_limit=move.max_joint_jerk
    )
    target = sdk.CompilationTarget(
        configuration_identity=preview.CONFIG,
        control_mode="planned_ik",
        controller_group=ROBOT,
        has_gripper=True,
        jaw_closing_axis="x",
        joint_count=5,
        joint_limits=[[-2.0, 2.0]] * 5,
        max_joint_speed=0.3,
        supports_grouped_clearance=False,
        trajectory_limits=limits,
    )
    op = sdk.CompiledSingleArmOp1(
        goal=move.goal.model_copy(deep=True),
        max_joint_speed=move.max_joint_speed,
        minimum_duration_seconds=move.at_seconds,
        trajectory_limits=limits,
    )
    step = sdk.CompiledStep1(arm=ROLE, controller_group=ROBOT, op=op)
    return sdk.JobCompiled(
        artifact=sdk.CompiledJob(
            compilation_id="plan",
            compiler_version="fake",
            diagnostics=[],
            schema_version=7,
            server_instance_id="server",
            structural_compilation_seconds=0.0,
            source=source.model_copy(deep=True),
            targets={ROLE: target},
            compiled=sdk.CompiledJobPlan(arms=[ROLE], steps=[step]),
        )
    )


@unittest.skipUnless(geometry.URDF.exists(), "Requires local SO-101 assets")
class PreviewTests(unittest.IsolatedAsyncioTestCase):
    async def plan(self, fault=None):
        async def compile_job(source):
            result = compiled(source)
            artifact = result.artifact
            target = artifact.targets[ROLE]
            if fault == "limits":
                target.joint_limits[0].root[1] = 0.2
            if fault == "calibration":
                artifact.targets[ROLE] = target.model_copy(
                    update={"configuration_identity": "changed"}
                )
            if fault == "source":
                artifact.source.steps[0].arms[ROLE].goal.joints[0] = -0.1
            if fault == "operation":
                artifact.compiled.steps[0].op.goal.joints[0] = -0.1
            return result

        async def poses(candidates):
            self.assertEqual(len({c.id for c in candidates}), 4)
            points = np.linspace(START, END, 5)[1:]
            if fault == "projection":
                points[1, 2] += 0.1
            results = []
            for c, q in zip(candidates, points, strict=True):
                outcome = {
                    "kind": "projected",
                    "within_tolerance": True,
                    "reason": None,
                    "pose": {"position_error_meters": 0.0, "joints": q.tolist()},
                }
                results.append(
                    {"id": c.id, "answer": {"projection": {"outcome": outcome}}}
                )
            if fault == "echo":
                # The poses remain correct. Only the request ID differs.
                results[1]["id"] = results[0]["id"]
            return NS(model_dump=lambda mode: {"results": results})

        client = NS(
            arm=Mock(return_value=NS(preview_poses=poses)), compile_job=compile_job
        )
        return await preview.joint_preview(client, START, END, 8)

    async def test_four_projections_and_compiled_plan_must_agree(self):
        artifact, seconds = await self.plan()
        self.assertEqual(artifact.compilation_id, "plan")
        self.assertGreater(seconds, 0.85)
        for fault in ("limits", "calibration", "source", "operation", "projection"):
            with self.subTest(fault=fault), self.assertRaises(RuntimeError):
                await self.plan(fault)
        with self.assertRaisesRegex(RuntimeError, "Mismatched pose preview"):
            await self.plan("echo")

    def test_round_trip_noise_only(self):
        self.assertTrue(preview.same_request([1.0], [1.0 + 1e-14]))
        for changed in ([True], [1.001], [1.0, 2.0], {"v": 1.0}):
            self.assertFalse(preview.same_request(changed, [1.0]))


def completion(outcome="completed", **limits):
    rec = {
        "phase": {"kind": "finished", "completion": {"outcome": outcome}},
        "command": {"kind": "move", "destination_joints": END, **limits},
    }
    return NS(
        phase=NS(state="completed"),
        compilation_id="plan",
        arms=[ROLE],
        steps=[[NS(record=NS(model_dump=lambda mode: rec))]],
    )


@unittest.skipUnless(geometry.URDF.exists(), "Requires local SO-101 assets")
class CommandTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.object(control, "print", create=True))
        self.v = video()
        self.robot = NS(
            stop=AsyncMock(return_value=NS(completed=True)), enable=AsyncMock()
        )
        self.job = NS(id="fake", wait=AsyncMock(return_value=completion()))
        self.submit = AsyncMock(return_value=self.job)
        self.client = NS(
            arm=Mock(return_value=self.robot),
            get_session=AsyncMock(return_value=session()),
            state=AsyncMock(side_effect=lambda: state(arm())),
            start_compiled_job_execution=self.submit,
        )
        move = sdk.JobMove(
            goal=sdk.JobJointsGoal(joints=END),
            at_seconds=1.8,
            max_joint_speed=0.15,
            max_joint_acceleration=0.3,
            max_joint_jerk=1.2,
        )
        self.artifact = compiled(
            sdk.Job(steps=[sdk.JobStep(arms={ROLE: move})])
        ).artifact

    async def execute(self, **kwargs):
        return await asyncio.wait_for(
            control.run_one(
                self.client,
                self.v,
                "session",
                arm(),
                self.artifact,
                1.8,
                "offline",
                guard=lambda a: None,
                **kwargs,
            ),
            timeout=2,
        )

    def assert_halted(self):
        self.submit.assert_awaited_once()
        self.robot.stop.assert_awaited_once()
        self.robot.enable.assert_not_awaited()

    def test_segment_rejects_reversal_past_start_or_drift(self):
        control.track(arm([0.16, *START[1:]]), arm(), END, 1)
        for q in ([0.05, *START[1:]], [0.3, *START[1:]], [0.16, -0.6, *START[2:]]):
            with self.subTest(q=q), self.assertRaises(RuntimeError):
                control.track(arm(q), arm(), END, 1)

    def test_halted_or_limited_command_never_counts_as_success(self):
        for result in (
            completion("stopped"),
            completion("tripped"),
            completion("stopped_short"),
            completion(path_limited={}),
            completion(pose_limited={}),
        ):
            with self.subTest(result=result), self.assertRaises(RuntimeError):
                control.completed(result, self.artifact)

    async def test_no_submission_on_expired_feedback(self):
        for age in (-1, 400):
            self.v.latest.age_ms = age
            with self.subTest(age=age), self.assertRaisesRegex(RuntimeError, "expired"):
                await self.execute()
        self.v.latest.age_ms = 10
        stale = arm(sampled_unix_nano=NS(root=str(time.time_ns() - 500_000_000)))
        self.client.state.side_effect = [state(stale)]
        with self.assertRaisesRegex(RuntimeError, "expired"):
            await self.execute()
        self.submit.assert_not_awaited()
        self.robot.stop.assert_not_awaited()

    async def test_owner_changed_before_enable(self):
        self.client.get_session.return_value.clients[0].client = "other"
        with self.assertRaisesRegex(RuntimeError, "owner"):
            await control.ready(
                self.client, self.v, "session", arm(mode="disabled"), enable=True
            )
        self.robot.enable.assert_not_awaited()
        self.submit.assert_not_awaited()

    async def test_owner_changed_during_stability_check_blocks_enable(self):
        changed = session()
        changed.clients[0].client = "other"
        self.client.get_session.side_effect = [session(), changed]
        disabled = arm(mode="disabled")
        with (
            patch.object(control, "still", AsyncMock(return_value=disabled)),
            self.assertRaisesRegex(RuntimeError, "owner"),
        ):
            await control.ready(self.client, self.v, "session", disabled, enable=True)
        self.robot.enable.assert_not_awaited()

    async def test_changed_owner_blocks_even_an_instant_job(self):
        self.client.get_session.return_value.clients[0].client = "other"
        with self.assertRaisesRegex(RuntimeError, "owner"):
            await self.execute()
        self.submit.assert_not_awaited()
        self.robot.stop.assert_not_awaited()

    async def test_post_job_owner_check_closes_polling_gap(self):
        changed = session()
        changed.recording = False
        self.client.get_session.side_effect = [session(), changed]
        with self.assertRaisesRegex(RuntimeError, "owner"):
            await self.execute()
        self.assert_halted()

    async def test_preflight_requires_the_same_holding_pose(self):
        for current in (arm(END), arm(revision=8), arm(active_command="moving")):
            self.client.state.side_effect = [state(current)]
            with self.subTest(current=current), self.assertRaises(RuntimeError):
                await self.execute()
        self.submit.assert_not_awaited()
        self.robot.stop.assert_not_awaited()

    async def test_lost_submission_reply_stops_once_without_replay(self):
        self.submit.side_effect = ConnectionError("unknown outcome")
        with self.assertRaises(ConnectionError):
            await self.execute()
        self.assert_halted()

    async def test_halted_job_stops_once_without_replay(self):
        self.job.wait.return_value = completion("stopped")
        with self.assertRaises(RuntimeError):
            await self.execute()
        self.assert_halted()

    async def test_stop_refusal_reports_unconfirmed_state(self):
        self.robot.stop.return_value = NS(completed=False)
        self.job.wait.return_value = completion("stopped")
        with self.assertRaisesRegex(RuntimeError, "STOP UNCONFIRMED"):
            await self.execute()
        self.assert_halted()

    async def test_completed_but_wrong_destination_stops_once(self):
        self.job.wait.return_value = completion(destination_joints=START)
        with self.assertRaisesRegex(RuntimeError, "destination"):
            await self.execute()
        self.assert_halted()

    async def test_reversal_entirely_inside_segment_stops_once(self):
        # Both samples lie on the line. Only the history exposes the reversal.
        pan = iter((0.205, 0.115))
        self.client.state.side_effect = lambda: state(
            arm([next(pan), *START[1:]]) if self.submit.await_count else arm()
        )
        self.job.wait.side_effect = asyncio.Event().wait
        with self.assertRaisesRegex(RuntimeError, "Unexpected reversal"):
            await self.execute()
        self.assert_halted()

    async def test_reordered_but_recent_feedback_stops_once(self):
        stamp = time.time_ns()

        def read():
            a = arm()
            a.sampled_unix_nano.root = str(stamp - self.submit.await_count * 1_000_000)
            return state(a)

        self.client.state.side_effect = read
        self.job.wait.side_effect = asyncio.Event().wait
        with self.assertRaisesRegex(RuntimeError, "timestamps reversed"):
            await self.execute()
        self.assert_halted()

    async def test_trip_while_waiting_stops_once_without_replay(self):
        self.job.wait.side_effect = asyncio.Event().wait
        self.client.state.side_effect = lambda: state(
            arm(active_trip=self.submit.await_count or None)
        )
        with self.assertRaisesRegex(RuntimeError, "controller issue"):
            await self.execute()
        self.assert_halted()

    async def test_stale_camera_mid_move_stops_once(self):
        async def freeze():
            self.v.latest.age_ms = 800
            await asyncio.Event().wait()

        self.job.wait.side_effect = freeze
        with self.assertRaisesRegex(RuntimeError, "stalled"):
            await self.execute()
        self.assert_halted()

    async def test_stale_joints_mid_move_stop_once(self):
        def read():
            a = arm()
            if self.submit.await_count:
                a.sampled_unix_nano.root = str(time.time_ns() - 900_000_000)
            return state(a)

        self.client.state.side_effect = read
        self.job.wait.side_effect = asyncio.Event().wait
        with self.assertRaisesRegex(RuntimeError, "stalled"):
            await self.execute()
        self.assert_halted()

    async def test_cancel_after_submission_stops_once(self):
        started = asyncio.Event()

        async def pending():
            started.set()
            await asyncio.Event().wait()

        self.job.wait.side_effect = pending
        task = asyncio.create_task(self.execute())
        await asyncio.wait_for(started.wait(), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assert_halted()

    async def test_changed_owner_mid_move_stops_once(self):
        async def owner():
            s = session()
            if self.submit.await_count:
                s.clients[0].client = "other"
            return s

        self.client.get_session.side_effect = owner
        self.job.wait.side_effect = asyncio.Event().wait
        with self.assertRaisesRegex(RuntimeError, "owner"):
            await self.execute()
        self.assert_halted()

    async def test_success_submits_once_with_revision_and_camera(self):
        self.client.state.side_effect = lambda: state(
            arm(END if self.submit.await_count else START)
        )
        await self.execute()
        self.submit.assert_awaited_once()
        self.robot.stop.assert_not_awaited()
        self.assertEqual(self.submit.await_args.kwargs["expected_revisions"], {ROLE: 7})
        self.assertEqual(self.submit.await_args.kwargs["required_cameras"], (CAMERA,))
