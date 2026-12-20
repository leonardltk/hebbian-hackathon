# Silver Lane lab notes

Use [ARM.md](ARM.md) for setup, the verified hardware IDs and shutdown instructions. This log records **historical observations**. Always check the current pose and motor state before a new trial.

## 20 December 2026 · Singapore · SO-101 with soft fingers and a wrist camera

We verified remote control and found the burgundy cup on live video. **Physical cup following remains unproven.** The follow attempts ended before the first tracking correction.

### What happened on the desk

| Trial | Evidence | What to carry forward |
| --- | --- | --- |
| Wrist roll | Commanded +4° and back. Measured −82.69° → −79.00° → −82.42°. Torque off at rest. | Start with a small reversible movement. Compare the measured endpoint with the starting sample. |
| Lift | Four previews passed. The arm reached 0.4° from vertical in 12.7 s. Encoders and the model put the fingertip midpoint 527 mm above the nominal table. | Verify real clearance separately. The arm remained powered in `holding` after the session ended. |
| Search | A forward tilt showed the room. Left pans stopped during intermittent feedback. A later sweep completed at −57.08° pan and +53.89° wrist flex with the cup in view. | Acknowledge each stop, read the settled pose and plan from there. Replaying a relative move risks overshooting. |
| Vision | One live calibration sample processed 140 frames at 19.8 fps. All 140 had a candidate. Only 80 met the lock criteria. Median detection time was 0.59 ms per frame. | Candidate counts measure how often a region passed the filter. They do not establish accuracy, end-to-end latency or successful motor tracking. |
| Follow | The cup changed position during connection. Later the camera disappeared and RUA reported the controller offline. Last known pose was powered. | Acquire a fresh lock after connection. Keep movement blocked on stale feedback. The team subsequently moved the Mac to a hotspot. Its effect was unmeasured in this trial. |

The [initial job records](ARM.md#supervised-checks-on-20-december-2026) cover the wrist and lift.

### Reusable decisions

1. **Verify identity before control.** Leave the USB cable on the Pi. [Silver Lane's helper](silver_lane.py) uses the cloud API. Match both IDs, then use the verified controller role for commands. Covering the wrist lens with torque off confirmed the physical assignment. See [RUA discovery](https://github.com/Hebbian-Robotics/rua/blob/v0.3.0/docs/write-your-own-loop.md).
2. **Separate observation from actuation.** One snapshot took 6.8 s. The [LiveKit receiver](cup_tracker/feed.py) processed the newest frame without accumulating a queue. Video continued while joint samples lagged by several seconds. Measure joint age and frame arrival independently. WebRTC arrival time omits upstream delay. See [RUA cameras](https://github.com/Hebbian-Robotics/rua/blob/v0.3.0/docs/cameras.md).
3. **Calibrate in the intended view.** The purple paper read approximately H 175, S 154, V 88 in OpenCV. The [detector](cup_tracker/vision.py) uses the bright rim, size and shape to reject distractions. We tightened size limits after the 140-frame sample. Repeat the benchmark after changes. A side-view box centre cannot locate a cup opening in 3D.
4. **Keep movement limits task-specific.** The [pointing constraints](cup_tracker/safety.py) and [corrections](cup_tracker/servo.py) assume a raised, empty gripper. A pickup needs its own approach, contact, lift and release checks. Reuse the [feedback loop](cup_tracker/loop.py) pattern of one bounded command followed by a measured outcome.
5. **Record control ownership and final torque.** Coordinate one operator at the cutoff and one command source. A stop can leave torque on. If telemetry disappears, assume the arm may still be powered. Check [shared sessions](https://github.com/Hebbian-Robotics/rua/blob/v0.3.0/docs/sessions.md) and [manual controls](https://github.com/Hebbian-Robotics/rua/blob/v0.3.0/docs/so101-manual-control.md#controls).

### Pick and place · Supervised experiment

The operator identified one inert brown prop on a purple pillbox lid and an empty burgundy test cup. Both were set aside for the experiment. Count a success only when the prop is visible inside the intended cup and the jaws are empty. Record a lift separately from a successful placement.

| Singapore time | Observation | Implementation consequence |
| --- | --- | --- |
| 10:54–11:01 | RUA Cloud was reachable on the hotspot. The controller went from offline to disabled with no saved rest and the arm still high. | Recheck the complete assignment, recorded session, encoder state and camera. Enabling at this position stores an elevated rest. Never use automatic return and release from that rest. |
| 11:08 | High tilt completed. Measured tool height was 217 mm. The camera saw the adjacent laptop. | Use [the high survey](lab/survey.py) to preview each segment, bound the swept height and check the measured endpoint. No grip command. |
| 11:09 | Pan stopped on stale feedback. Stop was acknowledged. The recorded job said `stopped`. Requested −17.5°, measured −17.79°, tool height 216 mm. | A near-target reading alone cannot prove completion. Replan from the measurement. A clipped rim near the fingers and a separate burgundy patch at the frame edge left target identity uncertain. |
| 11:10–11:14 | Video sometimes continued when joint updates lagged. The warm SDK state stream fell about 21 s behind. New requests in the same interval sometimes returned samples under 400 ms old. Other direct requests also returned stale feedback. | [BenchClient](lab/telemetry.py) uses a single in-flight observation request with a short local cache. [WarmWrist](lab/video.py) replaces a failed viewer only between steps. No evidence yet that additional dashboard viewers caused the stalls. |
| 11:17 | The Mac’s [USB Camera](lab/overhead.py) delivered 1280×720 at 11.69 fps. Frame interval p95 was 133 ms and median processing time was 16.3 ms. All 36 frames yielded the [prop](lab/prop.py) at (599.8, 386.4) px and [rim](lab/rim.py) at (948.5, 343.9) px. The clipped second cup was excluded. | The operator confirmed the cable only blocked the view. **These coordinates expired when the scene changed.** The rim shifted about 270 px, the lid became occluded and the wrist image cropped the prop. |
| 11:19–11:20 | RUA reported `holding` without fresh feedback at 11:19:01–04, then `disabled` high at 11:19:25–29. By 11:20:05 it reported a fault with missing feedback at a low pose. A later disabled reading put the tool at 7.44 mm, down from 216.1 mm. | The operator saw the arm lower on its own. **Cause unknown.** No further move jobs were issued. The other Codex thread confirmed offline work only. Treat a stale mode label as insufficient evidence of physical support. |
| 11:24:38 | After local arm and power checks, the operator supported the arm and cleared a [stationary hold](lab/hold.py). RUA acknowledged one enable, `6b274a4600000002`, saved the low rest and confirmed `holding` after session disconnect. | Joints remained [−17.878, −48.584, 67.442, 79.905, −82.423]° and jaw opening stayed at 0.14212454. No home, disable, jaw, move or recovery request in this sequence. |
| Across enable and after 11:25 | Direct observation returned 87/88 replies across enable. Sample age included clock offset and measured 104 ms median, 638 ms p95. Later reads included a timeout and stale samples despite `holding`. | Monitor reply rate, sample age, camera continuity and physical support separately. |

The [control checks](lab/control.py) verify ownership, capture the job ID and stop on stale feedback. Acknowledging stop can leave powered torque. The [preview comparison](lab/preview.py) accepts floating-point serialization noise under 1e−12 while checking the complete plan. One actual conversion changed a wrist angle by about 2×10⁻¹⁶ rad.

**Pickup checks**

**No verified pickup or placement yet.** The [lab guide](lab/README.md) covers the reusable tools. The provisional [camera fit](lab/calibration.py) used assumed lens parameters and [arm geometry](lab/geometry.py). Landmark errors were 3.87 px RMS and 9.27 px worst, with no independent metric check at the targets. The [offline planner](lab/plan.py) samples candidate poses. It cannot verify continuous clearance, self-collision, grip force or the controller’s actual trajectory.

Use an inert prop and empty test cup. Measure the prop, rim height and opening. Establish a table reference and verify the jaw centre against it. The [assembly profile](https://github.com/Hebbian-Robotics/rua/blob/v0.3.0/robots/so101/profiles/so101-soft-gripper-camera-assembly.toml) provides no optical calibration. Preview the full route and check clearance with the empty gripper. Verify that the prop lifts with the jaws before transport. Count a successful placement only after observing the prop inside the cup and the jaws empty.

### Lessons from the first 72 minutes of the pickup

The first movement toward the pill came 72 minutes after the request. No grasp had been attempted yet.

| SGT | Observation | What to learn next |
| --- | --- | --- |
| 11:18 | The overhead detector found the pill and cup in 36 of 36 frames. | Measure the gap from the jaw centre to the pill in the same view. Use pixels until calibration supports millimetres. |
| 12:01 | Two empty lifts less than a minute apart produced 5.4 mm for 8.6 mm requested and 5.0 mm for 11.3 mm requested. | Plan from the settled pose. These different moves give too little evidence for a fixed correction factor. |
| 12:05 | The first approach brought the whole pill into the wrist view. Feedback stalled and RUA acknowledged a stop. | Record the partial result and verify the settled pose before choosing another action. The tool height of 33.6 mm does not tell us the distance to the pill. |

**Keep the operator focused on the next physical question.** Controller outages and the unexpected descent interrupted trials. We also spent time repeating setup and separate previews, and Stefan had to chase for an action or a specific blocker. The record cannot reliably split those 72 minutes by cause.

For each cleared attempt, choose one observable change, run the required checks, measure the outcome and use it to select the next correction. Keep the write-up and unrelated debugging in the build chat. When blocked, report whether a command went out and exactly what would unblock the next attempt.

## Copy for each trial

| Record | Fill in |
| --- | --- |
| Date, time zone, owner | |
| Question and observable success criterion | |
| Hardware, camera, network, starting pose and torque | |
| One change since the previous trial | |
| Calibration, units, clearance and stop conditions | |
| Evidence type and job ID or test command | |
| Requested vs measured result, successes / attempts | |
| Time to first approach and gap to pill before → after, with units | |
| Grasp attempts, verified lifts with pill, verified placements | |
| Result → next correction, hardware downtime, operator follow-ups | |
| Stop reason, final pose, torque and session state | |
| Lesson, code or test changed, next check | |

Keep credentials, identifiable room imagery and raw recordings out of the log.
