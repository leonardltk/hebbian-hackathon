# Camera-guided pick-and-drop

The standalone app uses RUA for arm feedback and motion.
By default, GPT-6.3 Astra assesses the scene, selects an eligible pill and estimates its orientation in one direct API request per attempt.
The app can stop before this request if the local checks fail.
The bench launcher runs supervised physical cycles.
The simulator runs a single placement on a private MuJoCo plant.
Neither mode needs a Codex session.

## Run the supervised bench app

Use the configured Mac at the bench.
The launcher reads the station, reviewed starting pose and upright reference from `.local/placement-bench.json`.
It needs the signed-in RUA CLI and a server-side `OPENAI_API_KEY`.
The app selects the station's wrist camera and the other physical camera on the same RUA Cloud robot.
If the robot has multiple workspace cameras, set `workspace_camera` to the exact RUA name in the local configuration.
The launcher ignores the old `usb` setting and never opens a Mac camera.
The workspace view must still match the recorded landmarks and aspect ratio.
If the mount or crop changed, register the new view before use.
Keep the recorded station files, camera images, credentials and run logs local.
Only one launcher can wait for a camera or run a cycle in this checkout.

To rebuild the optional cloud preview, close the app and compile the Swift file from the project root.
This command builds the helper without opening a camera.

```sh
swiftc -module-cache-path "$PWD/.local/swift-module-cache" -O \
  throw_lab/placement/CloudPreview.swift -o .local/placement-cloud-preview
```

### Reset at startup

Both live launchers check home before opening the camera preview.
Read-only checks never reset the arm.
If the arm is disabled at the registered pose, the launcher verifies two advancing samples and leaves the motors off.
For a powered hold, check the saved return pose, empty jaws, clearance and support at power-off before typing `RESET`.
This prompt also applies with `--supervised`.
Ordinary disable opens the jaws, returns the arm and turns off torque.
If the return is uncertain, inspect the arm and RUA before restarting.
The app never retries a return.

Open `Pick and Drop.command` without arguments for one guided cloud cycle.
With a low home configured, the app displays the measured disabled pose and jaw opening.
Type `REGISTER` only if the arm is supported, the jaws are empty, the paths are clear and you are at the local stop.
The app accepts estimated tool heights from 0 to 50 mm above the base for low home registration.
It checks advancing disabled feedback before and after registration.
It records the measured pose for this run and reuses the station if the pose and jaw match.
For a changed home, it rehearses both saved routes and normal returns in simulation before replacing the local station setting.
A failed check leaves the previous setting in place.
Keep your hands out of both views while Astra checks the workspace.
After you type `START`, move your hands clear of the keyboard.
If the full view changes, the app can check again twice while disabled.
It keeps the original approved reference.

A station with a rehearsed disabled start can set `upright_reference` to `null` to use the low home directly.
Keep the matching rehearsal and station files together.

### Run one supervised cycle without cloud capture timestamps

Use this separate mode only at the bench with an operator at the local stop.
Continuous mode still requires capture times.
With untimed cloud video, the app assumes the video delay is shorter than the stationary wait.
The app waits 3.1 seconds, then checks three different, visually stable images from each cloud view used for a decision.
It rejects slow requests, repeated wrist images, stalled overhead video and changes in the measured hold.
A delayed stream can still show a consistent old scene.
Receipt times cannot prove that an image was captured after a move.

From the project root, check both cloud cameras and the arm without requesting control.

```sh
./stationary --cloud --preflight
```

After the preflight passes, check the conditions in step 1 of [Start continuous operation](#start-continuous-operation).
If RUA lists the overhead feed outside the recorded devices, set both `workspace_camera` and `external_workspace` to its exact name in the local configuration.
This option applies only to stationary cloud mode.
The app checks the registered wrist, arm, recording and client, then checks the external feed against the fixed landmarks.
Both cameras remain required for placement jobs.
Use the cloud preview helper built above.
Run `./stationary --cloud --start` for one guided attempt.
Check the actual bench and camera view before typing `START`.
For a live stationary cloud start, the app sends the overhead and wrist views to Astra before the `START` prompt.
Astra locates the pill, plate, cup rim and gripper in each image where visible.
The app matches the reported positions to the measured image features and checks them again before enabling.
A separate request checks the grasp later.
If a cable overlaps the rim in the image, check its physical clearance at the bench.
The app stops if Astra reports an obstruction.
For a cup nearer to or farther from the fixed camera, two consistent rim fits can establish a new apparent size for this run.
The overhead estimate guides an empty wrist search.
The wrist must independently register the cup before pickup.
The app can move the arm after startup confirmation.
It does not prompt after each move or start another cycle automatically.
With an untimed wrist camera, the app cannot measure landing stability and leaves the result unverified.
Check the cup and the reported arm state before another attempt.

#### Use a USB overhead camera on the bench Mac

Keep the registered mounts, orientation and field of view.
Build the USB helper and list external USB device IDs.

```sh
swiftc -module-cache-path "$PWD/.local/swift-module-cache" -O \
  throw_lab/placement/BenchCamera.swift -o .local/placement-usb
./stationary
```

Replace the device IDs in these read-only checks.
Use the first command for a USB overhead view and an untimed cloud wrist.
Use the second for two USB cameras.

```sh
./stationary --overhead OVERHEAD_ID --settled-wrist --preflight
./stationary --overhead OVERHEAD_ID --wrist WRIST_ID --preflight
```

The USB helper uses frame presentation times on the Mac host clock.
The app checks arm feedback before and after the wrist observation.
It never compares the Mac clock directly with RUA server time.
RUA can monitor only cameras connected to RUA during an accepted job.
For USB cameras, the app checks delivery locally before submission.
After the same preflight and bench checks, replace `--preflight` with `--start` for one guided cycle.

### Start continuous operation

1. Confirm exclusive control, empty jaws, physical support and clear reset, pickup, carry and return paths.
   Remain at the local stop throughout continuous operation.
2. For continuous operation, run `./app start` in the project root.
   Check the robot label, arm and adapter in Terminal.
3. Check the camera names and the full workspace image from the read-only preflight.
   Check that the actual workspace and the reference image show clear paths.
   Enter `START` and press Return to authorize this workspace for continuous operation.
4. If the app prompts for `UPRIGHT`, check that the raised return path is clear and the arm has support when power turns off there.
   Enter `UPRIGHT` and press Return only if both conditions hold.
   Press Return without typing to leave motion locked.

To skip the workspace and upright prompts, first check all conditions in step 1, including support when power turns off at the upright pose.
Run `./app start --supervised` in an interactive terminal to indicate that you completed those checks.
This option replaces the `START` and `UPRIGHT` prompts for this run.
The default driver uses the first registered workspace view as its reference without pausing for image review.
The arm can move as soon as the app completes its checks.
If a cycle requires operator review, the command exits without restarting.

The upright reset uses the five measured joint angles from the selected reference.
The reference tool height is about 527 mm in the arm base frame.
If the arm already matches the reference, the app skips the move.
The app checks fresh RUA pose and jaw measurements before and after a reset.
RUA saves the pose at enable for its normal return.
The reset leaves that saved pose unchanged.

The app looks for one complete, stable capsule in two fresh workspace views.
It compares the full view with the approved start image before handoff and again before it enables the arm or uses an existing hold.
The reference stays fixed across cycles.
If the plate is empty or ambiguous, the app waits five seconds and checks again locally.
Idle waiting makes no Astra requests and submits no placement jobs.
The physical detector still requires one isolated pill on the plate.
Multi-pill selection has only been tested in simulation.
The workspace change check cannot identify people or detect an obstruction hidden from the camera.
Stay at the stop throughout the run.

At grasp selection, Astra receives the workspace crop and wrist views.
The app rejects contradictions, a changed pill, an uncertain axis or a missing answer.
It independently checks alignment, lift, retention, cup movement, descent and stable evidence of a new arrival.
The cup can already contain pills.
The next cycle requires a confirmed landing, a normal return and matching disabled feedback.
An unresolved fault ends automatic operation.
The existing multi-call mode remains available with `./Pick\ and\ Drop.command --driver astra`.

To exit the app, press Control-C in Terminal.
An accepted RUA job can continue after the app disconnects.
Check the job and power state in RUA before approaching the arm.

## Interpret recovery and run logs

Each cycle has its own directory under `artifacts/trials/placement-01/standalone/`.
Use `events.jsonl` for the timeline, `jobs.jsonl` for controller outcomes and `result.json` for the cycle summary.
Keep the run ID when investigating a lost reply.

- `cloud_cameras` records the selected wrist and workspace camera names.
- `camera_wait` reports unavailable cloud feeds or stalled workspace timestamps.
  The app waits for fresh images from the same source.
- `feedback_gap` pauses new commands.
  The app waits for advancing RUA timestamps and a matched wrist observation without an overall deadline.
  If the job waiter disconnects, the app checks the accepted job by ID.
- `feedback_reconciled` records successful observation recovery.
  The one-call mode stops on an active feedback gap.
  The multi-call mode can request another Astra review of recovered observations.
- `Motion locked` requires operator review.
  The app never repeats an accepted command because of a missing reply.
  A changed session, a controller stop or an unknown outcome prevents automatic continuation.

## Prepare the simulator

Use the [pinned RUA checkout and SO-101 model](../../README.md#start-the-simulator).
The Python environment needs the `sim` dependency group.
The placement command does not use npm.
Prepare the Rust toolchain and model assets as described in [RUA source setup](https://github.com/Hebbian-Robotics/rua/blob/e355e7e63ba29861c4d5cf6b7386dd0fd6083b11/docs/install-from-source.md#prepare-the-checkout).
Use a graphics context that supports MuJoCo offscreen rendering.
From the hackathon repository, build the locked server once.

```sh
uv sync --locked --group sim
cargo build --locked --manifest-path ../rua/Cargo.toml --package hebbian-rua-server \
  --target-dir "$PWD/.local/rua-build/target"
```

The expected executable is `.local/rua-build/target/debug/hebbian-rua-server`.
The simulator creates a temporary configuration, binds to loopback, and disables remote cameras.
It refuses to start if the environment selects a robot through `RUA_ROBOT`.

## Run one placement

Use a new output directory for each run.
Keep the logs and images under the ignored `artifacts/` directory.

```sh
.venv/bin/python -m throw_lab.placement simulate --case nominal --output artifacts/placement-01
.venv/bin/python -m throw_lab.placement.audit artifacts/placement-01
```

The command exits with status 0 only for a visually confirmed placement with independently verified containment.
The audit reads saved files and does not start the arm or simulator.
The simulation measures cycle time separately from the offline replay.

## How a placement works

1. Detect the brown pill, the purple plate, and the selected burgundy cup.
   Project the overhead silhouette onto the calibrated support plane.
   Check the pill center in at least two side views.
2. Orient the fingers across the measured long axis, approach, and lower.
   Check the position again before closing.
3. Lift and check that the pill moves with the tool.
   Compare the plate silhouette in two side views and confirm retention in a later exposure.
   A successful command and a jaw status alone cannot establish retention.
4. Locate the cup again before transport.
   If the center shifts more than 6 mm, solve for the new target and recheck retention.
   Stop if the target keeps moving.
5. Open the jaws from a stationary pose, confirm separation, and withdraw.
   Check three observations over at least 150 ms for a settled landing.
   Require a further 1 mm of measured radial clearance inside the simulated rim to account for observed image error.
   The simulator separately checks bottom contact, clearance and speed below 25 mm/s.
6. Record the signed landing error in arm-base coordinates.
   Only a verified miss with a stationary target and an observed descent through the clearance plane can update the next aim.
   A shift after commitment invalidates the attempt for learning.
   The first correction uses half the measured error in the opposite direction.
   Use `--memory artifacts/placement-01/next.json` on a subsequent run to apply a reviewed correction with the same calibration.

The application submits one direct arm goal or one jaw command per job.
It records an operation ID before submission and the job ID as soon as the server accepts the job.
It compares requested, admitted, achieved and settled poses.
It waits for the matching hold and a newer sample before acquiring another image.
After a lost completion response it inspects the same job and requires another observation.
If the outcome remains unknown it stops the sequence without resubmission.
A disconnect does not cancel an accepted job.
For a rejected continuous path, the shared job code can split the required stops and compile a preview.
Changes to a release require a separate review before execution.

## Choose a simulation driver

The simulator uses local decisions by default.
To use Astra, set `OPENAI_API_KEY` in your shell or in the ignored `.env.local` file.
The application sends simulated views and task context to OpenAI.

Use `--driver astra-grasp` for at most one Astra request per placement.
The application locates the cup and pill locally.
If acquisition fails, the application tries one fresh observation before it stops.
The simulation can send a visible fragment to test abstention.
The local detector always vetoes a partial silhouette before motion.

```sh
.venv/bin/python -m throw_lab.placement simulate --driver astra-grasp \
    --output artifacts/placement-grasp-01
```

Astra receives the overhead image and candidate centers.
It also receives an enlarged crop of the same exposure that includes all candidate centers.
The application withholds its measured angle and world heading.
Astra selects a candidate and reports its image axis, or stops the attempt.
Before motion, the application checks the axis and looks for the same pill in a new exposure.
It checks the lift, retention, target movement and landing locally.
A failed review stops the attempt without a second request.

To compare the two Astra drivers, run the fixed cases in separate directories.
The full driver (`astra`) requests a decision at each task and can make extra calls after a reobservation or target movement.
Both commands use a private MuJoCo simulator.

```sh
.venv/bin/python -m throw_lab.placement.checks --driver astra-grasp \
    --output artifacts/placement-checks-grasp-01
.venv/bin/python -m throw_lab.placement.checks --driver astra \
    --output artifacts/placement-checks-astra-01
```

Compare `requests`, `inference_s`, `through_shutdown_s`, `outcome` and `contained` for each case in `summary.json`.
A passing check can mean that the arm correctly stopped before release.

### Compare selection policies

Use a fresh directory for each command.
The screen uses a stationary MuJoCo scene with no RUA jobs.
It compares local, combined, fixed split and adaptive policies on the same initial images.
The split and adaptive policies are available only in simulation benchmarks.
For a second request they use a fresh image from a simulated wrist camera and project its angle into overhead coordinates.
The screen shares only byte-identical requests.
It records logical calls, actual requests and the measured API time charged to each policy.
Read the ranking before choosing the Astra policy for the physics runs.

```sh
.venv/bin/python -m throw_lab.placement.selection_screen --output artifacts/selection-screen-01
.venv/bin/python -m throw_lab.placement.benchmark run --output-root artifacts/selection-physics-01 \
  --drivers local,astra-grasp --cases nominal,rotated,multiple,clustered,distractors,occluded
.venv/bin/python -m throw_lab.placement.selection_report artifacts/selection-physics-01 \
  --output artifacts/selection-report-01
.venv/bin/python -m throw_lab.placement.continuous_sim --output artifacts/continuous-test-01
```

The physics runs use a frozen source copy, separate private servers and fresh inference.
The report includes all elapsed attempt times through shutdown, including failures and stops.
The continuous test uses fresh plants for successive arrivals and verifies a normal return after each placement.
It does not test a persistent server or accumulating cup contents.

## Optional Astra adviser

Use `--adviser astra` with the local driver for separate image reviews during placement.
The application requests structured output and disables response storage and automatic retries.
The model receives no robot tools.
It can select an observed candidate, report an image axis, request a new view or stop the sequence.
The application checks the response against the measurements before continuing.

```sh
.venv/bin/python -m throw_lab.placement simulate --adviser astra \
  --model gpt-6.3-astra --output artifacts/placement-review-01
```

The run records the requested model and the actual model and response ID when available.
A missing key prevents startup in Astra mode.
A failed review stops the placement.
The offline tests use fake responses and cannot establish live model quality or latency.

## Verify failure handling

```sh
.venv/bin/python -m unittest discover
.venv/bin/python -m throw_lab.placement.checks --output artifacts/placement-checks-01
```

The fixed checks cover the nominal scene, a rotated pill, cup movement before and after commitment, a dislodged pill, a lost SDK reply, stale feedback, and a miss followed by a separate corrected placement.
They also cover two separated pills, three clustered pills, movement during inference, an off-plate distractor and partial occlusion.
Each starts a fresh simulator.
Only the corrected case imports the preceding miss correction.
The evaluator repeats the same external perturbation and checks whether the measured crossing error decreases.
It reports containment separately.
These checks do not estimate a success rate.

| Local file | Evidence |
| --- | --- |
| `calibration.json`, `fixture.json` | Camera intrinsics and axes, geometry, units and simulated setup |
| `events.jsonl`, `jobs.jsonl` | Timestamps, decisions, requested goals, controller records, IDs, feedback and verification |
| `*.npz` | RGB frames and a separate evaluator archive named `truth.npz` |
| `controller/` | Private server setup, controller logs and compressed cycle traces |
| `result.json`, `next.json` | Visual outcome, timings, model calls, exception details and next correction |
| `evaluation.json`, `audit.json` | Independent contact checks, matched controller samples, job interval and run timing |
| `settings.json`, `cases.jsonl`, `summary.json` | Fixed check definitions, source digests, per-case results and validation status |

The SDK uses metres, radians, and a normalized jaw opening.
Image coordinates start at the upper left.
The long axis is clockwise from image right modulo 180 degrees.
Model-tool units in the separate starter agent can be millimetres and degrees.
The application stores image measurements separately from tool coordinates and never derives grip force from jaw position.

## Scope of the evidence

The modeled pill is 26 mm long, 13 mm wide, and 3 g.
It starts on a fixed 64 mm plate that is 12 mm high.
The three-pill case uses a 130 mm plate at the same height.
The cup has a 90 mm inside diameter, an 80 mm rim height and translucent walls to let the side cameras see the landing.
Four calibrated fixed cameras render synchronized views of the scene.
The free pill interacts with rigid finger meshes throughout the run.
The model supports the initial arm pose until power is available.
The simulated effort signal comes from tracking error and cannot establish hardware grip force or physical load trips.

The same `Controller` and `Placement` accept a caller-owned RUA session and a calibrated `FixedRig`.
The caller supplies measured geometry, jaw calibration, rectification functions, a camera time-skew bound and the arm identity.
The adapter selects every required camera explicitly.
It does not acquire control, enable, or park an arm.
An operator must confirm the physical workspace, handoff and return clearance before any separately supervised test.
The current fixed-camera adapter has no verified high-rate hardware stream, so a physical miss cannot update aim from a guessed crossing.
A moving wrist camera and a single uncalibrated bench camera cannot supply the fixed stereo mapping.
Real-world autonomous placement and ballistic throwing remain unverified.
