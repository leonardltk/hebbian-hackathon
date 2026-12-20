# Camera-guided pick-and-drop

Run one stationary placement with the SO-101 in MuJoCo.
The application reads calibrated RGB images and joint feedback.
RUA plans and executes each SDK job on a private simulator.
The application runs without a Codex session.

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

## Optional Astra review

Local mode makes no API requests.
To request image review, export `OPENAI_API_KEY` in your shell and select the adviser explicitly.
This sends selected simulated views and decision context to OpenAI.
The application requests structured output and disables response storage and automatic retries.
The model receives no robot tools.
It can select an observed candidate, report an image axis, request a new view or stop the sequence.
The application validates the response against the measurements before continuing.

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
Each starts a fresh simulator.
Only the last case imports the preceding miss correction.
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
