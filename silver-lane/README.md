# Throw Again · Silver Lane

A laptop app for teaching an SO-101 to land a soft, lightweight prop in a box. Practise in 3D, test the overhead camera by hand, then run one reviewed RUA operation at a time. Each ten gets a fresh scorecard. Moving the box keeps the measured history of that lane.

## At the desk

1. Open [Throw Again on this Mac](http://127.0.0.1:8741/). If the server is down, double-click **Throw Again.command** or use the command below in the project folder.
2. Try **Simulator → Run a round**. The first two drops check release. Drag the box, or use **Set target**, and run another ten. Replay slows the flight. The dashed idle arc is a visual guide.
3. Plug the **USB webcam into the laptop**. Open **Webcam → Start camera** and select the overhead camera. Use a hand toss to check the measurement process before working with motors.
4. Use **Live arm** only after coordinating with the operator at the desk. Read [the handover and shutdown procedure](ARM.md) first. The page reads status when visible. It cannot take over an arm that is already holding.

```sh
./throw --silver-lane --codex
```

Keep the terminal open. The launch command binds to loopback and initially opens the simulator. It sends no motion. `--codex` makes an optional coaching button available when the Codex CLI is on PATH. Payment or usage limits may apply when you choose to ask the model.

| Command | What it does |
| --- | --- |
| `./throw` | Simulator and webcam with hardware locked |
| `./throw --silver-lane --check` | Check the assigned cloud profile and two advancing samples without connecting for control |
| `./throw --silver-lane` | Enable supervised desk setup with the local learner |
| `./throw --robot ROBOT_ID --arm CONTROLLER_ROLE` | Bind another verified RUA Cloud desk with CLI login |
| `./throw --help` | See port, data location, grip, opening, pan and speed options |

On a fresh Mac install [uv](https://docs.astral.sh/uv/) and run the launcher. It creates a Python 3.14 environment and installs [the pinned packages](requirements.txt). The UI, fonts, meshes and Three.js bundle are local. Silver Lane mode uses the existing [assignment helper](silver_lane.py) and private `.env` file described in [ARM.md](ARM.md). Never source that file or share it. Keep it separate from any OpenAI credential. The optional wrist view also uses the Pi thread's `cup_tracker/feed.py` and its [extra packages](cup_tracker/requirements.txt). For a fresh environment, run `uv pip install --python .venv/bin/python -r cup_tracker/requirements.txt` for that view.

## Study the pill and cup offline

Choose **Simulator → Pill & cup** or open [the object study](http://127.0.0.1:8741/objects.html). The study works with `./throw` in hardware-locked mode. It loads local assets and saved numeric outlines only. It has no camera, cloud, arm or scoring connection.

For a copy that works without any server, run `python3 scripts/package_study.py` and open `.throw-again/Pill and cup.html` in a browser. The HTML includes the 3D viewer, numeric observations, fonts and their licences. Export measurements before switching devices or browsers.

- Drag to orbit, or use **Top**, **Side** and **Pill**. The 3D model shows the reference objects with illustrative spacing. The numbered buttons in **Saved observations** switch between individual stills. Green dots show sampled edges or landmarks. Dashed curves can span gaps, including glare and cropped edges.
- **Desk**, **Pill** and **Cup** use three clear overhead frames from 11:17–11:18 on 20 December 2026, Singapore time. The pill was off-centre on the purple lid. Its footprint spanned 42–44 by 25–28 pixels. Relative dimensions assume a circular lid and ignore pill height. The fitted white lip follows the middle of the rolled edge. The inner opening needs a separate measurement.
- **Moved** shows six later frames from 11:20–11:25. The lip moved about 270 pixels in the image. The pill disappeared behind the obstruction. **Lid** shows the corresponding cropped wrist view at 11:24:39. The study leaves missing coordinates blank. Wrist and USB pixels belong to separate images.
- **Trace still** opens a saved image on this laptop. For each complete outline, mark the two ends of its longest diameter and one point on the edge near the middle. **Use outline** keeps only numeric marks and sampled colours for this tab. A new trace replaces the previous one. Reloading discards it.
- **Physical measurements** accepts millimetres. Measure the lid floor and raised edge from the same tabletop. Pill offset is the horizontal distance between the pill and lid centres. The flat-pill margin uses half the difference between the inner opening and pill length. The any-tilt estimate substitutes the pill's 3D bounding-box diagonal. The lid gap uses the 2D diagonal and the measured offset. These static estimates omit motion, deformation, bounce and measurement error.
- **Export model** keeps physical inputs and derived quantities separate from image pixels and dimensionless ratios. The `objectGeometry` section converts measured diameters to radii and lengths to metres for the Pi team's offline model. Missing dimensions stay null. The export contains no photograph, table pose, arm coordinates or actions. Only entered dimensions persist in local browser storage.

To analyse another saved file, install the optional vision packages from `cup_tracker/requirements.txt`. Run `.venv/bin/python -m scripts.study_views path/to/still.png` from this folder. It emits JSON with rim candidates, arc coverage, support surfaces and possible pill contours. For a manually identified rim, append `--rim cx cy major minor angle` using full diameters in pixels and clockwise degrees. A partial fit cannot establish cup identity. The saved examples are development data. Agreement between two fits is not a physical calibration.

## How the equipment connects

```text
USB overhead camera ──► browser on laptop ──► measured point + operator confirmation
                                 ↕ localhost
                        Python learner and RUA SDK
                                 ↕ HTTPS and RUA events
                            Hebbian Cloud
                                 ↕
                            Raspberry Pi ↔ SO-101 + wrist camera
```

The USB camera only needs a connection to the laptop. The arm stays attached to the Pi. RUA handles controller traffic through [Hebbian Cloud](https://github.com/Hebbian-Robotics/rua/blob/main/docs/cloud-quickstart.md). The app contains no serial, SSH or local-controller fallback. The other thread's optional **Show wrist view** uses the assigned read-only video track. Use it to help see the grip. The image can lag, the camera moves with the arm and its pixels never drive landing measurements. The app hides a stalled stream.

Configure the [local assignment](ARM.md#local-assignment) before connecting. The Silver Lane preset checks the workspace, robot and arm IDs, inventory name, controller role, profile serial, joint order and configured table guard. If any of those change, verify the physical assignment with the organisers before updating the preset.

### After a Wi-Fi change

Run `./throw --silver-lane --check` for a read-only check. **Robot offline** means the laptop reached Hebbian Cloud and the cloud lists the controller as offline. Check with the organiser that the Pi has internet access and its RUA controller is running. The laptop and Pi can use separate networks. **Stale feedback** means the readings cannot establish current joint or motor state. In either case keep the arm supervised and treat it as powered, even if inventory shows `disabled`. Wait for advancing measurements and verify the actual arm, session and motor state before resuming. Review any interrupted operation in RUA first.

## Measure a landing

- Fix the camera above a flat rectangle that covers the landing zone. Keep the box low and aligned with the mat. Measure near-to-far length and left-to-right width in millimetres. A fixed mount, even light, short exposure and a bright soft prop against a plain background help. A flat A4 or A3 sheet with its long dimension running down the lane works for a quick check.
- Choose **Mat** and enter the dimensions. From the arm looking down the lane, click **near left → far left → far right → near right**. The four points correct perspective on the plane. Forward is positive x and left is positive y. The origin is the centre of the near edge.
- Mark two diagonally opposite **inside** corners of the box. Choose **Prop**, place one sample on the mat and click its coloured centre. The app samples the actual camera colour and, if isolated, the approximate area to help reject bigger objects of the same colour. Remove the sample before recording. Orange is the default colour.
- In **Webcam**, click **Record attempt**, toss by hand, wait for it to settle, then **Finish recording**. The tracker compares new frames with the background, rejects ambiguous or oversized blobs and requires a stable cluster across at least four frames. Review the proposed point and choose **Save landing**. The short replay buffer stays in the browser.
- For a bounce, scrub and click the first contact manually. For an occluded landing, choose **In** or **Out** to score without inventing an error distance. Use **Discard** if the result is unclear. Choose one scoring convention for a round. A single view cannot reliably recover depth, the exact instant of contact, or whether a prop stayed inside a tall box.
- In **Live arm**, start the camera and choose **Use webcam calibration** on a new lane. Verify the overlay. This copies only mat geometry and box coordinates. Recalibrate after moving the camera. Choose **Box** to re-mark a moved target and keep the learned response.

## Supervised hardware sequence

**Keep one operator at the physical cutoff.** Secure the base and cables, clear the entire sweep and catch area, and use a backstop and an inert, soft, lightweight prop. Keep people, hands, faces, pets, glass and fragile objects clear. Never load a powered gripper by hand. Use a stable passive holder outside hand reach, or power down and set up again. If no safe fixture or supported load rest is available, use Webcam.

1. Coordinate with the Pi thread and anyone using RUA. **Holding means the motors are powered** even after an SDK client disconnects. Have the current operator return to a supported rest and verify disabled. Do not drop torque on a raised arm. [RUA clients share control](https://github.com/Hebbian-Robotics/rua/blob/main/docs/sessions.md). If other connected clients have explicitly agreed to observe only, confirm that specific handover in the app while disabled. A new connection invalidates that agreement. The application cannot revoke another client's control.
2. With torque **disabled** and the arm supported, hold the end of a short, straight swing still and choose **Teach finish**. Then teach **load** at a stable, supported resting position. The gripper must clear its holder and the return path must be clear. The stock model limits are deliberately conservative. A torque-off joint may read beyond them. That position cannot be taught as a motion target.
3. Verify the desk and sweep, then **Enable hold**. RUA starts or joins a recorded session including telemetry and its cameras. The arm should remain at load. Review **Open** if needed and **Grip** with the prop in the passive holder. Confirm the actual grip visually.
4. Review and run one stationary **Drop**. Score or discard it. Warm-ups never train or count toward the ten. Clear the area again. With the jaws open and empty, review the slow **Dry swing** and **Return**. If a dry swing is obstructed or unsafe, stop and re-teach after shutdown.
5. Review **Grip**, inspect the held prop, then **Review throw**. Check every displayed waypoint, base adjustment, opening and speed. Confirm the local checks, then **Run once**. The USB camera starts before dispatch. The [controller opens the gripper at the waypoint](https://github.com/Hebbian-Robotics/rua/blob/main/docs/control-model.md#jobs). Network timing and model latency are outside the release loop. The percentage denotes joint-path progress where jaw opening starts. Actual separation happens later.
6. Inspect the result, confirm the landing and review the next correction. **Return to load** is a separate empty-gripper operation. Repeat with supervision. Hardware has no automatic round button. The default maximum swing cap is 1 rad/s, pan is bounded to ±6°, and grip/open commands are 15% and 75% of calibrated jaw travel. Validate these starting limits against the actual prop and setup.
7. For a normal shutdown, verify the saved home/load support and the entire return path. **Home & disable** can open the jaws, move the arm and change the opening again. Verify the physical arm is supported and RUA reports **disabled** before leaving.

**If anything goes wrong**, use the local cutoff as appropriate. **Stop arm** or **Escape** during this app's control session requests a network stop and latches further operations. A stop may be delayed and torque may remain on. Closing the tab, killing the server or losing Wi-Fi does not reliably stop a submitted job. Check the [desk in RUA](https://app.hebbianrobotics.com/robots), the last run ID and actual arm before recovery. An uncertain command never retries automatically or contributes a score. Never clear a stop just to bypass a fault.

The server rechecks inventory, advancing joints, control clients, mode, revision, saved home, last command and start pose. Explicit previews expire after 30 seconds. Joint samples must arrive less than 500 ms old. Keep the laptop clock synchronised. If Wi-Fi stalls, wait for fresh data and review again. The browser sends only frame counters and age during release preflight. A stalled measurement feed blocks submission. During an accepted job the runtime checks joint feedback and requests cancellation on observed delays, faults or interlock changes. A late cancellation can arrive after release. These software checks cannot establish physical clearance or protect against an independent controller.

## What learns

[The learner](throwing/learning.py) fits changes in range and lateral position against commanded speed cap, release percentage and shoulder pan, using at most 24 measured throws. A regularised linear fit, damped correction and per-throw limits keep early proposals small. Repeated measurements reduce the influence of jitter. A moved box changes the error relative to the same learned response. A scored visual result without coordinates contributes only to the score. Each mode has separate data. Hand-toss measurements test the workflow and do not calibrate robot dynamics.

[The simulator](throwing/physics.py) computes joint motion and ballistic flight from a stock SO-101 model, with a reproducible mounting offset, lag and scatter. It receives no target coordinates. It omits contact, bounce, drag, deformation and the desk's wrist-camera assembly. It cannot establish safe poses, achievable accuracy or gripper timing on the real arm.

The default feedback is local. **Ask Astra** appears after a measured throw with a configured engine. Select **Settings → Ask after every measured throw** to opt in for subsequent proposals. GPT-6.3 Astra selects one of four locally generated choices and explains it. The service receives recent numeric observations, box coordinates and bounded choices. Robot credentials, video, joint poses and raw job records stay out of the prompt. It cannot move the arm or expand limits. The optional engines are the signed-in Codex CLI and the OpenAI Responses API via `OPENAI_API_KEY` in the laptop process environment. On a model failure, continue locally.

## Data and verification

**Export data** downloads JSON for the current mode, including archived sessions, trial IDs, outcomes and available RUA evidence. Results live in `.throw-again/trials.sqlite3`. A restart restores simulator and webcam results. A fresh live session requires new physical teaching. The controller's own recordings are separate. Treat exports as internal desk data.

```sh
.venv/bin/python -m unittest discover -s tests
node --test tests/vision.test.mjs tests/objects.test.mjs
uv pip install --python .venv/bin/python playwright==1.61.0 ruff==0.16.5
.venv/bin/playwright install chromium
.venv/bin/python -m tests.study_smoke
.venv/bin/python tests/browser_smoke.py
.venv/bin/python -m tests.arm_smoke
.venv/bin/python -m tests.transport_smoke
.venv/bin/ruff check throwing tests scripts
```

The browser tests use temporary databases, synthetic video and an in-memory RUA transport. They never send live arm commands. The real desk checks used inventory, feedback, inspection of two completed jobs and compile-only verification of a sample release. A real USB calibration, supervised physical throw and live Astra response are separate acceptance checks.

For another Silver Lane laptop, run `.venv/bin/python scripts/package_app.py`. The team-only archive in `.throw-again/Throw Again - App.zip` includes the assignment helper, pinned assets and optional wrist viewer. It excludes the token, results, recordings, other control applications and Python environment. Unzip and start `./throw` for a hardware-locked session. An operator must configure their own authorised credential before using the desk.

The packed browser assets are already included. See [the asset notes](web/assets/NOTICE.txt) for provenance and rebuilding.
