# SO-101 team starter

Connect to a running RUA server from this repository alone. The robot host runs MuJoCo or manages the assigned robot. This client needs [uv](https://docs.astral.sh/uv/) and the [RUA Python wheel](https://github.com/Hebbian-Robotics/rua/blob/45d359c/hebbian_rua/client/README.md#install). Use Apple Silicon macOS 14+ or supported Linux with glibc 2.39+.

## First connection

```bash
git clone https://github.com/leonardltk/hebbian-hackathon.git
cd hebbian-hackathon
uv sync --locked
cp -n .env.example .env
uv run --locked python check_connection.py
```

Set `RUA_API_URL` in this checkout’s ignored `.env` before checking a different server. The default, `http://127.0.0.1:8792`, reaches a simulator on **your own machine**. For team access use the authorized API origin provided by the host, without a `/v1` path. Set `RUA_ROBOT` for multiple robots and use `RUA_API_TOKEN` for an authenticated endpoint. See [assigned robot access](https://github.com/Hebbian-Robotics/rua/blob/45d359c/docs/cloud-quickstart.md). Exported variables take precedence. Parent dotenv files are ignored.

The check requires live joint updates. It never starts a control session or calls a model. Confirm the endpoint, robot, profile, arm state and feedback. A connection error means you should check the host, URL and credentials. Stale feedback means the controller or its simulator needs attention.

## Run the agent in simulation

First verify the host is serving the single-arm MuJoCo fixture. A matching name alone cannot prove the target is simulated. Do not run this example against hardware. Supply `OPENAI_API_KEY` in the local environment. Never commit secrets. Set `OPENAI_MODEL` or use `--model` to change models.

```bash
uv run --locked python agent.py --simulate "Set the gripper opening to 0.5 once, then report the measured opening."
```

Add `--camera sim_overview` or `--camera sim_wrist` to send that simulated view. With no camera selected the agent uses robot state. Task, observations and tool results go to OpenAI through the Responses API with stored conversation turns. RUA session recording is disabled. Each run is limited to six turns and 120 seconds. Check the printed tool results and final joint readings before repeating a task.

## Start Pick and Drop on the physical arm

On the configured bench Mac, check the arm, workspace and support for an upright return before you start.
Follow the [bench instructions](throw_lab/placement/README.md#start-continuous-operation).
After the checks, run this command from the hackathon checkout to start without prompts.

```sh
./app start --supervised
```

For guided startup, run `./app start` or double-click **Pick and Drop.command**.
Run `./app start --check` to check local files and dependencies offline.
Run `./app --help` to see the available modes.

## Simulate a camera-guided pick-and-drop

The [stationary placement application](throw_lab/placement/README.md) runs without an open chat.
It starts a private RUA server, locates a free pill on a plate in MuJoCo camera images, and verifies the drop in a cup.
The default run uses local decisions.
An optional Astra adviser can review images without access to robot tools.
The command has no physical arm option.

After you prepare the [local simulator and RUA binary](throw_lab/placement/README.md#prepare-the-simulator), run one placement in a new directory.

```sh
.venv/bin/python -m throw_lab.placement simulate --output artifacts/placement-01
.venv/bin/python -m throw_lab.placement.audit artifacts/placement-01
```

## Develop

Run `uv run --locked python -m unittest -v` for offline tests. Use `uv add` for dependencies and commit the updated lockfile. Keep event-specific work in this repository. Choose one operator at a time and coordinate before switching the server or robot.

## Throw Again in MuJoCo

Move a simulated cup and watch the SO-101 adjust its swing speed and jaw timing over ten throws.
The local app uses the RUA SDK's `SimStep` messages, the pinned arm meshes and servo model, and Three.js.
It never connects to a robot, camera, or RUA server.

### Start the simulator

Use a sibling `../rua` checkout at `e355e7e63ba29861c4d5cf6b7386dd0fd6083b11`, Python 3.14, uv, and npm.
The arm model comes from RUA's [SO-101 asset pin](../rua/robots/so101/assets.toml).
The app checks the XML and mesh digests before loading the model.

1. From the hackathon repository, install the simulation dependencies and cache the pinned model.

   ```sh
   uv sync --locked --group sim
   npm ci --prefix throw_lab/web
   mkdir -p .local
   revision=cebc667f5c8df182d08f248ce0760b8e4e2e71a0
   root=https://raw.githubusercontent.com/Hebbian-Robotics/so101
   file=robot-soft-gripper-camera.xml
   curl -fsSL "$root/$revision/setup/assets/robot/so101/$file" -o ".local/$file"
   ```

2. Run `.venv/bin/python -m throw_lab --open` in a terminal.
   On macOS you can also open **Throw Again.command**.
   Keep the terminal open during playback.
   Press Control+C to stop the server.

3. Drag the cup or select **Practice**, **Across**, or **Far**.
   Each round starts from the same ten practice throws.
   Use **Adjust** to compare both controls, one control, or fixed settings with matching disturbances.
   Select a throw number and scrub the timeline to inspect the release.

### Reproduce the experiment

```sh
.venv/bin/python -m unittest -v
.venv/bin/python -m throw_lab.benchmark --target B --csv artifacts/throws.csv
.venv/bin/python -m throw_lab.benchmark --target C --csv artifacts/far.csv
```

The benchmark runs 20 seeds per position.
Each seed includes ten practice throws followed by four paired rounds of ten.
The cup moves from (360, -40) mm to (325, 170) mm for B or (270, 230) mm for C.
The browser uses seed 0 for practice and seed 100 for each comparison.
The simulator varies the swing command by up to 2% and jaw delay by up to 8 ms.
Use `--step 0.0005` to halve the default 1 ms physics step.

The capsule starts between the jaws on each attempt.
The simulation uses rigid finger meshes, contact friction, a 3 g capsule (26 × 16 mm) and a stationary cup (90 mm inside diameter, 80 mm high).
These are modeling assumptions.
MuJoCo computes separation, flight and collisions.
The learner estimates how each control changes the capsule's horizontal position when its center descends to 13 mm above the rim.
It fits a local linear model to previous observations and limits each correction.
A hit requires bottom contact, containment within 1 mm tolerance and speed under 25 mm/s for the final 150 ms.

The learner reads simulated positions directly.
The test excludes camera estimation, pickup, controller motion planning, flexible finger deformation and physical calibration.
The settings are for this simulation only.
