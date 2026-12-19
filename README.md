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

## Develop

Run `uv run --locked python -m unittest -v` for offline tests. Use `uv add` for dependencies and commit the updated lockfile. Keep event-specific work in this repository. Choose one operator at a time and coordinate before switching the server or robot.
