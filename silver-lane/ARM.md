# Silver Lane · Control the desk arm

See [the lab log](LAB_NOTES.md) for verified trial results, camera behaviour and the tabletop workflow. Always read the live state first. After a reconnect the saved rest pose can be elevated.

Open the [Silver Lane dashboard](https://app.hebbianrobotics.com/robots). The working route is **Mac → Hebbian RUA Cloud → controller → SO-101**. At our table the USB connection stays on the Raspberry Pi. Neither SSH to the Pi nor a direct USB connection to the Mac is needed. The team confirmed the physical arm by briefly covering its wrist lens while the motors were disabled.

## Check live status

Configure the [assignment](#local-assignment) first. From the project folder run the command below. It reads the raw Hebbian account token from the private `.env` file, pins the API to `https://api.hebbianrobotics.com` and checks the workspace, robot and arm. Two advancing samples confirm live feedback. The check never enables motors, starts a control session or takes pictures.

```sh
.venv/bin/python silver_lane.py
```

**If the mode is `holding`, the motors are on.** RUA can keep holding after the recording session ends. Keep a local operator at the cutoff and the workspace clear. Stop motion with **Stop arms** if needed. A stopped arm can still have torque.

For a normal shutdown, first verify the saved rest position is supported, the gripper can open safely and the entire return path is clear. The official viewer’s **Disable & Disconnect** opens the gripper, returns to the saved rest pose and attempts to restore its opening before disabling. Check for `disabled` afterward. An unsupported arm can fall if torque is released in place. See [Hebbian’s manual controls and recovery guidance](https://github.com/Hebbian-Robotics/rua/blob/main/docs/so101-manual-control.md#controls).

## Local assignment

Set these environment variables privately before launching the Silver Lane preset. Keep the raw token in the separate protected file described below. Copy each value from the verified desk inventory and controller configuration.

| Variable | Value |
| --- | --- |
| `SILVER_WORKSPACE` | Workspace UUID |
| `SILVER_ROBOT` | Robot UUID |
| `SILVER_ARM_ID` | Arm UUID |
| `SILVER_INVENTORY` | Arm inventory name |
| `SILVER_ROLE` | Controller role |
| `SILVER_CAMERA` | Wrist camera name |
| `SILVER_SERIAL` | Arm profile serial |

**The inventory name and controller role can differ.** Use the matching inventory entry’s `role` for state, `client.arm(role)` and job commands. RUA exposed one arm to this workspace. Another desk can share a Pi with a separate controller. If the assignment changes, recheck it physically with the organisers before running anything.

## Access and viewer

Keep one raw Hebbian RUA Cloud account token in the project’s `.env`, without quotes or a variable name. This file is ignored by Git. Use `chmod 600 .env` after replacing it. The helper reads the value as data and passes it to the RUA process. Never paste the value into chat or source the file from a shell. The key used here has control scope.

To open the official viewer on this Mac, run the following and visit the printed localhost link. **The viewer includes live controls.** Check the selected arm and coordinate with the team. The cloud controller requires recording when you connect for control, including camera and telemetry data.

```sh
.venv/bin/python silver_lane.py --viewer
```

The browser-approved CLI login also works independently of the token file. For a new teammate, sign into the [cloud dashboard](https://app.hebbianrobotics.com/) with the registered email and run `.venv/bin/rua auth login` once. Check for the right workspace and arm with these commands.

```sh
./arm-check --workspace "Silver Lane"
./arm-check --workspace "Silver Lane" --robot "$SILVER_ROBOT" --arm "$SILVER_ARM_ID"
```

If feedback is stale, an arm is offline, or the check reports a fault, inspect the desk with the organiser. During setup the controller briefly went offline and lost its retained plans. Recheck the assignment and live feedback after a reconnect. An API token cannot fix an offline controller.

## Read the controller from Python

This example uses the private token. Joint angles from the [Python SDK](https://github.com/Hebbian-Robotics/rua/blob/main/hebbian_rua/client/README.md) are in radians. The command-line check displays degrees.

```sh
.venv/bin/python - <<'PY'
import asyncio
from hebbian_rua import RuaClient
from silver_lane import API, ARM_ID, ROBOT, ROLE, read_token

async def main():
    async with RuaClient(server=API, robot=ROBOT, bearer_token=read_token()) as client:
        robot, = [r for r in await client.list_robots() if r.id == ROBOT]
        entry, = [a for a in robot.arms if a.id == ARM_ID and a.role == ROLE]
        if not entry.feedback_fresh:
            raise SystemExit("Stale arm feedback")
        state = await asyncio.wait_for(client.state(), timeout=10)
        arm, = [a for a in state.arms if a.arm == entry.role]
        print(arm.arm, arm.mode, arm.measured_joints, arm.gripper_opening)

asyncio.run(main())
PY
```

## Supervised checks on 20 December 2026

These are historical readings. Use the live check for current motor state.

| Singapore time | Trial | Measured result |
| --- | --- | --- |
| 10:21 | Wrist roll | A 4° wrist roll and return at a 5°/s limit moved from −82.69° to −79.00° and settled at −82.42°. Torque was then disabled at rest. |
| 10:24 | Lift | A lift at a 12°/s joint limit put the fingertip midpoint 527 mm above the modelled table, 0.4° from vertical. The gripper stayed at 14.3% opening. The session ended with motors holding under local supervision. |

Both jobs completed. The lift used the soft-gripper camera model, four controller pose previews and live joint feedback. The measurements come from joint encoders and the controller’s geometry. No independent external height measurement was taken.

To inspect a retained run, use `.venv/bin/rua job inspect JOB_ID --robot "$SILVER_ROBOT"` with your own job ID. See Hebbian’s [cloud quickstart](https://github.com/Hebbian-Robotics/rua/blob/main/docs/cloud-quickstart.md), [controller layout](https://github.com/Hebbian-Robotics/rua/blob/main/docs/controller.md#serving-independent-controllers-from-one-process), [shared sessions](https://github.com/Hebbian-Robotics/rua/blob/main/docs/sessions.md) and [motion checks](https://github.com/Hebbian-Robotics/rua/blob/main/docs/control-model.md).

## Recreate the CLI if needed

```sh
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python 'hebbian-rua==0.3.0'
.venv/bin/rua --version
```

The viewer uses the matching [official source release](https://github.com/Hebbian-Robotics/rua/tree/v0.3.0) under `.rua-tools/rua`. To rebuild there, use Node 24 and pnpm 12.16.1, then run `pnpm install --frozen-lockfile` and `pnpm build`.
