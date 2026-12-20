# Short commands for the Silver Lane arm

For quick corrections while building, give one person or one Codex chat the controls. Keep development, debugging, tracking and pick-and-place work in a separate chat. The operator can type directly into the console even while Codex is busy. Chat processing and tool approvals can add delay.

**After any unexpected descent or loss of hold, keep this console offline.** The on-site team must inspect the hardware and clear the intended motion before control changes hands. Clearance for a stationary hold alone does not cover a jog.

## Try it offline

Run `./jog` in this project. Enter one line at a time. The demo starts from a historical raised pose and reports the modelled position. It never reads the token or contacts RUA.

```text
left 3
right 3
up 2
status
quit
```

## Resume after a dropout

**`./resume`** shows the last saved observation offline, including the time it was measured. It never treats a saved pose as current. If the controller is already in use, keep that owner in charge.

- **Inside the live jog terminal**, type `resume`. This locks motion, reuses the existing observer, and waits for fresh stationary joint feedback. Type `stop` to cancel the wait. No command is queued.
- **With no active bench**, the operator can use `./resume --wait` in a foreground terminal. It opens one read-only SDK client at a time, without cameras or a control session. When a connection fails, it closes the client and retries after 0.5, 1, 2, then 4 seconds. Ctrl-C exits. A changed assignment, existing session, active motion or controller interlock blocks the check.
- **After a successful read**, compare mode, jaw, largest joint change and model height with the saved values. A low, disabled arm still needs the main operator. The helper never enables motors or returns to a saved pose. A live jog still requires a raised, powered arm and a fresh local `ready`.

Each success replaces a private file in `.rua-tools/jog/last-observation.json` after a complete write. A separate `unverified-jog.json` marker survives an interrupted jog. Check the physical arm and job history before confirming again. Reading a new pose never clears this warning. A verified jog or a new operator confirmation retires it. The saved data contains no executable action or permission.

An existing idle bench can call `await lab.resume.wait_stable(client)` on its own client and pass the returned pose to `lab.resume.save_pose(pose)` in the private workspace. This checks the assignment and session before and after two seconds of advancing joint readings. It has no camera or movement authority.

The 20 December operator run took 8.1 s from helper launch to a measured low, disabled pose at 11:36:01 SGT. That was one read-only recovery. In a separate offline replay of 19 outage durations, the median delay from simulated reconnection to confirmation was 4.37 s, assuming immediate, steady feedback after each gap.

## Supervised use

1. Hand control over explicitly. End any other command loop first. Check [the assignment, hardware and shutdown guide](ARM.md). This console requires an **already powered, stationary, raised arm with empty jaws**. It will never enable, disable, home or operate the jaws.
2. One operator stays at the cutoff. Check the base, cables, people and objects throughout the full intended sweep. Allow for stopping distance. A modelled height cannot establish real clearance. Keep the [Silver Lane dashboard](https://app.hebbianrobotics.com/robots) available for **Stop arms**. Don't rely on chat or a network connection for an emergency.
3. Start **one** foreground terminal with `./jog --live` for direct input, or `./jog --live --codex` for input from both this terminal and Codex. [Arm Jog.command](Arm%20Jog.command) opens the latter on a Mac. The shared option allows processes running as this Mac user to send the listed commands over a private Unix socket. It opens no TCP port. Both start locked. The wrist viewer connects and RUA records each control session. The survey bench and the jog console share a local lock.
4. Check `status`. Once the full area is clear and supervised, type `ready` **in the foreground terminal**. This checks the arm and waits for two seconds of stable, advancing feedback. The approval lasts two minutes and covers at most ±12° of pan and ±6° of wrist tilt around that starting pose. Confirm again only after checking the area. The console never renews permission itself.
5. Type one command, wait for its measured result, then issue the next. With the shared console, you can also tell Codex **jog left 3**. The call is `./jog --live left 3`. If the console is absent or locked, no motion is sent. Plain `./jog left 3` is always offline.

| Input | Meaning |
| --- | --- |
| `left 3` / `right 3` | Rotate the base from the arm's perspective. Left decreases the pan angle. |
| `up 2` / `down 2` | Tilt the wrist. Up reduces wrist flex. The tip follows an arc. |
| `status` | Report pose, motor mode, session state, joint age and local video arrival age. |
| `look` | With the optional overhead camera, report the detected prop and cup rim in pixels. No motion or unlock needed. |
| `stop` | Cancel this console's pending jog, request a stop during execution, and lock further input. It cannot stop a job owned by a different console. Check actual motion locally. |
| `quit` | End the foreground console. **Torque can remain on.** Follow [ARM.md](ARM.md) before leaving. |

Use whole degrees from 1 to 5. The cap is 5°/s. A jog never authorizes a sweep, automatic following, a grasp or a release. The live path verifies the assigned arm, controller, current measured pose, unchanged opening, clearance, four projected poses, compiled job, recording, session ownership, feedback and revision. It monitors each job and checks its measured endpoint. It requires over 210 mm modelled clearance at the sampled wrist and gripper points before a jog, and over 200 mm during execution.

A command that arrives busy is discarded. The deadline to **call the SDK** is 2.5 s after local input. Network acknowledgement and physical movement take additional time. An accepted job can outlive its client. On interruption, missing acknowledgement or an unexpected result, check the actual arm, torque and job history before any new command. Never resend a relative movement blindly.

## Overhead view

After the existing camera owner has released the USB camera, start with `./jog --live --codex --overhead`. Type `look` or ask Codex for `jog look`. The viewer selects the external USB Camera by name with audio disabled. It checks local frame age and uses the camera-specific [detectors](lab/overhead.py). It saves no images. Pixel coordinates cannot establish depth, reachability, cable clearance or grasp success. The overhead feed is optional and never substitutes for the required wrist camera or joint readings.

## Measure the loop

Run **`./jog --timings`** to read the local log without opening a controller or camera. Newly started live consoles and survey benches record motion attempts in `.rua-tools/jog/timing.jsonl`. Read-only queries, syntax errors, and requests discarded by the input handler do not reach the motion logger. Records contain elapsed times, the command type, motion bounds, outcome and available measurement metadata. They omit credentials, pictures, raw commands and exception messages.

The report groups attempts by operation, axis when available, maximum joint travel and speed. It counts blocked, unacknowledged and incomplete commands separately. Only verified commands contribute to the timing percentiles. The sample count for each measurement excludes missing readings. Align the chat message with `entered_unix_ms` separately if measuring the time Codex took to dispatch a request.

| Measurement | What the Mac observed |
| --- | --- |
| Entry → SDK | From local console input or local sender start to calling the SDK after the checks. |
| SDK → acknowledgement | Time waiting for the SDK to return a job. RUA processing and network time are both included. |
| Entry → first change | First fresh sample at least 0.25° along the requested movement, including sensor and network lag. A missing reading means the threshold was not observed. |
| Job confirmed | The Mac received a successful job record and checked session ownership. A job can complete without the arm reaching its target. |
| Verified target | Fresh, stable joint readings satisfy the target checks. The jog also checks for displacement in the requested direction. |
| Result | The recorded motion routine finished, including session cleanup. Chat delivery and subsequent image processing are separate. |
| Controller duration | The controller's own finish time minus its acceptance time, if both are present. Never subtract times from different machines to infer network delay. |

### Offline results on 20 December

Ten warm 3° pan commands used the bench observation cache, 60 ms per simulated network call, a 90 ms sample age, 20 simulated video frames per second and a 1.45 s simulated motion. The first `ready` took 2.76 s once. The table excludes that step, process startup, chat and approval time.

| Seconds from console input | Median | 95th percentile |
| --- | ---: | ---: |
| SDK call | 1.492 | 1.501 |
| Simulated acknowledgement | 1.553 | 1.562 |
| First measured change | 2.022 | 2.113 |
| Job confirmed | 3.068 | 3.074 |
| Target verified | 4.104 | 4.113 |
| Result returned | 4.165 | 4.174 |

The median delay between job confirmation and stable target verification was 1.036 s. A separate trial with 160 ms calls and 180 ms sample age expired at 2.50 s with zero submissions. The real arm has not been benchmarked through this console. Use the next already-planned adjustment for a live trace once the operator clears it.

### What took time in the original chat

The [bench log](LAB_NOTES.md) records two different actions on 20 December, Singapore time.

| Request | Observed timeline | What we can conclude |
| --- | --- | --- |
| Point upwards | 10:22:27 request → 10:24:16 job accepted → 10:24:29 complete | Roughly 109 s elapsed before acceptance. That included investigation, coding and checks. The lift itself took 12.7 s. |
| Restore a stationary hold | 11:24:05 request → 11:24:38 hold → 11:24:42 chat confirmation | The motors were already off. One enable restored the hold. At 11:25:55 the SDK reported the controller offline again. |

Neither action measured the latency of a warm 3° jog. Keep the control chat available for the next command while another chat reviews saved records. If the arm stops responding, report the specific blocker immediately. A camera can still deliver images while motor readings have stopped.
