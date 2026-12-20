# Silver Lane

Use the `sjr/` prefix for shared-project branches.

## Keep the operator loop short

**Carry the requested outcome through interruptions.** For a multi-step task, keep the object, destination, and evidence of success in view. A reconnect, a preview, an empty lift or a partial approach is a progress update. Before ending the turn, check what the user asked to see and whether it actually happened. If work remains and a safe, authorised next step is available, take it in the same turn. Don't wait for another “keep going”.

For the pill experiment, a pickup means seeing the pill lift clear of the lid and stay in the jaws. Placement means seeing it inside the burgundy cup with the jaws empty. Respect the latest stopping point. A request to pick up only ends at a verified pickup. A separate one-step request still covers just that step.

After an interruption, distinguish **never sent**, **outcome unknown**, and **measured result**. Recheck the live scene, ownership and actual pose when the connection returns. Resolve any uncertain submission against job history before replanning. Reuse the goal, never a cached command or clearance. If the user pauses, the workspace changes, or a real blocker remains, state the unfinished goal, last evidence and exact missing condition. Honour stop immediately.

Act on the first request. Run the next authorised check immediately. If blocked, say what failed, whether a command was sent and what would unblock it. Ask only for missing clearance or information needed for that action. Defer investigation and write-ups unless the cause affects whether the action is safe. If a retry stalls, report the blocker without waiting for a follow-up.

When reviewing the experiment, measure request to first action or concrete blocker and count operator follow-ups separately from SDK latency.

The main arm chat owns the hardware. For an established command, use the existing tool with its checks, then report the measured result or the specific blocker in one line. Keep diagnosis, code changes and timing analysis in the separate build chat. Only one thread controls the arm.

If an idle software viewer stalls, try one reconnect before a long investigation. Never replay an uncertain movement. A motor reset is a separate physical action. RUA disable can open the jaws and return the arm to its saved pose. After an unexpected descent, the local operator's clearance for a stationary hold covers only that hold.

For a quick handoff, `./resume` reads the last saved observation offline. At the live jog terminal, `resume` locks control and waits for fresh readings on the existing connection. With no other bench running, the operator can use `./resume --wait` for a read-only reconnect. Never infer current motor state, permission or an unfinished command from a checkpoint.

## Explicit jog requests

When the operator has handed control to the running, supervised [jog console](JOG.md) and explicitly requests a live jog, send one command to that console. For example, “jog left 3” maps to `./jog --live left 3`. If you already own the console's terminal, enter `left 3` directly there. Use the requested direction and whole degrees (1–5). The only directions are left, right, up and down. Use the console's `status` or `stop` for those requests.

Report the measured result or the blocker promptly. Never queue or replay a relative move, open a second controller, or use another path to bypass a refusal. Leave `ready` to the supervising operator. A jog does not authorize power changes, jaw movement, tracking or a pickup. The unflagged `./jog left 3` is an offline demo.

For timing reviews, `./jog --timings` reads recorded results offline. Keep the time from the chat request to local command entry separate. Never trigger a physical movement just to collect a latency sample.

For “jog look”, use `./jog --live look` on the shared console with overhead input enabled. This only reports detections in pixels. Leave an existing camera owner's feed alone.
