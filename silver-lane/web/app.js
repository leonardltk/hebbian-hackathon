import { Q, icons, label, metrics, chart, n2 } from "./display.js";
import { Camera } from "./camera.js";
import { createScene } from "./scene.js";

icons();
let mode = "sim",
  state,
  desk,
  token,
  coaches = [],
  engine,
  all = false,
  scene,
  busy = false,
  auto = false,
  playing = false;
let wristAvailable = false,
  wristSocket,
  wristUrl,
  wristTimer,
  wristLast;
let cameraReady = false,
  observing = false,
  watchError = "",
  lastWatch = 0,
  enabling = false;
let motion = null,
  topView = false,
  animate = !matchMedia("(prefers-reduced-motion: reduce)").matches;
let showGuide = true,
  toastTimer,
  autoCoach = false,
  running = "",
  stopping = false;
const pause = (ms) => new Promise((r) => setTimeout(r, ms));
const isSim = () => mode === "sim",
  isLive = () => mode === "live";
const camera = new Camera(
  () => {
    if (state && !isSim()) render();
  },
  change,
  error,
);
function toast(msg) {
  Q("toast").textContent = msg;
  Q("toast").hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (Q("toast").hidden = true), 3400);
}
function error(e) {
  auto = false;
  Q("notice").querySelector("span").textContent =
    e.message || "Something went wrong. Check the selected setup.";
  Q("notice").hidden = false;
}
Q("notice").querySelector("button").onclick = () => (Q("notice").hidden = true);

function receive(payload) {
  if (payload.lane.mode !== mode) return;
  token = payload.key;
  state = payload.lane;
  desk = payload.desk;
  coaches = payload.coaches;
  cameraReady = payload.cameraReady;
  wristAvailable = payload.wrist;
  engine = coaches.includes(engine) ? engine : coaches[0];
}
async function fetchJson(path, options = {}) {
  const r = await fetch(path, options);
  if (r.status === 403)
    throw new Error(
      "This window has expired. Reload to reconnect to the laptop.",
    );
  const data = await r.json();
  if (!r.ok)
    throw new Error(data.error || "Request failed. Check the laptop runtime.", {
      cause: data.code,
    });
  return data;
}
async function refresh() {
  receive(await fetchJson(`/api/${mode}/state`));
  render();
}
async function request(action, body = {}) {
  return await fetchJson(`/api/${mode}`, {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Throw-Key": token },
    body: JSON.stringify({
      id: state.id,
      version: state.version,
      action,
      ...body,
    }),
  });
}
async function change(action, body) {
  const payload = await request(action, body);
  receive(payload);
  render();
  return payload;
}
async function task(fn) {
  if (busy) return;
  busy = true;
  Q("notice").hidden = true;
  render();
  try {
    await fn();
  } catch (e) {
    auto = false;
    if (camera.capturing) camera.finish();
    try {
      await refresh();
    } catch {}
    error(e);
  } finally {
    busy = false;
    playing = false;
    running = "";
    render();
  }
}

function modal(title, html, button = "Done", cancel = "Cancel") {
  const d = Q("modal");
  Q("dialog-title").textContent = title;
  Q("stop-dialog").hidden = !isLive() || !desk?.connected;
  Q("dialog-body").innerHTML = html;
  Q("accept").textContent = button;
  Q("cancel").textContent = cancel;
  Q("cancel").hidden = !cancel;
  d.returnValue = "";
  d.showModal();
  Q("modal-form").onsubmit = (e) => {
    e.preventDefault();
    d.close("ok");
  };
  Q("cancel").onclick = Q("close-dialog").onclick = () => d.close("");
  return new Promise(
    (resolve) =>
      (d.onclose = () =>
        resolve(d.returnValue === "ok" ? new FormData(Q("modal-form")) : null)),
  );
}
function guide() {
  return modal(
    "How to throw",
    `<ol>
    <li><b>Simulator</b> runs two grip checks and ten scored throws. Click Run a round to watch them all. The dotted arc is an aiming guide.</li>
    <li><b>Move the box</b> by dragging it. Each new position starts a scorecard and keeps the learned corrections.</li>
    <li><b>Webcam</b> lets you try the tracker with a hand toss. Measure a rectangular mat, click its four corners and mark the inside of the box. Sample a bright prop.</li>
    <li><b>Live arm</b> uses a confirmed robot and arm through Hebbian Cloud. Teach both poses, check one drop and run a slow empty swing before a throw.</li>
    </ol><p>Keep the lane clear and use a soft, lightweight prop with a backstop. A local operator must be able to cut power. Network stop can be delayed.</p>
    <p>Read the project README for setup and recovery. No arm moves on launch.</p>`,
    "Got it",
    "",
  );
}
Q("help").onclick = guide;
Q("settings").onclick = async () => {
  const options = coaches
    .map(
      (c) =>
        `<option value="${c}" ${engine === c ? "selected" : ""}>${c === "codex" ? "Codex CLI" : "OpenAI Responses"} · GPT-6.3 Astra</option>`,
    )
    .join("");
  const a = await modal(
    "Settings",
    `
    <b>Practice lane</b>
    <label class="check"><input type="checkbox" name="animate" ${animate ? "checked" : ""}>Animate each simulated throw</label>
    <label class="check"><input type="checkbox" name="guide" ${showGuide ? "checked" : ""}>Show the dotted aim guide</label>
    <b>Feedback</b>
    <p>Local feedback fits speed, release and pan to measured landings. Astra can select a bounded correction and explain it.</p>
    ${
      options
        ? `<label>Coach<select name="engine">${options}</select></label>
    <label class="check"><input type="checkbox" name="autoCoach" ${autoCoach ? "checked" : ""}>Ask after every measured throw</label>
    <small>Uses credits. Only numeric trial data and candidate adjustments go to OpenAI. Video stays on the laptop.</small>`
        : "<p>To enable Astra, launch <code>./throw --codex</code> with Codex signed in, or set <code>OPENAI_API_KEY</code> in the server environment.</p>"
    }
    <small>Simulation, webcam and arm results are stored separately on the laptop.</small>`,
    "Save",
  );
  if (!a) return;
  animate = a.has("animate");
  showGuide = a.has("guide");
  autoCoach = a.has("autoCoach");
  engine = a.get("engine") || coaches[0];
  scene?.setGuide?.(showGuide);
  render();
};

async function chooseMode(next) {
  if (busy || auto || mode === next) return;
  if (desk?.connected && isLive())
    return error(new Error("Home and disable the arm before switching modes."));
  if (camera.capturing)
    return error(new Error("Finish recording the attempt before switching."));
  if (!isSim()) camera.close(false);
  closeWrist();
  mode = next;
  motion = null;
  watchError = "";
  lastWatch = 0;
  all = false;
  state = null;
  Q("notice").hidden = true;
  try {
    await refresh();
    if (isLive()) watchDesk();
  } catch (e) {
    error(e);
  }
}
document
  .querySelectorAll("[data-mode]")
  .forEach((el) => (el.onclick = () => chooseMode(el.dataset.mode)));
function cornerInfo() {
  return `<p>Keep the camera fixed above a rectangular mat. Look from the robot toward the far end. Mark the corners in this order.</p>
    <pre>  FAR LEFT  2 ───────── 3  FAR RIGHT
            │           │
 NEAR LEFT  1 ───────── 4  NEAR RIGHT
                 ↑
                ARM</pre>
    <div class="pair">
      <button type="button" class="thin" data-size="297,210">A4 landscape</button>
      <button type="button" class="thin" data-size="420,297">A3 landscape</button>
    </div>
    <div class="pair">
      <label>Near to far · mm<input name="length" type="number" required min="100" max="3000" value="${state.calibration?.length || 600}"></label>
      <label>Left to right · mm<input name="width" type="number" required min="100" max="3000" value="${state.calibration?.width || 400}"></label>
    </div><p>Measure the actual mat. Saving a new calibration starts a fresh session and archives the old results.</p>`;
}
async function markMat() {
  if (isLive() && desk?.connected)
    return error(new Error("Home and disable before recalibrating."));
  const dialog = modal("Calibrate the mat", cornerInfo(), "Mark corners");
  for (const button of Q("dialog-body").querySelectorAll("[data-size]")) {
    button.onclick = () => {
      const [length, width] = button.dataset.size.split(",");
      Q("modal-form").elements.namedItem("length").value = length;
      Q("modal-form").elements.namedItem("width").value = width;
    };
  }
  const data = await dialog;
  if (data)
    camera.select("corners", {
      length: +data.get("length"),
      width: +data.get("width"),
    });
}
Q("mat").onclick = markMat;
Q("connect").onclick = () => task(() => camera.start());
Q("reuse").onclick = () =>
  task(async () => {
    camera.confirmed = false;
    await change("reuse");
    toast("Mat and box copied. Verify the overlay before use.");
  });
function updateTarget(target) {
  if (auto || playing || busy || !isSim()) {
    scene?.update(state);
    return;
  }
  task(async () => {
    motion = null;
    await change("target", { target });
    toast("Target moved · Learning retained");
  });
}
Q("edit-box").onclick = async () => {
  const t = state.target;
  const data = await modal(
    "Set target",
    `<p>Enter the box centre and opening in millimetres. Positive lateral values move the box to the arm’s left.</p>
  <div class="pair"><label>Range<input name="x" type="number" min="315" max="450" required value="${t.x}"></label>
  <label>Lateral<input name="y" type="number" min="-75" max="75" required value="${t.y}"></label></div>
  <div class="pair"><label>Depth<input name="depth" type="number" min="20" max="120" required value="${t.depth}"></label>
  <label>Width<input name="width" type="number" min="20" max="120" required value="${t.width}"></label></div>
  <small>Changing the box starts a new round and keeps the learned corrections.</small>`,
    "Set target",
  );
  if (data)
    updateTarget(Object.fromEntries([...data].map(([k, v]) => [k, +v])));
};
for (const id of ["side", "overhead"])
  Q(id).onclick = () => {
    topView = id === "overhead";
    scene?.setTop?.(topView);
    Q("side").setAttribute("aria-pressed", String(!topView));
    Q("overhead").setAttribute("aria-pressed", String(topView));
  };
Q("replay").onclick = () =>
  task(async () => {
    playing = true;
    render();
    await scene.play(motion);
  });
Q("all-records").onclick = () => {
  all = !all;
  metrics(state, all);
};
Q("reset").onclick = async () => {
  if (
    await modal(
      "Reset this session?",
      "<p>Clear the current learning and scorecard. The previous attempts stay in your local export. The other modes are unchanged.</p>",
      "Reset session",
    )
  ) {
    task(async () => {
      camera.clear();
      motion = null;
      await change("reset");
    });
  }
};
Q("skip").onclick = () => task(() => change("skip"));

async function askCoach(automatic = false) {
  if (!engine) return Q("settings").onclick();
  if (!automatic) {
    const ok = await modal(
      "Ask Astra",
      `<p>GPT-6.3 Astra will choose a bounded correction from recent measurements. ${engine === "codex" ? "Uses this laptop’s signed-in Codex CLI." : "Uses the configured OpenAI API key."}</p>
      <p>Only numeric trial data and candidate adjustments are sent. No video or robot credentials. This uses credits.</p>`,
      "Ask Astra",
    );
    if (!ok) return;
  }
  running = "Asking Astra…";
  render();
  try {
    await change("coach", { engine });
  } catch (e) {
    autoCoach = false;
    throw e;
  } finally {
    running = "";
  }
}
Q("coach").onclick = () =>
  task(() => (state.coach ? change("local") : askCoach()));
async function feedback() {
  if (
    autoCoach &&
    !state.complete &&
    state.records.at(-1)?.plan.kind === "throw" &&
    state.records.at(-1)?.point
  )
    await askCoach(true);
}
async function practice() {
  playing = true;
  render();
  const payload = await request("practice");
  motion = payload.motion;
  if (animate && scene) await scene.play(motion, auto);
  else await pause(auto ? 260 : 80);
  receive(payload);
  playing = false;
  render();
  await feedback();
}
Q("auto").onclick = () => {
  if (auto) {
    auto = false;
    render();
    return;
  }
  if (!isSim() || busy) return;
  task(async () => {
    if (state.complete) await change("round");
    auto = true;
    render();
    try {
      while (auto && isSim() && !state.complete) {
        await practice();
        if (!state.complete) await pause(animate ? 460 : 200);
      }
    } finally {
      auto = false;
    }
  });
};
function renderPlan() {
  const s = state,
    p = s.plan,
    drop = p.kind === "drop",
    done = s.complete && s.target;
  const sim = isSim(),
    live = isLive();
  Q("stage").textContent = done
    ? "Round complete"
    : drop
      ? "Warm-up"
      : "Next throw";
  Q("next-title").textContent = done
    ? `${s.hits} in the box`
    : drop
      ? sim
        ? `Drop test ${3 - s.drops} of 2`
        : "Drop test"
      : `Throw ${n2(s.attempts + 1)} of 10`;
  const settingUp =
    !sim &&
    !s.pending &&
    (!camera.stream ||
      !s.calibration ||
      !s.target ||
      !!camera.tool ||
      !camera.confirmed);
  Q("setup-steps").hidden = !settingUp || (live && !desk);
  Q("params").hidden = settingUp;
  const doneSteps = [!!s.calibration, !!s.target, !!camera.sampled];
  const activeStep =
    { corners: 0, box: 1, colour: 2 }[camera.tool] ?? doneSteps.indexOf(false);
  [...Q("setup-steps").children].forEach((item, i) => {
    item.classList.toggle("current", !!camera.stream && i === activeStep);
    item.classList.toggle("marked", doneSteps[i] && i !== activeStep);
  });
  Q("skip").hidden =
    live || !drop || !!s.pending || (!sim && (!s.target || settingUp));
  Q("next-note").textContent = done
    ? "Move the box to test adaptation, or run another ten with the same target."
    : p.note;
  const last = s.records.at(-1);
  const data = done ? last.plan : p;
  Q("speed").textContent = drop ? "0.00" : data.speed.toFixed(2);
  Q("release").textContent = drop ? "Still" : data.release.toFixed(1) + "%";
  Q("release-unit").textContent = drop ? "no swing" : "of swing";
  Q("aim").textContent = Math.abs(data.aim).toFixed(1) + "°";
  Q("aim-unit").textContent =
    data.aim > 0 ? "right" : data.aim < 0 ? "left" : "centre";
  Q("coach-block").hidden = !!s.pending || !s.target || !!done || settingUp;
  label(
    Q("advisor"),
    s.coach ? "stars" : "pulse",
    s.coach ? "GPT-6.3 Astra" : "Local feedback",
  );
  const canAsk =
    !drop && !done && s.records.some((t) => t.plan.kind === "throw" && t.point);
  Q("coach").hidden = !canAsk && !!engine;
  label(
    Q("coach"),
    s.coach ? "reset" : "stars",
    s.coach ? "Use local" : engine ? "Ask Astra" : "Set up Astra",
  );
  Q("advice").hidden = !s.coach;
  Q("advice").textContent = s.coach?.reason || "";
  Q("auto").hidden = !sim;
  label(
    Q("auto"),
    auto ? "pause" : "fast",
    auto ? "Pause round" : done ? "Run another round" : "Run a round",
  );
  Q("auto").disabled = busy && !auto;
  Q("replay").hidden = !motion || !scene;
  Q("review").hidden = true;
  Q("camera-step").hidden = !(
    live &&
    desk &&
    cameraReady &&
    camera.stream &&
    !s.calibration &&
    !camera.tool
  );
  Q("reuse").disabled = busy;
  Q("throw-panel").hidden = false;
  Q("primary").hidden = false;
  Q("primary").disabled = busy;
  Q("status").textContent = playing
    ? drop
      ? "RELEASING"
      : "THROWING"
    : "SO-101";
  let args = done
    ? ["reset", "Start next ten"]
    : drop
      ? ["down", "Run drop test"]
      : ["play", "Throw once"];
  if (!sim) args = cameraPlan(args);
  if (busy)
    args = [
      "pulse",
      running || (playing ? (drop ? "Dropping…" : "Throwing…") : "Working…"),
    ];
  label(Q("primary"), ...args);
}
function cameraPlan(args) {
  const s = state,
    live = isLive(),
    pending = s.pending;
  if (live && !desk) {
    Q("next-title").textContent = "Connect the arm";
    Q("stage").textContent = "RUA Cloud";
    Q("next-note").textContent =
      "Check your assignment, then launch the app with the confirmed robot ID and controller role.";
    Q("skip").hidden = true;
    return ["cloud", "Check Hebbian Cloud"];
  }
  if (pending && !camera.capturing) {
    const a = camera.proposal,
      ready = pending.status === "review";
    Q("stage").textContent = ready ? "Confirm result" : "Unconfirmed run";
    Q("next-title").textContent = ready
      ? a
        ? `${Math.round(Math.hypot(a.mm[0] - s.target.x, a.mm[1] - s.target.y))} mm from centre`
        : "Where did it land?"
      : "Check the arm";
    Q("next-note").textContent = ready
      ? a
        ? (a.source === "manual"
            ? "Manually marked. "
            : "Settled position detected. ") +
          "Confirm the point, or mark the first contact on a replay frame."
        : "Tap a landing in the image. If the prop is hidden, score in or out without a distance."
      : "Inspect RUA and the physical arm. This attempt cannot be used for learning.";
    Q("review").hidden = false;
    Q("primary").hidden = true;
    Q("confirm").hidden = !a || !ready;
    Q("in").hidden = Q("out").hidden = !ready;
    Q("in").textContent = "In · score only";
    Q("out").textContent = "Out · score only";
    return ["check", "Save landing"];
  }
  if (camera.capturing) {
    Q("stage").textContent = "Recording";
    Q("next-title").textContent = "Watching the mat";
    Q("next-note").textContent =
      "Wait until the prop stops, then review the point.";
    return ["stop", "Finish recording"];
  }
  if (
    !camera.stream ||
    !s.calibration ||
    !s.target ||
    camera.tool ||
    !camera.confirmed
  ) {
    Q("stage").textContent = "Camera setup";
    let title = "Prepare the lane",
      copy =
        "Use a rectangular mat or a flat A4 or A3 sheet with its long edge down the lane.",
      cta = "Start camera";
    if (!camera.stream) Q("primary").hidden = true;
    if (camera.stream) {
      if (camera.tool) {
        title = {
          corners: "Mark the mat",
          box: "Mark the box",
          colour: "Sample the prop",
        }[camera.tool];
        copy = Q("camera-instructions").textContent;
        cta = "Cancel selection";
      } else if (!s.calibration) {
        title = "Calibrate the mat";
        copy =
          "Use a flat, measured rectangle. The four corners correct for camera perspective.";
        cta = "Mark the mat";
      } else if (!s.target) {
        title = "Set the target";
        copy =
          "Mark two diagonally opposite inside corners of the box. Align it with the mat.";
        cta = "Mark the box";
      } else {
        title = "Verify the overlay";
        copy =
          "Confirm the mat and box lines match the scene. Use Mat to recalibrate if the camera moved.";
        cta = "Overlay matches";
      }
    }
    Q("next-title").textContent = title;
    Q("next-note").textContent = copy;
    return [camera.tool ? "close" : "scan", cta];
  }
  if (s.complete) return args;
  if (live) {
    const op = nextOp();
    if (op === "blocked") {
      Q("primary").disabled = true;
      Q("stage").textContent = "Arm paused";
      Q("next-title").textContent = "Waiting for handover";
      Q("next-note").textContent = blockReason();
      return ["arm", "Control locked"];
    }
    return ["arm", opLabel(op)];
  }
  return ["camera", "Record attempt"];
}

function blockReason() {
  if (desk?.halted)
    return "Stop is latched. Inspect the arm and the last run in RUA.";
  if (watchError) return watchError.message || "No Hebbian feedback.";
  const sample = desk?.observation;
  if (!sample || Date.now() / 1000 - sample.at > 10)
    return "Waiting for fresh Hebbian feedback.";
  if (desk.sessionState === "other" || desk.sessionState === "shared")
    return "Another client is connected. Coordinate with them before taking control.";
  if (desk.sessionState === "lost")
    return "The recording session ended. Inspect RUA and check motor power at the desk.";
  if (sample.stale)
    return "Joint feedback was delayed. Waiting for a fresh reading.";
  if (sample.blocked)
    return "The arm is busy, unavailable or interlocked. Check RUA.";
  if (!desk.enabled && sample.mode !== "disabled")
    return "Motors may be on. Ask the current operator to return to supported rest and verify disabled before handover.";
  if (desk.enabled && sample.mode !== "holding")
    return "Unexpected motor state. Check the arm in RUA.";
  return "";
}
async function watchDesk() {
  if (
    !isLive() ||
    !desk ||
    observing ||
    document.hidden ||
    !state ||
    busy ||
    Date.now() - lastWatch < 2400
  )
    return;
  observing = true;
  lastWatch = Date.now();
  const id = state.id,
    version = state.version;
  try {
    const result = await request("watch");
    if (!busy && isLive() && state?.id === id && state.version === version) {
      desk = result.desk;
      watchError = "";
    }
  } catch (e) {
    if (!busy && isLive() && state?.id === id && state.version === version)
      watchError = e;
  } finally {
    observing = false;
    if (!busy && isLive() && state && desk) render();
  }
}
setInterval(watchDesk, 900);
document.addEventListener("visibilitychange", watchDesk);
function nextOp() {
  if (blockReason()) return "blocked";
  if (!desk.poses.finish) return "finish";
  if (!desk.poses.load) return "load";
  if (!desk.enabled) return "enable";
  if (desk.atFinish) return "return";
  if (!desk.gripped && desk.observation?.opening < desk.opening - 0.09)
    return "open";
  if (!state.drops && !desk.dry) return "dry";
  if (!desk.gripped) return "grip";
  return state.plan.kind;
}
function opLabel(name) {
  return {
    read: "Read state",
    finish: "Teach finish",
    load: "Teach load",
    enable: "Enable hold",
    dry: "Review dry swing",
    open: "Review opening",
    grip: "Review grip",
    return: "Review return",
    drop: "Review drop",
    throw: "Review throw",
    disable: "Home & disable",
    unlock: "Acknowledge stop",
  }[name];
}
function closeWrist() {
  const s = wristSocket;
  wristSocket = null;
  s?.close();
  clearInterval(wristTimer);
  if (wristUrl) URL.revokeObjectURL(wristUrl);
  wristUrl = null;
  wristLast = 0;
  Q("wrist-frame").hidden = true;
  Q("wrist-frame").removeAttribute("src");
  Q("wrist-view").hidden = true;
  label(Q("wrist-toggle"), "camera", "Show wrist view");
}
Q("wrist-toggle").onclick = () => {
  if (wristSocket) return closeWrist();
  if (!isLive() || !wristAvailable) return;
  const s = (wristSocket = new WebSocket(
    "ws://" + location.host + "/api/live/wrist",
  ));
  label(Q("wrist-toggle"), "close", "Close wrist view");
  Q("wrist-view").hidden = false;
  Q("wrist-state").textContent = "Connecting to Hebbian video…";
  s.onopen = () => {
    if (s === wristSocket) s.send(token);
  };
  s.onmessage = (e) => {
    if (s !== wristSocket) return;
    const old = wristUrl;
    wristUrl = URL.createObjectURL(new Blob([e.data], { type: "image/jpeg" }));
    Q("wrist-frame").src = wristUrl;
    Q("wrist-frame").hidden = false;
    if (old) URL.revokeObjectURL(old);
    wristLast = performance.now();
    Q("wrist-state").textContent = "Receiving wrist video · View only";
  };
  wristTimer = setInterval(() => {
    if (wristLast && performance.now() - wristLast > 750) {
      Q("wrist-frame").hidden = true;
      Q("wrist-state").textContent = "Video stalled · Check the arm directly";
    }
  }, 220);
  s.onclose = () => {
    if (s !== wristSocket) return;
    closeWrist();
    error(
      new Error(
        "Wrist video unavailable. Check the assigned camera and the optional cup tracker dependencies. The overhead webcam works independently.",
      ),
    );
  };
};
function renderArm() {
  Q("live-bar").hidden = Q("arm-panel").hidden = !isLive();
  if (!isLive()) return;
  Q("wrist-toggle").hidden = !wristAvailable;
  Q("desk-tools").hidden = !desk;
  Q("stop").disabled = stopping || !(desk?.connected || enabling);
  Q("stop").hidden = !(desk?.connected || enabling);
  Q("stop").title = desk?.connected
    ? "Request a hold. Torque may remain on."
    : "Use the controlling client or local cutoff.";
  Q("desk-name").textContent = desk
    ? desk.label || "Role " + desk.arm
    : "Live arm locked";
  Q("desk-name").title = desk ? desk.robot + " / " + desk.arm : "";
  const sample = desk?.observation;
  const expired = sample && Date.now() / 1000 - sample.at > 10;
  const uncertain = !!(watchError || expired || sample?.stale);
  const unavailable =
    watchError?.cause === "robot_offline"
      ? "Robot offline"
      : "Feedback unavailable";
  const status = desk?.halted
    ? "Stop latched"
    : watchError
      ? unavailable
      : expired
        ? "Refreshing status…"
        : sample?.stale
          ? "Delayed feedback"
          : {
              other: "Other client connected",
              free: "No control session",
              observers: "Observers acknowledged",
              ours: "Recording · Our session",
              shared: "Shared session · Paused",
              lost: "Session lost",
            }[desk?.sessionState] || "Checking Hebbian…";
  Q("hardware-status").textContent = !desk
    ? ""
    : status +
      (uncertain
        ? " · Motor power unknown"
        : sample
          ? " · Last read " +
            sample.mode +
            (sample.mode === "holding" ? " · Motors on" : "")
          : "") +
      (!desk.connected && (uncertain || sample?.mode !== "disabled")
        ? " · View only"
        : "");
  Q("hardware-status").classList.toggle(
    "powered",
    uncertain || sample?.mode === "holding" || sample?.mode === "moving",
  );
  Q("arm-guidance").textContent = !desk
    ? "For this desk use ./throw --silver-lane --codex. For another assigned arm use ./throw --robot ROBOT_ID --arm ARM_ROLE after CLI sign-in. Keep the camera on this laptop and the SO-101 attached to the Pi."
    : desk.halted
      ? "Check the physical arm and job in RUA. Acknowledge only when stationary. If needed, clear the return path and use Home & disable. No automatic recovery."
      : !desk.enabled
        ? blockReason() ||
          "With torque off, support the arm and teach the end of the swing first, then a stable, supported load position. Keep a local operator at the cutoff."
        : blockReason() ||
          "Use a stable prop holder. Keep hands clear of powered hardware. Verify grip visually. Stop requests a hold and can leave torque on.";
  if (!desk) return;
  Q("arm-sample").textContent =
    `Role ${desk.arm}  ·  ${desk.robot}\n` +
    (!uncertain && sample?.joints?.length
      ? `${sample.joints.map((x) => ((x * 180) / Math.PI).toFixed(1) + "°").join("   ")}  ·  opening ${sample.opening == null ? "unknown" : Math.round(sample.opening * 100) + "%"}  ·  ${new Date(sample.at * 1000).toLocaleTimeString()}  ·  received ${sample.age ?? "?"} ms old${sample.tip ? "\nController tool position (mm)   " + sample.tip.join("   ") : ""}${desk.lastRun ? "\nLast run " + desk.lastRun : ""}`
      : "Waiting for feedback.");
  Q("observers").hidden = !desk.others?.length;
  Q("roster").textContent =
    (desk.agreed ? "Agreed observers · " : "Other RUA clients · ") +
    (desk.others || []).join(", ");
  Q("agree").hidden = desk.agreed;
  Q("agree").disabled =
    busy || uncertain || (!desk.connected && sample?.mode !== "disabled");
  Q("agree").title = Q("agree").disabled
    ? "Wait for a supported, disabled handover."
    : "Acknowledge only after coordinating directly.";
  document.querySelectorAll("[data-op]").forEach((el) => {
    const op = el.dataset.op;
    el.classList.toggle("taught", !!desk.poses[op]);
    const safe = ["read", "disable", "unlock"].includes(op);
    el.hidden = op === "unlock" && !desk.halted;
    el.disabled =
      busy ||
      (!safe && (!!blockReason() || !!state.pending)) ||
      (["finish", "load"].includes(op) &&
        (desk.enabled || state.records.length > 0)) ||
      (op === "enable" &&
        (desk.enabled ||
          !desk.poses.load ||
          !desk.poses.finish ||
          !state.target)) ||
      (op === "disable" && !desk.connected) ||
      (["open", "dry", "grip", "return"].includes(op) && !desk.enabled);
  });
}
function render() {
  if (!state) return;
  const sim = isSim(),
    live = isLive(),
    s = state;
  document.body.classList.toggle("camera", !sim);
  for (const el of document.querySelectorAll("[data-mode]")) {
    el.setAttribute("aria-pressed", String(el.dataset.mode === mode));
    el.disabled = busy || auto || camera.capturing;
  }
  Q("mode-title").textContent = sim
    ? "Practice lane"
    : live
      ? "Arm control"
      : "Webcam practice";
  Q("context").textContent = sim
    ? "Simulation"
    : live
      ? desk
        ? "Supervised"
        : "Read only"
      : "Camera only";
  Q("context").className = "tag" + (live ? " warn" : "");
  Q("export").href = `/api/${mode}/export`;
  Q("simulator").hidden = !sim;
  Q("webcam").hidden = sim;
  Q("route").textContent = sim
    ? "Simulation on this laptop"
    : live
      ? "Laptop ↔ Hebbian Cloud ↔ Raspberry Pi ↔ SO-101"
      : "USB webcam ↔ Laptop";
  if (sim) {
    if (scene && !playing) scene.update(state);
  } else camera.sync(s);
  renderPlan();
  renderArm();
  for (const id of [
    "skip",
    "reset",
    "replay",
    "edit-box",
    "coach",
    "settings",
    "confirm",
    "in",
    "out",
    "discard",
    "connect",
    "discover",
  ])
    Q(id).disabled = busy;
  Q("reset").disabled = busy || !!s.pending || !!(live && desk?.connected);
  Q("scene").style.pointerEvents = busy || auto ? "none" : "auto";
  metrics(s, all);
}

async function discover() {
  const payload = await change("discover");
  Q("robots").textContent =
    payload.robots
      .map((r) => {
        const arms = r.arms.map((a) => {
          const reading =
            r.readiness !== "offline" && a.fresh && a.mode
              ? a.mode + " · fresh feedback"
              : "Motor power unknown · no fresh feedback";
          return `${a.name} · role ${a.role} (${a.id}) · ${reading}`;
        });
        const permission = r.control ? "control permission" : "read only";
        return [
          `${r.id} · ${r.location || "Assigned robot"} · ${r.readiness} · ${permission}`,
          ...arms,
        ].join("\n");
      })
      .join("\n\n") || "No robots assigned to this account yet.";
  Q("arm-panel").scrollIntoView({ block: "nearest" });
}
Q("discover").onclick = () => task(discover);
Q("agree").onclick = () =>
  task(async () => {
    const roster = desk.roster;
    const ok = modal(
      "Confirm control handover",
      '<p id="others-list"></p><p>Every RUA client can still move the arm. This only records your agreement for the current connections. A reconnect requires a new check.</p><label class="check"><input type="checkbox" required>I spoke to every client listed. They are observing only and agreed that this app has control.</label>',
      "Acknowledge",
    );
    Q("others-list").textContent = desk.others.join(", ");
    if (await ok) await change("observers", { confirm: "observers", roster });
  });
const confirmations = {
  enable:
    "Enable torque at the supported load pose and start a recorded RUA session including the wrist camera and telemetry. Confirm nobody else is controlling the arm. Keep the entire path clear.",
  disable:
    "The jaws can open and the arm can move back to its enable pose before torque switches off. Confirm the load pose has stable support and the whole return path is clear.",
  unlock:
    "Acknowledge the interruption after verifying RUA state and physical clearance. No movement will be sent.",
  open: "The jaws will open at the taught load pose. Keep clear of the gripper.",
  grip: "Close on a lightweight prop in a stable holder. No hands inside the workspace. Check the grip after the move.",
  dry: "Empty gripper only. Follow the taught path at 0.30 rad/s without releasing anything.",
  return:
    "The empty arm will move back to load at 0.30 rad/s. Clear the full return path.",
  drop: "Open the gripper without a swing. Confirm the prop and the landing area.",
  throw:
    "One physical throw. Confirm grip and check the full swing, landing zone and backstop. The plan includes any base rotation.",
};
async function armAction(op) {
  if (op === "read") {
    await change("read");
    watchError = "";
    return;
  }
  if (["finish", "load"].includes(op)) {
    const ok = await modal(
      opLabel(op),
      `<p>With torque off, support the arm at the ${op === "finish" ? "end of the swing" : "position where the prop will be loaded"}. Keep it still while the app reads two samples.</p>`,
      "Save position",
    );
    if (ok) {
      await change("teach", { pose: op });
      toast("Measured " + op + " pose saved");
    }
    return;
  }
  const isShot = ["throw", "drop"].includes(op);
  const direct = ["enable", "disable", "unlock"].includes(op);
  if (isShot && (!camera.live || !camera.confirmed || camera.tool))
    throw new Error("Confirm the camera and target before reviewing a throw.");
  let preview;
  if (!direct) {
    running = "Compiling with RUA…";
    render();
    preview = (await change("preview", { op })).preview;
  }
  const confirm = modal(
    opLabel(op),
    `<p id="assigned"></p><p>${confirmations[op]}</p>
    ${preview ? '<small>RUA compiled · valid for 30 seconds · joints in degrees</small><pre id="commands"></pre>' : ""}
    <label class="check"><input type="checkbox" required>I verified the arm, cleared the area and have someone at the power cutoff.</label>
    <p>Closing the app does not stop an accepted job.</p>`,
    direct ? opLabel(op) : "Run once",
  );
  Q("assigned").textContent =
    desk.label + " · role " + desk.arm + " · " + desk.asset;
  if (preview)
    Q("commands").textContent = preview.job.steps
      .map(({ arms }, idx) => {
        const a = arms[desk.arm],
          angles = (q) =>
            q.map((v) => ((v * 180) / Math.PI).toFixed(1)).join("  ");
        return a.kind === "gripper"
          ? `Jaw opening → ${Math.round(a.gripper_opening * 100)}%`
          : `Step ${idx + 1} · cap ${a.max_joint_speed.toFixed(2)} rad/s\n` +
              (a.waypoints || [])
                .map(
                  (w) =>
                    `Via  ${angles(w.at.joints)}${w.gripper_opening != null ? " · open to " + Math.round(w.gripper_opening * 100) + "%" : ""}\n`,
                )
                .join("") +
              "End  " +
              angles(a.goal.joints);
      })
      .join("\n");
  if (!(await confirm)) return;
  if (direct) {
    enabling = op === "enable";
    running = "Checking RUA…";
    render();
    try {
      await change(op, { confirm: op });
      watchError = "";
    } finally {
      enabling = false;
    }
    return;
  }
  if (isShot) camera.begin();
  running = "Running " + op + "…";
  render();
  let pulse;
  if (isShot) {
    pulse = setInterval(async () => {
      try {
        const response = await request("frame", {
          ticket: preview.ticket,
          frame: camera.latest(),
        });
        if (!response.active) clearInterval(pulse);
      } catch {
        /* Any loss of the feed expires the preflight on the server. */
      }
    }, 125);
  }
  try {
    await change("execute", {
      ticket: preview.ticket,
      confirm: op,
      frame: isShot ? camera.latest() : null,
    });
  } finally {
    clearInterval(pulse);
  }
  if (isShot) {
    await pause(450);
    camera.finish();
  } else
    toast(
      op === "grip"
        ? "Check grip before releasing."
        : "RUA confirmed " + op + ".",
    );
}
for (const el of document.querySelectorAll("[data-op]"))
  el.onclick = () => task(() => armAction(el.dataset.op));
async function stop() {
  if (!isLive() || !(desk?.connected || enabling) || stopping) return;
  Q("modal").close("");
  stopping = true;
  Q("stop").disabled = true;
  Q("hardware-status").textContent = "Stop requested · Check the physical arm";
  try {
    const response = await request("stop");
    toast(
      response.sent
        ? "Stop confirmed. Torque can remain on."
        : "Enable canceled. Verify motor state in RUA.",
    );
  } catch {
    error(
      new Error(
        "STOP UNCONFIRMED. Use the local power cutoff and inspect RUA.",
      ),
    );
  } finally {
    stopping = false;
    try {
      await refresh();
    } catch {}
  }
}
Q("stop").onclick = Q("stop-dialog").onclick = stop;
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && isLive() && (desk?.connected || enabling)) {
    e.preventDefault();
    stop();
  }
  if (e.key === "Escape" && auto) {
    auto = false;
    render();
  }
});
Q("primary").onclick = () =>
  task(async () => {
    if (isLive() && !desk) return discover();
    if (!isSim()) {
      if (camera.capturing) {
        camera.finish();
        return;
      }
      if (!camera.stream) return camera.start();
      if (camera.tool) {
        camera.select(null);
        return;
      }
      if (!state.calibration) return markMat();
      if (!state.target) return camera.select("box");
      if (!camera.confirmed) {
        camera.confirmed = true;
        return;
      }
    }
    if (state.complete) {
      motion = null;
      return change("round");
    }
    if (isSim()) return practice();
    if (isLive()) return armAction(nextOp());
    camera.begin();
    await change("capture");
  });
async function score(outcome = null) {
  const proposal = outcome ? null : camera.proposal;
  await change("score", {
    trial: state.pending.id,
    point: proposal?.mm || null,
    source: proposal?.source || "visual",
    outcome,
  });
  camera.clear();
  await feedback();
}
Q("confirm").onclick = () => task(() => score());
Q("in").onclick = () => task(() => score("in"));
Q("out").onclick = () => task(() => score("out"));
Q("discard").onclick = () =>
  task(async () => {
    if (
      await modal(
        "Discard this attempt?",
        "<p>No score or correction will be added. Use this when the prop or camera failed.</p>",
        "Discard",
      )
    ) {
      await change("discard", { trial: state.pending.id });
      camera.clear();
    }
  });
window.addEventListener("beforeunload", (e) => {
  if (desk?.connected) {
    e.preventDefault();
    e.returnValue = true;
  }
});
window.addEventListener("pagehide", () => {
  camera.close(false);
  closeWrist();
});
new ResizeObserver(() => {
  if (state)
    chart(
      state.records.filter(
        (t) => t.round === state.round && t.plan.kind === "throw",
      ),
    );
}).observe(Q("graph"));
async function init() {
  try {
    busy = true;
    await refresh();
    try {
      scene = await createScene(Q("scene"), updateTarget);
    } catch (e) {
      error(
        new Error(
          "3D view unavailable. You can still use the controls and camera.",
        ),
      );
    }
    busy = false;
    if (desk?.connected) await chooseMode("live");
    render();
  } catch (e) {
    busy = false;
    error(e);
  }
}
init();
