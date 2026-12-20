import { createScene } from "./scene.js";

const $ = (id) => document.getElementById(id);
const presets = [...document.querySelectorAll("#positions button")];
const far = [270, 230];
let scene,
  model,
  round,
  shots = [],
  index = 0,
  playing = false,
  elapsed = 0,
  last = 0,
  pending = 0;
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
const controls = ["play", "prev", "next", "rate", "scrub", "mode", "run"];
const buttons = Array.from({ length: 10 }, (_, i) => {
  const b = document.createElement("button");
  b.textContent = i + 1;
  b.onclick = () => seek(i, true);
  $("attempts").append(b);
  return b;
});

async function load(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error("Simulation failed. Reset to retry.");
  return res.json();
}
function busy(on) {
  controls.forEach((id) => ($(id).disabled = on));
  buttons.forEach((b) => (b.disabled = on));
  $("loading").hidden = !on;
}
function fail(error) {
  console.error(error);
  $("loading").hidden = false;
  $("loading").textContent =
    "Cannot load the simulator. Check the local server and WebGL, then reset.";
}
function play(value) {
  playing = value;
  last = performance.now();
  $("play").setAttribute("aria-label", playing ? "Pause" : "Play");
  $("playIcon").setAttribute(
    "d",
    playing ? "M5 4h5v16H5zM14 4h5v16h-5z" : "M6 3v18l15-9Z",
  );
}
function seek(i, start) {
  if (!shots.length) return;
  index = i;
  elapsed = 0;
  play(start);
  draw();
}
function mode(start) {
  shots = round[$("mode").value];
  for (const shot of shots) {
    if (typeof shot.frames === "string") {
      const bytes = Uint8Array.from(atob(shot.frames), (c) => c.charCodeAt(0));
      shot.frames = new Float32Array(bytes.buffer);
      shot.count = shot.frames.length / (model.prop * 7);
      shot.duration = (shot.count - 1) / 100;
    }
  }
  seek(0, start);
}
async function move(x, y, start = true) {
  const version = ++pending;
  play(false);
  busy(true);
  $("loading").textContent = "Simulating ten throws and comparisons…";
  $("hits").textContent = "0";
  $("insight").textContent = "Calculating all four comparisons.";
  buttons.forEach((b) => {
    b.className = "";
  });
  $("coordinates").textContent = "X " + x + " mm   ·   Y " + y + " mm";
  $("offset").textContent =
    Math.round(Math.hypot(x - 360, y + 40)) + " mm from practice";
  presets.forEach((b) =>
    b.setAttribute("aria-pressed", +b.dataset.x === x && +b.dataset.y === y),
  );
  scene.setTarget(x / 1000, y / 1000);
  try {
    const result = await load("/round?x=" + x + "&y=" + y);
    if (version !== pending) return;
    round = result;
    $("practice").textContent =
      "Each round starts from the same ten practice throws (" +
      round.practice +
      " hits). The four modes use matching speed and jaw-delay variations. Select a different mode to replay the comparison.";
    busy(false);
    mode(start);
  } catch (err) {
    if (version === pending) fail(err);
  }
}
const ms = (t) => Math.round(t * 1000) + " ms";
function draw() {
  const shot = shots[index];
  const frame = Math.min(shot.count - 1, Math.round(elapsed * 100));
  const width = model.prop * 7;
  const trail = [];
  for (let i = Math.ceil(shot.release * 100); i <= frame; i++) {
    const start = (i + 1) * width - 7;
    const point = shot.frames.slice(start, start + 3);
    trail.push([...point]);
    if (point[2] < model.height) break;
  }
  scene.show(shot.frames.subarray(frame * width, (frame + 1) * width), trail);
  const finished = elapsed >= shot.duration;
  const n = index + Number(finished);
  const hits = shots.slice(0, n).filter((s) => s.hit).length;
  const fixed = round.fixed.slice(0, n).filter((s) => s.hit).length;
  $("hits").textContent = hits;
  $("number").textContent = "Throw " + (index + 1) + " of 10";
  const phase = $("phase");
  const released = elapsed >= shot.release;
  const atRim =
    released &&
    shot.frames[(frame + 1) * width - 5] <=
      model.height + model.propRadius + model.halfLength;
  phase.textContent = finished
    ? shot.hit
      ? "Hit"
      : "Miss"
    : atRim
      ? "Settling"
      : released
        ? "In flight"
        : elapsed >= shot.opening
          ? "Opening"
          : "Swing";
  phase.dataset.hit = finished ? String(shot.hit) : "";
  $("time").textContent = Math.min(elapsed, shot.duration).toFixed(2) + " s";
  $("scrub").value = Math.round(1000 * Math.min(elapsed / shot.duration, 1));
  $("speed").textContent = shot.speed.toFixed(2) + " rad/s";
  $("opening").textContent = ms(shot.opening);
  $("release").textContent = released ? ms(shot.release) : "—";
  $("miss").textContent = atRim
    ? Math.round(
        1000 *
          Math.hypot(
            shot.crossing[0] - round.target[0],
            shot.crossing[1] - round.target[1],
          ),
      ) + " mm"
    : "—";
  $("prev").disabled = index === 0;
  $("next").disabled = index === 9;
  buttons.forEach((b, i) => {
    const result = i < n ? (shots[i].hit ? "in" : "out") : "";
    b.className = result + (i === index ? " current" : "");
    b.setAttribute(
      "aria-label",
      "Throw " + (i + 1) + (result ? ", " + result : ""),
    );
    b.setAttribute("aria-current", i === index ? "step" : "false");
  });
  const first = shots.slice(0, n).findIndex((s) => s.hit);
  const comparison =
    $("mode").value === "fixed"
      ? "Both settings stay at their practice values."
      : "Fixed settings scored " + fixed + " of " + n + ".";
  const text =
    n === 0
      ? "Starting with the settings learned in 10 practice throws."
      : (first < 0
          ? "No hits yet. "
          : "First hit on throw " + (first + 1) + ". ") + comparison;
  if ($("insight").textContent !== text) $("insight").textContent = text;
}
function animate(now) {
  if (playing && shots.length) {
    const shot = shots[index];
    elapsed +=
      Math.max(0, Math.min(0.1, (now - last) / 1000)) * Number($("rate").value);
    if (elapsed >= shot.duration + 0.42) {
      if (index === 9) play(false);
      else {
        index++;
        elapsed = 0;
      }
    }
    draw();
  }
  last = now;
  requestAnimationFrame(animate);
}
function view(top) {
  scene.view(top);
  $("angle").setAttribute("aria-pressed", !top);
  $("top").setAttribute("aria-pressed", top);
}
async function init() {
  busy(true);
  $("reset").onclick = () => location.reload();
  model = await load("/scene");
  scene = createScene($("world"), model, (x, y) =>
    move(Math.round(x * 1000), Math.round(y * 1000)),
  );
  $("angle").onclick = () => view(false);
  $("top").onclick = () => view(true);
  $("reset").onclick = () => {
    $("rate").value = 1;
    $("mode").value = "learn";
    view(false);
    move(...far);
  };
  presets.forEach((b) => (b.onclick = () => move(+b.dataset.x, +b.dataset.y)));
  $("mode").onchange = () => mode(true);
  $("play").onclick = () => {
    if (!playing && index === 9 && elapsed >= shots[9].duration) seek(0, true);
    else play(!playing);
  };
  $("prev").onclick = () => seek(Math.max(0, index - 1), playing);
  $("next").onclick = () => seek(Math.min(9, index + 1), playing);
  $("run").onclick = () => seek(0, true);
  $("scrub").oninput = () => {
    play(false);
    elapsed = (shots[index].duration * Number($("scrub").value)) / 1000;
    draw();
  };
  window.addEventListener("keydown", (e) => {
    if (e.code === "Space" && e.target === document.body) {
      e.preventDefault();
      $("play").click();
    }
  });
  requestAnimationFrame(animate);
  await move(...far, !reduced);
}
init().catch(fail);
