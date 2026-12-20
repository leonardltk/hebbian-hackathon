import { icons, Q } from "./display.js";
import { views, overhead, obstructed } from "./object-observations.js";
import { initTrace } from "./object-trace.js";
import {
  fields,
  measures,
  proportions,
  footprint,
  exportStudy,
} from "./object-model.js";
import { mount } from "./object-scene.js";

import { storageKey, readDimensions, appearance, hex, geometry } from "./object-profile.js";
icons();
const source=overhead[1];
let profile = appearance(source);
let active = views[0],
  values = {};
const cameraButtons = Array.from(document.querySelectorAll("[data-view]"));
function setView(mode) {
  for (const b of cameraButtons)
    b.setAttribute("aria-pressed", String(b.dataset.view === mode));
}
const scene = mount(Q("product"), setView);
for (const b of cameraButtons) b.onclick = () => scene.reset(b.dataset.view);
Q("reset-view").onclick = () => scene.reset("3d");

function note(name, colour, text) {
  const part = document.createElement("article");
  part.className = "panel";
  const swatch = document.createElement("span");
  swatch.className = "swatch";
  swatch.style.backgroundColor = colour;
  const div = document.createElement("div"),
    heading = document.createElement("h3"),
    p = document.createElement("p");
  heading.textContent = name;
  p.textContent = text;
  div.append(heading, p);
  part.append(swatch, div);
  Q("parts").append(part);
}
function notes() {
  Q("parts").replaceChildren();
  note(
    "Brown pill",
    profile.pill,
    views.some((v) => v.manual && v.prop)
      ? "The shape uses your marked axis and colour sample. Thickness still needs a physical measurement."
      : "The overhead view shows a dark red oval. The reference shape combines three clear frames. Thickness is unknown until measured.",
  );
  note(
    "Purple lid",
    profile.lid,
    "The pill sits inside a raised edge. Measure the recessed surface from the table, separately from the edge.",
  );
  note(
    "Burgundy cup",
    profile.cup,
    "The pale label distinguishes this cup in the saved view. The model uses the side outline for taper. Measure the inner opening to check fit.",
  );
}
notes();

function draw() {
  const canvas = Q("trace"),
    g = canvas.getContext("2d"),
    scale = Math.min(3, devicePixelRatio || 1);
  const w = canvas.clientWidth,
    h = canvas.clientHeight;
  if (!w || !h) return;
  canvas.width = w * scale;
  canvas.height = h * scale;
  g.scale(scale, scale);
  const [ox, oy, cw, ch] = active.crop || [0, 0, ...active.size];
  const s = Math.min((w - 12) / cw, (h - 12) / ch);
  const tx = w / 2 - (ox + cw / 2) * s,
    ty = h / 2 - (oy + ch / 2) * s;
  g.strokeStyle = "#273039";
  g.lineWidth = 0.7;
  for (let i = tx % 22; i < w; i += 22) {
    g.beginPath();
    g.moveTo(i, 0);
    g.lineTo(i, h);
    g.stroke();
  }
  for (let i = ty % 22; i < h; i += 22) {
    g.beginPath();
    g.moveTo(0, i);
    g.lineTo(w, i);
    g.stroke();
  }
  g.save();
  g.translate(tx, ty);
  g.scale(s, s);
  const [width, height] = active.size;
  g.beginPath();
  g.rect(0, 0, width, height);
  g.clip();
  g.lineWidth = 1 / s;
  g.strokeStyle = "#6a747d";
  g.strokeRect(0, 0, width, height);
  function edges(samples) {
    g.fillStyle = "#c4fa59";
    for (const [x, y] of samples) {
      g.beginPath();
      g.arc(x, y, 1.5 / s, 0, 2 * Math.PI);
      g.fill();
    }
  }
  function trace(data, shade) {
    const [x, y, a, b, angle] = data.ellipse;
    g.beginPath();
    g.ellipse(x, y, a / 2, b / 2, (angle * Math.PI) / 180, 0, 2 * Math.PI);
    g.fillStyle = shade;
    g.fill();
    g.setLineDash([4 / s, 3 / s]);
    g.strokeStyle = "#c599f3";
    g.lineWidth = 1.35 / s;
    g.stroke();
    g.setLineDash([]);
    g.strokeStyle = "#e4d8ff";
    g.lineWidth = 1 / s;
    g.beginPath();
    g.moveTo(x - 5 / s, y);
    g.lineTo(x + 5 / s, y);
    g.moveTo(x, y + 5 / s);
    g.lineTo(x, y - 5 / s);
    g.stroke();
    edges(data.samples);
  }
  function poly(points, shade) {
    g.fillStyle = shade;
    g.beginPath();
    for (const [x, y] of points) g.lineTo(x, y);
    g.fill();
  }
  if (active.partial) {
    const { edge, ridges, patch, shadow, crossSection } = active.partial;
    const region = (points) => [...points, [width, 0]];
    poly(region(edge), "#764374");
    poly(region(ridges[0]), "#4b244b");
    poly(region(ridges[1]), "#885785");
    poly(patch, "#49242d");
    poly(shadow, "#16101c88");
    edges(edge);
    edges(patch);
    const { x, ys } = crossSection;
    g.beginPath();
    g.moveTo(x, ys[0]);
    g.lineTo(x, ys.at(-1));
    g.lineWidth = 1 / s;
    g.strokeStyle = "#e4d8ff";
    g.stroke();
    edges(ys.map((y) => [x, y]));
  }
  if (active.fragment) poly(active.fragment, "#793962");
  if (active.exterior) poly(active.exterior, profile.cup);
  if (active.labelBand) poly(active.labelBand, "#d7c8be");
  if (active.rim) trace(active.rim, active.exterior ? "#47403b" : "#f6ddbb13");
  if (active.foot) trace(active.foot, "#f5d4bb0c");
  if (active.lid) trace(active.lid, hex(active.lid.rgb) + "88");
  if (active.prop) trace(active.prop, hex(active.prop.rgb) + "ff");
  if (active.cable) {
    g.beginPath();
    for (const [x, y] of active.cable) g.lineTo(x, y);
    g.lineWidth = 12;
    g.strokeStyle = "#0c0d16aa";
    g.stroke();
    g.lineWidth = 1 / s;
    g.strokeStyle = "#b9becc";
    g.stroke();
  }
  if (active.outline) {
    g.beginPath();
    for (const [x, y] of active.outline) g.lineTo(x, y);
    g.fillStyle = profile.cup;
    g.fill();
    g.setLineDash([4 / s, 3 / s]);
    g.strokeStyle = "#c599f3";
    g.lineWidth = 1.5 / s;
    g.stroke();
    g.setLineDash([]);
    g.strokeStyle = "#fff3e4";
    g.lineWidth = 3.3;
    for (const [i, j] of [
      [0, 1],
      [2, 3],
    ]) {
      g.beginPath();
      g.moveTo(...active.outline[i]);
      g.lineTo(...active.outline[j]);
      g.stroke();
    }
    edges(active.points);
  }
  g.restore();
}
const frameIndex = { earlier: 1, later: obstructed.length - 1 };
function activate(tab) {
  // Each set has its own observations. Restrict a close-up to its own
  // features so it cannot silently combine objects from different times.
  const group = tab.hiddenPill ? "later" : "earlier";
  const groupFrames = group === "later" ? obstructed : overhead;
  const picker = Q("frames");
  picker.hidden = tab.camera !== "usb";
  const view = { ...tab };
  if (!picker.hidden) {
    const idx = frameIndex[group];
    const selected = groupFrames[idx];
    for (const key of ["size", "savedAt", "lid", "prop", "rim","foot"])
      if (key in tab) view[key] = selected[key];
    if (picker.childElementCount !== groupFrames.length) {
      picker.replaceChildren(
        ...groupFrames.map((_, i) => {
          const el = document.createElement("button");
          el.textContent = i + 1;
          return el;
        }),
      );
    }
    [...picker.children].forEach((button, i) => {
      const time = groupFrames[i].savedAt.slice(11, 19);
      button.title = time;
      button.setAttribute("aria-label", "Frame " + (i + 1) + " at " + time);
      button.setAttribute("aria-pressed", String(i === idx));
      button.onclick = () => {
        frameIndex[group] = i;
        activate(tab);
      };
    });
  }
  active = view;
  for (const [i, b] of [...Q("views").children].entries())
    b.setAttribute("aria-pressed", String(views[i] === tab));
  const { rim, lid, prop, size, title: h } = view;
  Q("obs-title").textContent = view.label || h;
  Q("img-size").textContent = size.join(" × ") + " px";
  Q("support").textContent = view.partial
    ? "Cropped"
    : view.manual
      ? "Your marks"
      : prop
        ? "Overhead USB"
        : rim
          ? `${rim.sectors} / ${rim.total} sectors`
          : "Side view";
  Q("summary").textContent = view.text;
  Q("trace-type").textContent =
    (view.savedAt ? view.savedAt.slice(11, 19) + " · " : "") +
    (view.partial || view.outline || view.manual
      ? "Manual landmarks"
      : view.camera === "usb"
        ? "USB · pixel outlines"
        : "Wrist · pixel outlines");
  const span = (part) =>
    part.ellipse
      .slice(2, 4)
      .map((x) => x.toFixed(1))
      .join(" × ") + " px";
  const details = [];
  Q("trace").setAttribute("aria-label", view.label + " · " + view.text);
  document.querySelector(".key .samples").textContent =
    view.partial || view.outline || view.manual
      ? "Marked points"
      : "Observed edge";
  document.querySelector(".key .fit").hidden = !!view.partial;
  if (view.partial) {
    const { x, ys } = view.partial.crossSection;
    details.push(
      "Ridge samples at x = " + x + " px",
      "y = " + ys.join(", ") + " px",
      "Pill centre · unobserved",
    );
  }
  if (view.hiddenPill) details.push("Pill · unobserved");
  const center = (item) =>
    "(" + item.ellipse.slice(0, 2).map(Math.round).join(", ") + ")";
  if (prop)
    details.push(
      `Pill ${center(prop)} · ${span(prop)} · ${Math.round(prop.ellipse[4])}°`,
    );
  if (lid) details.push("Lid " + center(lid) + " · " + span(lid));
  if (view.foot && !lid) details.push("Lower edge · approx. centre "+center(view.foot));
  if (rim)
    details.push(
      "Lip " +
        center(rim) +
        " · " +
        span(rim) +
        (rim.gap !== undefined && !prop ? " · " + rim.gap + "° gap" : ""),
    );
  if (view.hsv) details.push(`7 × 7 px patch  ·  HSV ${view.hsv.join(" / ")}`);
  const local = proportions(view);
  if (local && !rim)
    details.push(
      "Approx. " +
        Math.round(100 * local.length) +
        "% × " +
        Math.round(100 * local.width) +
        "% of lid diameter",
    );
  Q("counts").textContent = details.join("\n");
  draw();
}
function renderViews() {
  Q("views").replaceChildren();
  for (const item of views) {
    const button = document.createElement("button");
    button.textContent = item.title;
    button.onclick = () => activate(item);
    Q("views").append(button);
  }
}
renderViews();
initTrace((view) => {
  const i = views.findIndex((v) => v.manual);
  if (i >= 0) views.splice(i, 1);
  views.push(view);
  profile = appearance(view.lid && view.prop ? view : source);
  if (view.prop && !view.lid) {
    const [, , l, w, a] = view.prop.ellipse;
    Object.assign(profile, {
      aspect: l / w,
      turn: (-a * Math.PI) / 180,
      pill: hex(view.prop.rgb),
    });
  }
  if (view.lid) profile.lid = hex(view.lid.rgb);
  notes();
  renderViews();
  activate(view);
  scene.update(geometry(values, profile), profile);
});
new ResizeObserver(draw).observe(Q("trace"));
activate(active);

const mm = (n) => (n === null ? "—" : Number(n.toFixed(2)) + " mm");
function commit(next) {
  const stats = measures(next);
  scene.update(geometry(next, profile), profile);
  values = next;
  const count = Object.keys(values).length;
  Q("scale").textContent =
    count === fields.length
      ? "Entered dimensions"
      : count
        ? "Mixed scale"
        : "Illustrative scale";
  Q("problem").hidden = true;
  Q("offset").textContent =
    stats.radial === null
      ? "Unmeasured"
      : stats.radial <= 0
        ? "No margin"
        : mm(stats.radial);
  Q("offset").classList.toggle(
    "warning",
    stats.radial !== null && stats.radial <= 0,
  );
  Q("fit-info").textContent =
    stats.radial === null
      ? "Enter pill length and inner opening to see the ideal radial margin."
      : stats.radial <= 0
        ? "The model has no room to spare for a horizontal pill at the centre of the opening."
        : "Ideal centre offset for any in-plane angle. This excludes motion, bounce and measurement error.";
  Q("bounds").hidden = stats.allAngles === null && stats.lidGap === null;
  for (const field of ["top", "lip", "rise", "allAngles", "recess", "lidGap"]) {
    Q(field).textContent = mm(stats[field]);
    Q(field).classList.toggle(
      "warning",
      stats[field] !== null &&
        stats[field] <= 0 &&
        ["allAngles", "lidGap"].includes(field),
    );
  }
  Q("export").disabled = false;
  try {
    localStorage.setItem(storageKey, JSON.stringify(values));
    Q("saved").textContent =
      `${count} of ${fields.length} dimensions entered · Saved in this browser`;
  } catch {
    Q("saved").textContent = "This tab only · Storage unavailable";
  }
}
function edit() {
  const next = {};
  try {
    for (const [k, label] of fields) {
      const i = Q("measure-" + k);
      if (i.validity.badInput)
        throw new Error("Check the value for " + label.toLowerCase() + ".");
      if (i.value !== "") next[k] = i.valueAsNumber;
    }
    commit(next);
  } catch (e) {
    Q("problem").textContent =
      e.message + " The model still shows the last valid dimensions.";
    Q("problem").hidden = false;
    Q("export").disabled = true;
  }
}
values=readDimensions();
for (const [k, label, min, max] of fields) {
  const tag = document.createElement("label");
  tag.textContent = label;
  const input = document.createElement("input");
  Object.assign(input, {
    id: "measure-" + k,
    type: "number",
    step: "any",
    inputMode: "decimal",
    min,
    max,
    placeholder: "Unknown",
    value: values[k] ?? "",
  });
  tag.append(input);
  Q("fields").append(tag);
  input.oninput = edit;
}
Q("reset").onclick = () => {
  for (const [k] of fields) Q("measure-" + k).value = "";
  commit({});
};
Q("export").onclick = () => {
  const file = new Blob(
    [
      JSON.stringify(
        {
          ...exportStudy(values, views),
          imageConvention: {
            origin: "Top left. Right is positive x and down is positive y.",
            ellipse:
              "[centre x, centre y, full major diameter, full minor diameter, clockwise degrees]",
            axes: "Image pixels only. No transform between camera views.",
            time: "Saved file time with UTC offset. Matching timestamps do not imply frame synchronisation.",
          },
          overhead: overhead.map((frame) => ({ ...frame, units: "px" })),
          obstructed: obstructed.map((frame) => ({ ...frame, units: "px" })),
          footprint: {
            units: "fraction of lid diameter",
            angleUnits: "radians from the image x axis, clockwise",
            assumption:
              "Circular lid in local affine projection. Ignores pill height.",
            median: footprint(overhead),
            traced: proportions(views.find((v) => v.manual) || {}),
            frames: overhead.map(proportions),
          },
        },
        null,
        2,
      ),
    ],
    { type: "application/json" },
  );
  const link = document.createElement("a");
  link.href = URL.createObjectURL(file);
  link.download = "pill-and-cup.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 2000);
};
commit(values);
