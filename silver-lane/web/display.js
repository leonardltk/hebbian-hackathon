const paths = {
  cube: "M12 2 3 7v10l9 5 9-5V7z M3 7l9 5 9-5 M12 12v10 M7.5 4.5l9 5",
  camera:
    "M4 6h3l2-3h6l2 3h3q2 0 2 2v10q0 2-2 2H4q-2 0-2-2V8q0-2 2-2 M16 13a4 4 0 1 1-8 0 4 4 0 1 1 8 0",
  arm: "M3 21h12M5 21l1-4h6l1 4M8 17 5 8M10 17l-1-8M9 5l7-1 1 4-8 1M9 7a2.5 2.5 0 1 1-5 0 2.5 2.5 0 0 1 5 0 M17 6l2 4M17 15l-1-4 4-2 2 3",
  help: "M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0 M9 9a3 3 0 1 1 4.6 2.5Q12 12.3 12 14 M12 17h.01",
  sliders: "M3 6h7m4 0h7M3 12h12m4 0h2M3 18h2m4 0h12M10 4v4m5 2v4M6 16v4",
  reset: "M3 4v6h6 M3.6 9a9 9 0 1 1 0 6",
  export: "M12 3v12m-5-5 5 5 5-5M4 15v4q0 2 2 2h12q2 0 2-2v-4",
  target:
    "M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M12 1v5m0 12v5M1 12h5m12 0h5M14 12a2 2 0 1 1-4 0 2 2 0 1 1 4 0",
  drag: "M12 2v20M2 12h20M9 5l3-3 3 3M9 19l3 3 3-3M5 9l-3 3 3 3M19 9l3 3-3 3",
  replay: "M3 3v6h6 M4 8a9 9 0 1 1-1 7 M10 9l5 3-5 3z",
  skip: "m5 5 10 7-10 7z M19 5v14",
  stars:
    "M10 3c1.2 6.9 2.1 7.8 9 9-6.9 1.2-7.8 2.1-9 9-1.2-6.9-2.1-7.8-9-9 6.9-1.2 7.8-2.1 9-9zM19 2v5m-2.5-2.5h5",
  pulse: "M2 12h4l3-9 5 18 3-9h5",
  fast: "M3 5l9 7-9 7z M12 5l9 7-9 7z",
  next: "M9 5l7 7-7 7",
  back: "M15 5l-7 7 7 7",
  play: "M6 4l13 8-13 8z",
  pause: "M7 5v14M17 5v14",
  close: "M5 5 19 19M5 19 19 5",
  stop: "M5 5h14v14H5z",
  scan: "M9 3H3v6m12-6h6v6M3 15v6h6m6 0h6v-6M7 12h10",
  power: "M12 2v9m6-6a9 9 0 1 1-12 0",
  cloud: "M7 18a5 5 0 0 1-1-10 7 7 0 0 1 13 2 4 4 0 0 1 0 8Z",
  down: "M12 3v14m-6-6 6 6 6-6M5 21h14",
  check: "m4 12 5 5L20 6",
  go: "M4 19q6-25 16-12m0-5v6h-6M20 17h.01",
};
export const Q = (id) => document.getElementById(id);
export function icon(name) {
  return `<svg aria-hidden="true" viewBox="0 0 24 24" fill="${["play", "stop"].includes(name) ? "currentColor" : "none"}" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="${paths[name]}"/></svg>`;
}
export function icons() {
  document
    .querySelectorAll("[data-icon]")
    .forEach((el) => (el.innerHTML = icon(el.dataset.icon)));
}
export function label(el, name, txt) {
  el.replaceChildren();
  if (name) {
    const i = document.createElement("i");
    i.innerHTML = icon(name);
    el.append(i);
  }
  el.append(document.createTextNode(txt));
}
export const n2 = (x) => String(x).padStart(2, "0");
const mm = (x) => (x == null ? "—" : Math.round(x) + " mm");
const sign = (x, a, b) =>
  x == null
    ? "—"
    : Math.abs(x) < 0.5
      ? "Centred"
      : mm(Math.abs(x)) + " " + (x > 0 ? a : b);
const colour = (t) => (t.hit ? "#c4fa59" : "#ff9768");
const ns = "http://www.w3.org/2000/svg";
const svg = (parent, name, attrs = {}, text = null) => {
  const el = document.createElementNS(ns, name);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (text != null) el.textContent = text;
  parent.append(el);
  return el;
};
function scatter(rows, cupTarget=null) {
  const root = Q("scatter");
  root.replaceChildren();
  const latest = rows.at(-1);
  const width = cupTarget?.outside || latest?.target?.width || 54,
    depth = cupTarget?.outside || latest?.target?.depth || 58;
  let scale = Math.min(46 / depth, 40 / width);
  for (const t of rows)
    if (t.point)
      scale = Math.min(
        scale,
        57 / (Math.abs(t.dx) || 1),
        38 / (Math.abs(t.dy) || 1),
      );
  for (const path of ["M0 45H130", "M65 0V90"])
    svg(root, "path", {
      d: path,
      stroke: "#39414a",
      "stroke-dasharray": "3 3",
    });
  if(cupTarget){
    scale=Math.min(scale*1.62,78/cupTarget.outside);
    for(const t of rows) if(t.point) scale=Math.min(scale,57/(Math.abs(t.dx)||1),38/(Math.abs(t.dy)||1));
    if(latest?.section && latest.point){
      const {rx,ry,half}=latest.section;
      const bound=half+Math.max(rx,ry);
      scale=Math.min(scale,62/(Math.abs(latest.dx)+bound),42/(Math.abs(latest.dy)+bound));
    }
    svg(root,"circle",{cx:65,cy:45,r:cupTarget.outside*scale/2,fill:"#b9948a90"});
    svg(root,"circle",{cx:65,cy:45,r:cupTarget.inside*scale/2,fill:"#1d2920",stroke:"#e6dfca","stroke-width":1});
  }else svg(root, "rect", {
    x: 65 - (depth * scale) / 2,
    y: 45 - (width * scale) / 2,
    width: depth * scale,
    height: width * scale,
    fill: "#c4fa5910",
    stroke: rows.length ? "#a7ca68" : "#687458",
    "stroke-width": 1.15,
    rx: 2,
  });
  svg(root, "path", {
    d: "M59 45h12M65 39v12",
    stroke: "#a1b381",
    "stroke-width": 1.2,
  });
  for (const t of rows)
    if (t.point) {
      const x = 65 + t.dx * scale,
        y = 45 - t.dy * scale;
      // Section cut at the instant the centre would reach rim height.
      // SVG's screen Y runs downward, so undo the sign of the yaw.
      const cut = cupTarget && t===latest && t.section;
      if(cut){
        const {rx,ry,half,heading}=cut;
        const outline=svg(root,"rect",{
          "data-section":"pill",
          transform:`translate(${x} ${y}) rotate(${-heading*180/Math.PI})`,
          x:-rx*scale,y:-(half+ry)*scale,width:2*rx*scale,height:2*(half+ry)*scale,rx:rx*scale,ry:ry*scale,
          fill:colour(t),"fill-opacity":.30,stroke:colour(t),"stroke-width":1.15,
        });
        svg(outline,"title",{},"Projected pill section at rim height");
      }
      const circle = svg(root, "circle", {
        cx: x,
        cy: y,
        r: cut ? Math.min(2.7,cut.rx*scale*.58) : t === latest ? 4.2 : 2.8,
        fill: colour(t),
        opacity: t === latest ? 1 : 0.5,
        stroke: "#121519",
      });
      svg(circle, "title", {}, mm(t.error) + " from centre");
      if (t === latest && !cut)
        svg(root, "circle", {
          cx: x,
          cy: y,
          r: 7,
          fill: "none",
          stroke: colour(t),
          opacity: 0.6,
        });
    }
}

export function chart(rows,cup=false) {
  const root = Q("graph");
  root.replaceChildren();
  const w = root.clientWidth || 400,
    h = root.clientHeight || 95;
  const g = svg(root, "svg", {
    viewBox: `0 0 ${w} ${h}`,
    preserveAspectRatio: "none",
  });
  const max =
    Math.max(
      20,
      Math.ceil(Math.max(0, ...rows.map((r) => r.error || 0)) / 20) * 20,
    ) || 100;
  const maxY = rows.length ? max : 100;
  for (let j = 0; j < 3; j++) {
    const y = 7 + ((h - 30) * j) / 2;
    svg(g, "text", { x: 0, y: y + 3 }, Math.round(maxY * (1 - j / 2)));
    svg(g, "line", {
      x1: 30,
      y1: y,
      x2: w - 4,
      y2: y,
      stroke: "#393f46",
      "stroke-width": 0.8,
      "stroke-dasharray": j === 2 ? "1 0" : "3 3",
    });
  }
  let prev = null;
  for (let i = 0; i < 10; i++) {
    const x = 36 + ((w - 46) * i) / 9;
    svg(g, "text", { x, y: h - 3, "text-anchor": "middle" }, i + 1);
    const t = rows[i];
    if (t?.error == null) {
      prev = null;
      continue;
    }
    const y = 7 + (1 - t.error / maxY) * (h - 30);
    if (prev)
      svg(g, "line", {
        x1: prev.x,
        y1: prev.y,
        x2: x,
        y2: y,
        stroke: "#aab2ba",
        "stroke-width": 1.7,
      });
    prev = { x, y };
  }
  for (const [i, t] of rows.entries())
    if (t.error != null) {
      const point = svg(g, "circle", {
        cx: 36 + ((w - 46) * i) / 9,
        cy: 7 + (1 - t.error / maxY) * (h - 30),
        r: 4.5,
        stroke: "#191c20",
        "stroke-width": 1.5,
        fill: colour(t),
      });
      svg(
        point,
        "title",
        {},
        `${cup?"Attempt":"Throw"} ${i + 1} · ${t.error} mm${t.hit ? (cup?" · Entry":" · In") : ""}`,
      );
    }
  const valid = rows.filter((r) => r.error != null);
  Q("distance-label").textContent = valid.length
    ? `Best ${mm(Math.min(...valid.map((t) => t.error)))}`
    : "mm";
  if (!valid.length) {
    const note = document.createElement("div");
    note.className = "blank-note";
    note.textContent = cup ? (rows.length ? "No projected crossing" : "Waiting for a simulated attempt") : "Waiting for a measured throw";
    root.append(note);
  }
}

export function metrics(s, all) {
  const cup = s.mode==="cup";
  const round = s.records.filter((t) => t.round === s.round),
    throws = round.filter((t) => cup || t.plan.kind === "throw");
  Q("round").textContent = "Round " + n2(s.round);
  Q("hit-count").textContent = s.hits;
  Q("count-text").textContent =
    `${throws.length} ${cup?"attempt":"throw"}${throws.length === 1 ? "" : "s"}`;
  const marks = Q("score-strip");
  marks.replaceChildren();
  for (let i = 0; i < 10; i++) {
    const t = throws[i],
      li = document.createElement("li");
    li.className = t ? (t.hit ? "yes" : "no") : "";
    li.textContent = t ? (t.hit ? "✓" : "×") : i + 1;
    li.title = `${cup?"Attempt":"Throw"} ${i + 1} · ${t ? t.outcome || (t.hit ? "In" : "Miss") : "Waiting"}`;
    li.setAttribute("aria-label", li.title);
    marks.append(li);
  }
  chart(throws,cup);
  const last = round.at(-1),
    drop = last?.plan.kind === "drop";
  scatter(drop ? [last] : throws,cup?s.target:null);
  Q("result").textContent = !last
    ? "Waiting"
    : cup ? last.outcome : drop
      ? "Drop"
      : last.hit
        ? "In the box"
        : "Miss";
  Q("result").className =
    "tag " + (!last || drop ? "" : last.hit ? "good" : "warn");
  const t = Q("last-text");
  t.replaceChildren();
  if (last?.point) {
    for (const [el, msg] of [
      ["strong", mm(last.error)],
      ["span", sign(last.dx, "long", "short")],
      ["span", sign(last.dy, "left", "right")],
    ]) {
      const e = document.createElement(el);
      e.textContent = msg;
      t.append(e);
    }
  } else t.textContent = cup ? (last ? "Below rim" : "No crossing yet") : last ? "Visual score only" : "No landing yet";
  const log = Q("log");
  log.replaceChildren();
  const data = all ? s.records : round;
  Q("log-empty").hidden = !!data.length;
  Q("log-empty").textContent = cup ? "Run an attempt to see its first contact and projected error." : s.drops
    ? "Measurements will appear after your first drop."
    : "Ready for the first throw of this round.";
  Q("log-count").textContent = data.length || "";
  Q("all-records").textContent = all ? "This round" : "All rounds";
  Q("all-records").hidden = s.round <= 1;
  const index = {};
  for (const row of data) {
    const tr = document.createElement("tr"),
      p = row.plan,
      drop = p.kind === "drop",
      idx = row.round + "-" + p.kind;
    index[idx] = (index[idx] || 0) + 1;
    const cells = cup ? [
      (all ? "R"+row.round+" · " : "")+"Try "+n2(index[idx]),
      row.outcome,mm(row.error),sign(row.dx,"long","short"),sign(row.dy,"left","right"),
      p.exercise==="place"?"Place":"Toss",mm(row.target.inside),mm(row.target.height),row.contact,
    ] : [
      (all ? "R" + row.round + " · " : "") +
        (drop ? "Drop " : "Throw ") +
        n2(index[idx]),
      drop ? "Warm-up" : row.hit ? "In" : "Miss",
      mm(row.error),
      sign(row.dx, "long", "short"),
      sign(row.dy, "left", "right"),
      drop ? "—" : p.speed.toFixed(2) + " rad/s",
      drop ? "—" : p.release + "%",
      drop ? "—" : p.aim + "°",
      {
        simulation: "Simulation",
        tracking: "Webcam",
        manual: "Marked",
        visual: "Visual",
      }[row.source],
    ];
    for (const [i, v] of cells.entries()) {
      const td = document.createElement("td");
      td.textContent = v;
      if (i === 1 && !drop) td.className = row.hit ? "hit" : "miss";
      tr.append(td);
    }
    tr.title = cup ? row.summary :
      (row.coach?.model || "Local feedback") +
      " · " +
      p.note +
      (row.run ? " · RUA " + row.run : "");
    log.prepend(tr);
  }
}
