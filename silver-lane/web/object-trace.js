// Fit an image ellipse from the two ends of the major axis and a side point.
// Never infer physical units or table coordinates from a photo alone.
export function outline(pts, size) {
  if (
    pts.length !== 3 ||
    pts.some((p) => p.length !== 2 || !p.every(Number.isFinite))
  )
    throw new Error("Select three points.");
  const [[x0, y0], [x1, y1], [u, v]] = pts;
  const a = Math.hypot(x1 - x0, y1 - y0) / 2;
  if (a < 3) throw new Error("Choose two distinct ends of the long axis.");
  const cx = (x0 + x1) / 2,
    cy = (y0 + y1) / 2;
  const c = (x1 - x0) / (2 * a),
    s = (y1 - y0) / (2 * a);
  const along = Math.abs(c * (u - cx) + s * (v - cy)) / a;
  if (along > 0.68)
    throw new Error("Choose a side point closer to the middle.");
  const b =
    Math.abs(-s * (u - cx) + c * (v - cy)) / Math.sqrt(1 - along * along);
  if (b < 1.5 || b > a * 1.05)
    throw new Error("Check the side point and start with the longest axis.");
  const dx = Math.hypot(a * c, b * s),
    dy = Math.hypot(a * s, b * c);
  if (cx - dx < 0 || cy - dy < 0 || cx + dx >= size[0] || cy + dy >= size[1])
    throw new Error(
      "The outline is cropped. Use a complete view of this object.",
    );
  const angle = ((Math.atan2(s, c) * 180) / Math.PI + 180) % 180;
  return {
    ellipse: [cx, cy, a * 2, Math.min(a, b) * 2, angle].map(
      (n) => +n.toFixed(2),
    ),
    samples: pts.map((pair) => pair.map((x) => +x.toFixed(2))),
    status: "manual",
  };
}

function sample(bitmap, marked, key) {
  const [cx, cy, w, h, angle] = marked.ellipse,
    rad = (angle * Math.PI) / 180;
  const rgb = [[], [], []],
    frac = key === "prop" ? 0.23 : 0.68;
  const src = document.createElement("canvas");
  src.width = src.height = 1;
  const ctx = src.getContext("2d", { willReadFrequently: true });
  for (let j = 0; j < 28; j++) {
    const x = ((frac * w) / 2) * Math.cos((j * Math.PI) / 14),
      y = ((frac * h) / 2) * Math.sin((j * Math.PI) / 14);
    const u = Math.floor(cx + x * Math.cos(rad) - y * Math.sin(rad)),
      v = Math.floor(cy + x * Math.sin(rad) + y * Math.cos(rad));
    ctx.drawImage(bitmap, u, v, 1, 1, 0, 0, 1, 1);
    const pixel = ctx.getImageData(0, 0, 1, 1).data;
    for (let i = 0; i < 3; i++) rgb[i].push(pixel[i]);
  }
  return rgb.map((samples) => samples.sort((a, b) => a - b)[14]);
}

function contains(outer, inner) {
  const [x, y, w, h, a] = outer.ellipse;
  const t = (a * Math.PI) / 180;
  const [X, Y, W, H, A] = inner.ellipse;
  for (let i = 0; i < 72; i++) {
    const u = (Math.cos((i * Math.PI) / 36) * W) / 2,
      v = (Math.sin((i * Math.PI) / 36) * H) / 2;
    const du =
      X +
      u * Math.cos((A * Math.PI) / 180) -
      v * Math.sin((A * Math.PI) / 180) -
      x;
    const dv =
      Y +
      u * Math.sin((A * Math.PI) / 180) +
      v * Math.cos((A * Math.PI) / 180) -
      y;
    if (
      Math.hypot(
        ((du * Math.cos(t) + dv * Math.sin(t)) * 2) / w,
        ((dv * Math.cos(t) - du * Math.sin(t)) * 2) / h,
      ) >= 1
    )
      return false;
  }
  return true;
}

export function initTrace(add) {
  const q = (id) => document.getElementById(id),
    file = q("still-file"),
    dlg = q("editor"),
    help = q("trace-help");
  const canvas = q("photo-canvas"),
    g = canvas.getContext("2d");
  const objects = [...document.querySelectorAll("[data-object]")];
  const palette = { prop: "#feae72", lid: "#dbb0ff", rim: "#c4fa59" };
  const names = { prop: "pill", lid: "lid", rim: "cup lip" };
  let bitmap,
    points,
    key = "prop",
    scale = 1;
  const size = () => [bitmap.width, bitmap.height];
  const submit = q("add-observation");
  function hint(msg, error = false) {
    help.textContent = msg;
    help.classList.toggle("invalid", error);
  }
  function render(message) {
    for (const b of objects)
      b.setAttribute("aria-pressed", String(b.dataset.object === key));
    const n = points[key].length;
    q("undo").disabled = !n;
    const counts = Object.values(points).map((arr) => arr.length);
    submit.disabled = !counts.includes(3) || counts.some((v) => v > 0 && v < 3);
    if (message) hint(message, true);
    else if (n === 3) {
      const [, , w, h] = outline(points[key], size()).ellipse;
      hint(
        `${w.toFixed(1)} × ${h.toFixed(1)} pixels. Trace another object from this photo or use this outline.`,
      );
    } else
      hint(
        [
          `Mark one end of the longest visible diameter of the ${names[key]}. Only trace a complete outline.`,
          "Mark the opposite end of that diameter.",
          "Mark the outside edge halfway along the side.",
        ][n],
      );
    g.setTransform(scale, 0, 0, scale, 0, 0);
    g.drawImage(bitmap, 0, 0);
    const unit = bitmap.width / Math.max(1, canvas.clientWidth);
    for (const [k, pts] of Object.entries(points)) {
      g.strokeStyle = g.fillStyle = palette[k];
      g.lineWidth = 1.7 * unit;
      if (pts.length === 3) {
        const [x, y, w, h, a] = outline(pts, size()).ellipse;
        g.beginPath();
        g.ellipse(x, y, w / 2, h / 2, (a * Math.PI) / 180, 0, Math.PI * 2);
        g.stroke();
      }
      if (pts.length > 1) {
        g.beginPath();
        g.moveTo(...pts[0]);
        g.lineTo(...pts[1]);
        g.stroke();
      }
      for (const xy of pts) {
        g.beginPath();
        g.arc(...xy, 3 * unit, 0, Math.PI * 2);
        g.fill();
      }
    }
  }
  q("photo").onclick = () => file.click();
  file.onchange = async () => {
    const photo = file.files[0];
    file.value = "";
    if (!photo) return;
    try {
      if (
        !["image/jpeg", "image/webp", "image/png"].includes(photo.type) ||
        photo.size > 16000000
      )
        throw new Error();
      bitmap = await createImageBitmap(photo);
      if (
        bitmap.width * bitmap.height > 24000000 ||
        Math.min(bitmap.width, bitmap.height) < 32
      )
        throw new Error();
    } catch {
      bitmap?.close();
      bitmap = null;
      hint(
        "Choose a PNG, JPG or WebP between 32 pixels per side and 24 megapixels, up to 16 MB.",
        true,
      );
      canvas.hidden = submit.hidden = q("pick-tools").hidden = true;
      dlg.showModal();
      return;
    }
    canvas.hidden = submit.hidden = q("pick-tools").hidden = false;
    key = "prop";
    points = { prop: [], lid: [], rim: [] };
    scale = Math.min(3, 2200 / Math.max(...size()));
    canvas.width = Math.round(bitmap.width * scale);
    canvas.height = Math.round(bitmap.height * scale);
    dlg.showModal();
    render();
  };
  for (const b of objects)
    b.onclick = () => {
      key = b.dataset.object;
      render();
    };
  canvas.onclick = (e) => {
    const bounds = canvas.getBoundingClientRect(),
      pts = points[key];
    if (pts.length === 3)
      return hint("Undo a point to adjust this outline.", true);
    pts.push([
      ((e.clientX - bounds.left) / bounds.width) * bitmap.width,
      ((e.clientY - bounds.top) / bounds.height) * bitmap.height,
    ]);
    if (pts.length === 3)
      try {
        outline(pts, size());
      } catch (error) {
        pts.pop();
        return render(error.message);
      }
    render();
  };
  q("undo").onclick = () => {
    points[key].pop();
    render();
  };
  q("close-editor").onclick = () => dlg.close();
  dlg.onclose = () => {
    bitmap?.close();
    bitmap = null;
    points = null;
    canvas.width = canvas.height = 1;
    file.value = "";
  };
  submit.onclick = () => {
    const view = {
      size: size(),
      title: "Your still",
      label: "Manual trace",
      manual: true,
      text: "Three marks per outline in one local photo. The original image has been released. Values are in image pixels.",
    };
    for (const [k, pts] of Object.entries(points)) {
      if (!pts.length) continue;
      const data = outline(pts, size());
      if (k !== "rim") data.rgb = sample(bitmap, data, k);
      view[k] = data;
    }
    if (view.prop && view.lid && !contains(view.lid, view.prop))
      return hint(
        "The pill crosses the lid outline. Recheck both shapes.",
        true,
      );
    dlg.close();
    add(view);
  };
}
