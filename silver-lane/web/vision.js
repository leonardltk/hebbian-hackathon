// Clicks and detections use normalized image coordinates, independent of CSS size.
export function homography(from, to) {
  // Eight equations from the four corners. The final homogeneous coefficient is 1.
  const m = from.flatMap(([x, y], i) => {
    const [u, v] = to[i];
    return [
      [x, y, 1, 0, 0, 0, -x * u, -y * u, u],
      [0, 0, 0, x, y, 1, -x * v, -y * v, v],
    ];
  });
  for (let i = 0; i < 8; i++) {
    let j = i;
    for (let k = i + 1; k < 8; k++)
      if (Math.abs(m[k][i]) > Math.abs(m[j][i])) j = k;
    [m[i], m[j]] = [m[j], m[i]];
    const d = m[i][i];
    if (Math.abs(d) < 1e-10)
      throw new Error(
        "Degenerate corner selection. Mark the four mat corners again.",
      );
    m[i] = m[i].map((x) => x / d);
    for (let k = 0; k < 8; k++)
      if (k !== i) m[k] = m[k].map((x, j) => x - m[k][i] * m[i][j]);
  }
  const h = m.map((row) => row[8]);
  return ([x, y]) => {
    const w = h[6] * x + h[7] * y + 1;
    return [(h[0] * x + h[1] * y + h[2]) / w, (h[3] * x + h[4] * y + h[5]) / w];
  };
}
export function plane({ corners, length, width }) {
  // Walk the mat from the thrower's near left, along +x, then around.
  const world = [
    [0, width / 2],
    [length, width / 2],
    [length, -width / 2],
    [0, -width / 2],
  ];
  const mm = homography(corners, world);
  return {
    mm,
    uv: homography(world, corners),
    inside(p) {
      const [x, y] = mm(p);
      return x >= 0 && x <= length && Math.abs(y) <= width / 2;
    },
  };
}
export function targetCorners(t) {
  return [
    [-1, 1],
    [1, 1],
    [1, -1],
    [-1, -1],
  ].map(([dx, dy]) => [t.x + (dx * t.depth) / 2, t.y + (dy * t.width) / 2]);
}

export function sampleColour(img, [x, y]) {
  const { width: w, height: h, data } = img;
  const channels = [[], [], []];
  for (let j = Math.floor(y * h) - 2; j <= Math.floor(y * h) + 2; j++)
    for (let i = Math.floor(x * w) - 2; i <= Math.floor(x * w) + 2; i++) {
      if (i < 0 || i >= w || j < 0 || j >= h) continue;
      for (let k = 0; k < 3; k++) channels[k].push(data[(j * w + i) * 4 + k]);
    }
  // Reject a few bright highlights or background pixels at the rim.
  return channels.map((v) => v.sort((a, b) => a - b)[Math.floor(v.length / 2)]);
}

// Background difference suppresses pre-existing capsules, box markings and lights.
// Connected components reject large occluders. Only the operator can accept a point.
export class Tracker {
  constructor(background, mat, colour, expectedArea = null) {
    this.ref = background;
    this.colour = colour;
    this.mat = mat;
    this.expectedArea = expectedArea;
    const n = background.width * background.height;
    this.mask = new Uint8Array(n);
    this.queue = new Int32Array(n);
    this.track = [];
  }
  read(img, t, seed = null) {
    const { width: w, height: h, data: d } = img,
      ref = this.ref.data,
      mask = this.mask,
      queue = this.queue;
    if (w !== this.ref.width || h !== this.ref.height) return null;
    const [r, g, b] = this.colour;
    const brightness = (r + g + b) / 3;
    const chroma = Math.max(r, g, b) - Math.min(r, g, b);
    for (let i = 0, k = 0; i < mask.length; i++, k += 4) {
      const R = d[k],
        G = d[k + 1],
        B = d[k + 2];
      const diff =
        Math.abs(ref[k] - R) +
        Math.abs(ref[k + 1] - G) +
        Math.abs(ref[k + 2] - B);
      mask[i] = 0;
      if (!seed && diff < 66) continue;
      const v = (R + G + B) / 3;
      if (Math.abs(v - brightness) > 85) continue;
      // Separate illumination shifts from hue. Neutral props need brightness too.
      const shift = v - brightness;
      const error =
        (R - r - shift) ** 2 + (G - g - shift) ** 2 + (B - b - shift) ** 2;
      if (
        chroma < 34
          ? error < 1500 && Math.abs(shift) < 40
          : error < 5100 && Math.max(R, G, B) - Math.min(R, G, B) > chroma * 0.4
      )
        mask[i] = 1;
    }
    const blobs = [];
    for (let i = 0; i < mask.length; i++) {
      if (!mask[i]) continue;
      let tail = 1,
        n = 0,
        xsum = 0,
        ysum = 0,
        minx = w,
        miny = h,
        maxx = 0,
        maxy = 0;
      mask[i] = 0;
      queue[0] = i;
      while (n < tail) {
        const idx = queue[n++],
          x = idx % w,
          y = Math.floor(idx / w);
        xsum += x;
        ysum += y;
        minx = Math.min(minx, x);
        miny = Math.min(miny, y);
        maxx = Math.max(maxx, x);
        maxy = Math.max(maxy, y);
        if (x && mask[idx - 1]) {
          mask[idx - 1] = 0;
          queue[tail++] = idx - 1;
        }
        if (x + 1 < w && mask[idx + 1]) {
          mask[idx + 1] = 0;
          queue[tail++] = idx + 1;
        }
        if (y && mask[idx - w]) {
          mask[idx - w] = 0;
          queue[tail++] = idx - w;
        }
        if (y + 1 < h && mask[idx + w]) {
          mask[idx + w] = 0;
          queue[tail++] = idx + w;
        }
      }
      const bw = maxx - minx + 1,
        bh = maxy - miny + 1;
      if (
        n < 8 ||
        n > w * h * 0.011 ||
        bw > 5 * bh ||
        bh > 5 * bw ||
        n < 0.24 * bw * bh
      )
        continue;
      const point = [(xsum / n + 0.5) / w, (ysum / n + 0.5) / h];
      if (!this.mat.inside(point)) continue;
      if (
        seed &&
        (seed[0] * w < minx ||
          seed[0] * w > maxx + 1 ||
          seed[1] * h < miny ||
          seed[1] * h > maxy + 1)
      )
        continue;
      const left = this.mat.mm([minx / w, miny / h]),
        right = this.mat.mm([(maxx + 1) / w, (maxy + 1) / h]);
      const size = Math.hypot(left[0] - right[0], left[1] - right[1]);
      if (size < 3 || size > 85) continue;
      // Correct area for perspective, allowing for rotation, reflections and
      // partial occlusion. The same prop can cover very different pixel counts.
      const [mx, my] = this.mat.mm(point);
      const [ax, ay] = this.mat.mm([point[0] + 1 / w, point[1]]);
      const [bx, by] = this.mat.mm([point[0], point[1] + 1 / h]);
      const areaMM =
        n * Math.abs((ax - mx) * (by - my) - (ay - my) * (bx - mx));
      if (
        this.expectedArea &&
        (areaMM < 0.25 * this.expectedArea || areaMM > 3.1 * this.expectedArea)
      )
        continue;
      blobs.push({ point, n, areaMM });
    }
    blobs.sort((a, b) => b.n - a.n);
    const best = blobs[0];
    if (!best || (blobs[1] && blobs[1].n > 0.38 * best.n)) {
      this.track = [];
      return null;
    }
    const point = best.point;
    if (this.track.length) {
      const [x, y] = this.track[0].point;
      if (
        Math.hypot((x - point[0]) * w, (y - point[1]) * h) > 5 ||
        t - this.track.at(-1).t > 200 ||
        t <= this.track.at(-1).t
      )
        this.track = [];
    }
    this.track.push({ point, t });
    if (this.track.length > 12) this.track.shift();
    const settled = this.track.length >= 4 && t - this.track[0].t >= 110;
    return {
      point,
      settled,
      mm: this.mat.mm(point),
      area: best.n,
      areaMM: best.areaMM,
    };
  }
}
