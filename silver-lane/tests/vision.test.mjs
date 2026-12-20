import test from "node:test";
import assert from "node:assert/strict";
import { plane, Tracker, targetCorners, sampleColour } from "../web/vision.js";

const calibration = {
  corners: [
    [0.07, 0.85],
    [0.23, 0.1],
    [0.8, 0.17],
    [0.94, 0.95],
  ],
  length: 600,
  width: 400,
};
const math = plane(calibration);
test("rectifies perspective with correct orientation", () => {
  for (const [x, y] of [
    [0, 200],
    [300, 35],
    [600, -200],
    [242, -90],
    [600, 200],
  ]) {
    const [u, v] = math.mm(math.uv([x, y]));
    assert.ok(Math.hypot(x - u, y - v) < 1e-6);
  }
  for (const [i, point] of calibration.corners.entries()) {
    const [x, y] = math.mm(point);
    assert.ok(Math.abs(x - [0, 600, 600, 0][i]) < 1e-5);
    assert.ok(Math.abs(y - [200, 200, -200, -200][i]) < 1e-5);
  }
  assert.equal(math.inside([0.01, 0.02]), false);
  assert.throws(() =>
    plane({
      ...calibration,
      corners: [
        [1, 1],
        [1, 1],
        [1, 1],
        [1, 1],
      ],
    }),
  );
  assert.deepEqual(targetCorners({ x: 400, y: 0, width: 40, depth: 60 }), [
    [370, 20],
    [430, 20],
    [430, -20],
    [370, -20],
  ]);
});
const orange = [245, 96, 38];
function frame(blobs = [], bg = 85) {
  const width = 400,
    height = 240;
  const data = new Uint8ClampedArray(width * height * 4);
  data.fill(bg);
  for (const [x, y, r, colour = orange] of blobs) {
    for (let j = Math.max(0, y - r); j < Math.min(height, y + r); j++)
      for (let i = Math.max(0, x - r); i < Math.min(width, x + r); i++) {
        if ((i - x) ** 2 + (j - y) ** 2 <= r * r)
          data.set([...colour, 255], (i + j * width) * 4);
      }
  }
  return { data, width, height };
}
test("accepts only a settled, changed component and recovers millimetres", () => {
  const previous = [120, 140, 7],
    current = [238, 120, 7];
  const detector = new Tracker(frame([previous]), math, orange);
  const image = frame([previous, current]);
  assert.deepEqual(sampleColour(image, [238 / 400, 120 / 240]), orange);
  for (const t of [0, 40, 80])
    assert.equal(detector.read(image, t).settled, false);
  const result = detector.read(image, 120);
  assert.equal(result.settled, true);
  const expected = math.mm([238 / 400, 120 / 240]);
  assert.ok(
    Math.hypot(result.mm[0] - expected[0], result.mm[1] - expected[1]) < 3,
  );
  assert.equal(detector.read(frame([previous]), 200), null);
});
test("moving objects, ambiguity, occlusion, old marks and scene edges do not score", () => {
  const ref = frame([[150, 140, 6]]);
  const tr = new Tracker(ref, math, orange);
  assert.equal(tr.read(ref, 0), null);
  for (let i = 0; i < 20; i++)
    assert.equal(tr.read(frame([[120 + i * 6, 80, 5]]), i * 50).settled, false);
  assert.equal(
    tr.read(
      frame([
        [210, 80, 6],
        [195, 120, 6],
      ]),
      1030,
    ),
    null,
  );
  assert.equal(tr.read(frame([[170, 120, 44]]), 1200), null);
  assert.equal(tr.read(frame([[5, 8, 5]]), 1250), null);
  assert.equal(tr.read(frame([[178, 143, 1]]), 1300), null);
  assert.equal(tr.read(frame([], 103), 1330), null);
});
test("white prop and brightness change", () => {
  const tr = new Tracker(frame(), math, [230, 230, 235]);
  assert.ok(tr.read(frame([[180, 80, 6, [217, 222, 220]]]), 0));
  assert.equal(tr.read(frame([[180, 80, 6, [15, 230, 130]]]), 40), null);
});

test("calibrate from the actual colour and distinguish a larger matching distractor", () => {
  const burgundy = [134, 43, 66],
    point = [180 / 400, 102 / 240];
  const sample = frame([[180, 102, 5, burgundy]]);
  sample.data.set([255, 255, 255, 255], (102 * 400 + 180) * 4);
  const rgb = sampleColour(sample, point);
  assert.deepEqual(rgb, burgundy);
  const profile = new Tracker(sample, math, rgb).read(sample, 0, point);
  assert.ok(profile.areaMM > 0);
  const next = frame([
    [211, 117, 5, [148, 57, 80]],
    [162, 139, 15, burgundy],
  ]);
  const match = new Tracker(frame(), math, rgb, profile.areaMM).read(next, 35);
  assert.ok(Math.abs(match.point[0] * 400 - 211) < 1);
  assert.equal(
    new Tracker(frame(), math, rgb, profile.areaMM).read(
      frame([[162, 139, 15, burgundy]]),
      100,
    ),
    null,
  );
});
test("do not bridge a frozen feed with old stationary samples", () => {
  const tr = new Tracker(frame(), math, orange),
    shot = frame([[206, 119, 6]]);
  for (const t of [0, 40, 80, 1450, 1450, 1480, 1510])
    assert.equal(tr.read(shot, t).settled, false);
  assert.equal(tr.read(shot, 1570).settled, true);
});
