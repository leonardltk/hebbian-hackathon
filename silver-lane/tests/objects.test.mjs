import test from "node:test";
import assert from "node:assert/strict";
import {
  exportStudy,
  measures,
  proportions,
  footprint,
  silhouette,
  objectDimensions,
  shape,
  validate,
} from "../web/object-model.js";
import { overhead, obstructed, views } from "../web/object-observations.js";
import { outline } from "../web/object-trace.js";

test("physical record never includes a drawing default or optical guess", () => {
  const demo = shape({}, { aspect: 2, pillSpan: 0.23, taper: 0.7, rise: 1.2 });
  assert.ok(demo.length > demo.width && demo.inside < demo.outside);
  assert.ok(demo.height > demo.deck + demo.thickness);
  const out = exportStudy({}, views);
  assert.deepEqual(out.dimensions, {});
  assert.ok(Object.values(out.derived).every((x) => x === null));
  assert.ok(out.images.every((i) => i.units === "px" && i.size.length === 2));
  assert.ok(!JSON.stringify(out).includes("data:image"));
  const changed = out.images.find((v) => v.hiddenPill);
  assert.ok(changed.savedAt && changed.rim && !changed.lid && !changed.prop);
  assert.equal(changed.rim.status, "interrupted");
  assert.ok(changed.rim.gap > 90);
  assert.equal(proportions(changed), null);
  assert.ok(out.images.every((i) => i.savedAt || i.manual));
  assert.equal(out.objectGeometry.cup.radius, null);
  assert.equal(out.objectGeometry.prop_major, null);
  assert.equal(out.objectGeometry.lid_surface_height, null);
});

test("observed profiles keep obscured frames out of the pill estimate", () => {
  assert.equal(obstructed.length, 6);
  const partial = views.find((v) => v.partial);
  assert.ok(partial && !partial.prop && !partial.lid);
  assert.ok(obstructed.some((v) => v.savedAt === partial.savedAt));
  assert.ok(
    obstructed.every(
      (v) => v.hiddenPill && !v.prop && !v.lid && v.rim.gap > 90,
    ),
  );
  assert.equal(footprint(obstructed), null);
  assert.deepEqual(
    footprint([...overhead, ...obstructed]),
    footprint(overhead),
  );
  assert.ok(Math.abs(footprint(overhead).length - 0.357) < 0.001);
  const side = silhouette(views.find((v) => v.outline));
  assert.ok(
    Math.abs(side.taper - 0.695) < 0.001 && Math.abs(side.rise - 1.243) < 0.001,
  );
  const frame = (a) => ({
    lid: { ellipse: [0, 0, 80, 80, 0] },
    prop: { ellipse: [0, 0, 20, 10, a] },
  });
  const angle = footprint([frame(179), frame(1)]).angle;
  assert.ok(Math.abs(Math.sin(angle)) < 1e-7);
});

test("physical dimensions match the bench model in metres with no world pose", () => {
  const d = {
    length: 24,
    width: 10,
    thickness: 7,
    lid: 65,
    lidInner: 60,
    deck: 3,
    lidRim: 8,
    lidOffset: 13,
    inside: 74,
    outside: 80,
    height: 100,
  };
  assert.deepEqual(objectDimensions(d), {
    units: "m",
    prop_major: 0.024,
    prop_minor: 0.01,
    prop_height: 0.007,
    lid_outer_radius: 0.0325,
    lid_inner_radius: 0.03,
    lid_surface_height: 0.003,
    lid_rim_height: 0.008,
    cup_inner_radius: 0.037,
    cup: { radius: 0.04, height: 0.1 },
  });
  const stats = measures(d);
  assert.equal(stats.lidGap, 4);
  assert.equal(stats.recess, 5);
  assert.equal(stats.allAngles, 37 - Math.hypot(24, 10, 7) / 2);
  assert.equal(measures({ ...d, lidOffset: undefined }).lidGap, null);
  assert.equal(measures({ ...d, lidOffset: 0 }).lidGap, 17);
  assert.equal(measures({ ...d, thickness: undefined }).allAngles, null);
  assert.ok(measures({ ...d, lidOffset: 20 }).lidGap < 0);
  const scene = shape(d, { taper: 0.7, aspect: 2, pillSpan: 0.35, rise: 1.23 });
  for (const k of Object.keys(d)) assert.equal(scene[k], d[k]);
});

test("three marks define a complete ellipse in original pixels", () => {
  const size = [100, 100];
  const shape = outline(
    [
      [40, 10],
      [40, 50],
      [50, 30],
    ],
    size,
  );
  assert.deepEqual(shape.ellipse, [40, 30, 40, 20, 90]);
  assert.equal(shape.status, "manual");
  assert.throws(() =>
    outline(
      [
        [40, 10],
        [40, 10],
        [50, 30],
      ],
      size,
    ),
  );
  assert.throws(
    () =>
      outline(
        [
          [2, 10],
          [2, 50],
          [12, 30],
        ],
        size,
      ),
    /cropped/,
  );
  assert.throws(
    () =>
      outline(
        [
          [40, 10],
          [40, 50],
          [48, 12],
        ],
        size,
      ),
    /middle/,
  );
});

test("relative dimensions use only the plane of the round lid", () => {
  const lid = { ellipse: [50, 50, 100, 80, 0] },
    prop = { ellipse: [50, 34, 20, 10, 90] };
  const p = proportions({ lid, prop });
  assert.equal(p.length, 0.25);
  assert.equal(p.width, 0.1);
  assert.deepEqual(p.offset, [0, -0.2]);
  assert.equal(proportions({ prop }), null);
  assert.equal(proportions({ lid }), null);
  assert.equal(
    proportions({ lid: { ellipse: [50, 50, 100, 40, 0] }, prop }),
    null,
  );
});

test("clear overhead frames agree with the other detector within 1.3 px", () => {
  const distance = ([x, y], [u, v]) => Math.hypot(x - u, y - v);
  assert.equal(overhead.length, 3);
  for (const v of overhead) {
    const p = proportions(v);
    assert.ok(p.length > 0.35 && p.length < 0.38);
    assert.ok(p.width > 0.18 && p.width < 0.23);
    const shift = distance(v.lid.ellipse, v.prop.ellipse);
    assert.ok(shift > 24 && shift < 26);
    assert.ok(distance(v.prop.ellipse, v.crosscheck.ellipsePill) < 1.3);
    assert.ok(distance(v.rim.ellipse, v.crosscheck.ellipseRim) < 1.3);
  }
});
test("radial error uses inner diameter and longest pill axis, deck height is independent", () => {
  const d = {
    length: 20,
    width: 8,
    thickness: 6,
    deck: 14,
    height: 90,
    inside: 69,
    outside: 74,
  };
  const m = measures(d);
  assert.equal(m.radial, 24.5);
  assert.equal(m.lip, 2.5);
  assert.equal(m.top, 20);
  assert.equal(m.rise, 76);
  assert.equal(measures({ length: 18, outside: 64 }).radial, null);
  assert.equal(measures({ length: 16, inside: 12 }).radial, -2);
  assert.equal(measures({ deck: 0, thickness: 3 }).top, 3);
});
test("reject inconsistent, non-finite, out-of-range and extraneous inputs", () => {
  for (const v of [
    { length: 0 },
    { length: 3, width: 5 },
    { inside: 60, outside: 60 },
    { base: 61, outside: 52 },
    { length: 15, lid: 12 },
    { lid: 56, lidInner: 56 },
    { lidInner: 46, lidOffset: 24 },
    { lidRim: 4, deck: 5 },
    { thickness: Infinity },
    { height: "10" },
    { speed: 5 },
    { width: NaN },
  ]) {
    assert.throws(() => validate(v));
  }
});
test("edge samples use original pixel coordinates, with occlusion stated", () => {
  const partial = views.find((t) => t.rim?.status === "clipped");
  assert.ok(partial);
  assert.ok(partial.rim.gap > 0);
  for (const view of views) {
    for (const obj of [view.rim, view.lid, view.prop].filter(Boolean)) {
      assert.ok(obj.ellipse.every(Number.isFinite));
      for (const [x, y] of obj.samples)
        assert.ok(x >= 0 && x < view.size[0] && y >= 0 && y < view.size[1]);
    }
  }
});
