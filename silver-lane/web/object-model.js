// This model describes objects only. There is no robot reference frame.
export const fields = [
  ["length", "Pill length", 1, 80],
  ["width", "Pill width", 1, 80],
  ["thickness", "Pill thickness", 0.5, 60],
  ["lid", "Lid outer diameter", 10, 300],
  ["lidInner", "Lid inner diameter", 5, 299],
  ["lidOffset", "Pill to lid centre", 0, 150],
  ["deck", "Lid floor above table", 0, 220],
  ["lidRim", "Lid edge above table", 0.5, 240],
  ["height", "Cup rim above table", 5, 360],
  ["inside", "Cup inner opening", 5, 250],
  ["outside", "Cup outer diameter", 6, 280],
  ["base", "Cup base diameter", 5, 280],
];

export function validate(values) {
  if (!values || typeof values !== "object" || Array.isArray(values))
    throw new Error("Expected dimensions.");
  const keys = Object.keys(values);
  if (keys.some((k) => !fields.some(([field]) => k === field)))
    throw new Error("Unknown dimension.");
  for (const [key, label, min, max] of fields) {
    const v = values[key];
    if (v !== undefined && (!Number.isFinite(v) || v < min || v > max))
      throw new Error(`${label} must be ${min}–${max} mm.`);
  }
  const {
    length,
    width,
    thickness,
    lid,
    lidInner,
    lidOffset,
    lidRim,
    deck,
    inside,
    outside,
    base,
  } = values;
  if (width > length || thickness > length)
    throw new Error("Use the longest pill dimension for length.");
  if (Math.max(length ?? 0, width ?? 0, thickness ?? 0) > lid)
    throw new Error("Check the pill dimensions and lid diameter.");
  if (lidInner >= lid)
    throw new Error(
      "The lid recess must be narrower than the outside of the lid.",
    );
  if (lidRim <= deck)
    throw new Error("The raised edge must be higher than the lid floor.");
  if (2 * lidOffset > (lidInner ?? lid))
    throw new Error(
      "The pill centre is outside the lid. Check the centre distance.",
    );
  if (inside >= outside)
    throw new Error("The opening must be narrower than the outer lip.");
  if (base > outside)
    throw new Error(
      "The observed cup tapers toward the base. Check the outer lip and base.",
    );
  return values;
}

// Undo the first-order foreshortening of the round lid in its own image
// plane. Units are fractions of lid diameter, with arbitrary in-plane yaw.
// Does not estimate camera extrinsics, cup dimensions, or the prop's depth.
export function lidLocal(lid,u,v){
  const [,,w,h,axis] = lid.ellipse;
  const rad = (axis * Math.PI) / 180,
    c = Math.cos(rad),
    s = Math.sin(rad);
    const major = (c * u + s * v) / w,
      minor = (-s * u + c * v) / h;
    return [c * major - s * minor, s * major + c * minor];
}
export function proportions({ lid, prop }) {
  if (!lid || !prop) return null;
  const [x, y, w, h] = lid.ellipse;
  const [px, py, a, b, turn] = prop.ellipse;
  if (h < 0.55 * w || !(w >= h && h > 0 && a >= b && b > 0)) return null;
  const [length, width] = prop.span || [a, b];
  const local=(u,v)=>lidLocal(lid,u,v);
  const t = (turn * Math.PI) / 180;
  const along = local(length * Math.cos(t), length * Math.sin(t));
  const across = local(-width * Math.sin(t), width * Math.cos(t));
  const long = Math.hypot(...along),
    short = Math.hypot(...across);
  if (!(long < 1 && long >= short && short > 0)) return null;
  return {
    length: long,
    width: short,
    offset: local(px - x, py - y),
    angle: Math.atan2(along[1], along[0]),
  };
}

// Only pool views from the same unchanged setup. Angles are unoriented
// axes, so 179 and 1 degrees differ by two degrees.
export function footprint(frames) {
  const samples = frames.map(proportions).filter(Boolean);
  if (!samples.length) return null;
  function median(get) {
    const xs = samples.map(get).sort((a, b) => a - b);
    return (
      (xs[Math.floor(xs.length / 2)] + xs[Math.floor((xs.length - 1) / 2)]) / 2
    );
  }
  const ref = samples[0].angle;
  const angle = median(
    ({ angle }) => angle - Math.round((angle - ref) / Math.PI) * Math.PI,
  );
  return {
    length: median((p) => p.length),
    width: median((p) => p.width),
    offset: [0, 1].map((i) => median((p) => p.offset[i])),
    angle,
  };
}

// Relative silhouette only. It is partly occluded and has unknown perspective.
export function silhouette({ outline: [a, b, c, d] }) {
  const distance = ([x, y], [u, v]) => Math.hypot(x - u, y - v);
  const middle = ([x, y], [u, v]) => [(x + u) / 2, (y + v) / 2];
  const diameter = distance(a, b);
  return {
    taper: distance(c, d) / diameter,
    rise: distance(middle(a, b), middle(c, d)) / diameter,
  };
}

// In plan, a round-ended prop of length L lies inside a circle of diameter L.
// An offset d can be allowed for every yaw only if d + L/2 <= inner radius.
// This is static geometry, not a prediction of entry, contact, or retention.
export function measures(values) {
  const {
    length,
    width,
    thickness,
    inside,
    outside,
    deck,
    height,
    lidRim,
    lidInner,
    lidOffset,
  } = validate(values);
  // The diagonal of the measured bounding box bounds the prop at every
  // orientation. The diagonal of the footprint does the same on the lid.
  const diagonal =
    length && width && thickness ? Math.hypot(length, width, thickness) : null;
  return {
    radial: inside && length ? (inside - length) / 2 : null,
    allAngles: inside && diagonal ? (inside - diagonal) / 2 : null,
    recess: lidRim && deck !== undefined ? lidRim - deck : null,
    lidGap:
      lidInner && width && length && lidOffset !== undefined
        ? (lidInner - Math.hypot(length, width)) / 2 - lidOffset
        : null,
    lip: outside && inside ? (outside - inside) / 2 : null,
    top: deck !== undefined && thickness ? deck + thickness : null,
    rise: height && deck !== undefined ? height - deck : null,
    slenderness: length && width ? length / width : null,
  };
}

// Mirror only the scalar object dimensions used in lab/plan.py. Camera
// pixels cannot establish world positions, orientation or a table frame.
export function objectDimensions(values) {
  const {
    length,
    width,
    thickness,
    lid,
    lidInner,
    lidRim,
    deck,
    outside,
    inside,
    height,
  } = validate(values);
  const metres = (v) => (v === undefined ? null : v / 1000);
  const radius = (diameter) =>
    diameter === undefined ? null : diameter / 2000;
  return {
    units: "m",
    prop_major: metres(length),
    prop_minor: metres(width),
    prop_height: metres(thickness),
    lid_outer_radius: radius(lid),
    lid_inner_radius: radius(lidInner),
    lid_surface_height: metres(deck),
    lid_rim_height: metres(lidRim),
    cup_inner_radius: radius(inside),
    cup: { radius: radius(outside), height: metres(height) },
  };
}

export function shape(values, profile) {
  validate(values);
  // Unitless drawing defaults. A measured dimension replaces its own
  // illustration, never back-fills the measurement record or sets a camera scale.
  const outside =
    values.outside ??
    Math.max(
      (values.inside ?? 0) / 0.946,
      values.base ?? 0,
      values.inside ? 0 : 76,
    );
  const inside = values.inside ?? outside * 0.946;
  const base = values.base ?? outside * profile.taper;
  const height = values.height ?? outside * profile.rise;
  const lid =
    values.lid ??
    Math.max(
      values.length ?? 0,
      values.lidInner ? values.lidInner / 0.89 : 60,
      (values.lidOffset ?? 0) * 2.25,
    );
  const lidInner = values.lidInner ?? lid * 0.89;
  const deck =
    values.deck ??
    Math.min(lid * 0.042, height * 0.27, (values.lidRim ?? Infinity) * 0.55);
  const lidRim = values.lidRim ?? deck + lid * 0.055;
  const length =
    values.length ??
    Math.max(values.width ?? 0, values.thickness ?? 0, lid * profile.pillSpan);
  const width = values.width ?? length / profile.aspect;
  const thickness = values.thickness ?? width * 0.77;
  return {
    outside,
    inside,
    base,
    height,
    lid,
    lidInner,
    lidRim,
    lidOffset: values.lidOffset,
    deck,
    length,
    width,
    thickness,
  };
}

export function exportStudy(values, views) {
  return {
    kind: "throw-again/objects/1",
    units: "mm",
    dimensions: { ...validate(values) },
    objectGeometry: objectDimensions(values),
    derived: measures(values),
    // Preserve time and occlusion with each trace. Never fill missing
    // coordinates from another frame or include source image contents.
    images: views.map(
      ({
        title,
        camera,
        savedAt,
        hiddenPill,
        foot,
        manual,
        size,
        rim,
        prop,
        lid,
        seed,
        cable,
        outline,
        exterior,
        fragment,
        partial,
        labelBand,
        points,
        hsv,
        rgb,
        text,
      }) => ({
        title,
        camera,
        savedAt,
        hiddenPill,
        foot,
        manual,
        units: "px",
        size,
        rim,
        prop,
        lid,
        seed,
        cable,
        outline,
        exterior,
        fragment,
        partial,
        labelBand,
        points,
        hsv,
        rgb,
        text,
      }),
    ),
    note: "Saved-view image coordinates only. The model has no camera extrinsics or arm coordinates. Null means unmeasured. No test outcome is implied.",
  };
}
