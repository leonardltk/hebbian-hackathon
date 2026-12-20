import * as T from "./assets/three.js";

const TAU = Math.PI * 2;
const V = (...args) => new T.Vector3(...args);
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

// Sweep a section in (radius, height) around the vertical axis. Separate
// sections let the spun lip, interior paper and exterior have different finishes.
function revolve(
  parent,
  profile,
  colour,
  roughness = 0.66,
  steps = 96,
  arc = null,
) {
  const pos = [],
    faces = [];
  for (const [r, z] of profile) {
    for (let i = 0; i < steps; i++) {
      const a = arc
        ? arc[0] + ((arc[1] - arc[0]) * i) / (steps - 1)
        : (TAU * i) / steps;
      pos.push(r * Math.cos(a), r * Math.sin(a), z);
    }
  }
  for (let j = 0; j < profile.length - 1; j++)
    for (let i = 0; i < steps - (arc ? 1 : 0); i++) {
      const a = j * steps + i,
        b = j * steps + ((i + 1) % steps);
      faces.push(a, b, b + steps, a, b + steps, a + steps);
    }
  const surface = new T.BufferGeometry();
  surface.setAttribute("position", new T.Float32BufferAttribute(pos, 3));
  surface.setIndex(faces);
  surface.computeVertexNormals();
  const mat = new T.MeshStandardMaterial({
    color: colour,
    side: T.DoubleSide,
    roughness,
  });
  const mesh = new T.Mesh(surface, mat);
  mesh.castShadow = mesh.receiveShadow = true;
  parent.add(mesh);
  return mesh;
}

function tube(parent, r, z, section, colour) {
  const points = Array.from({ length: 25 }, (_, i) => {
    const a = (TAU * i) / 24;
    return [r + section * Math.cos(a), z + section * Math.sin(a)];
  });
  return revolve(parent, points, colour, 0.4);
}

function contact(parent, r, x, y, z, opacity, stretch = 1) {
  const disk = new T.Mesh(
    new T.RingGeometry(0, r, 64),
    new T.MeshBasicMaterial({
      color: 0x000000,
      transparent: true,
      opacity,
      depthWrite: false,
    }),
  );
  disk.position.set(x, y, z);
  disk.scale.y = stretch;
  parent.add(disk);
  return disk;
}

export function cup(parent, d, p) {
  const white = 0xf4ead9,
    r = d.inside / 2,
    roll = (d.outside - d.inside) / 4;
  const b = d.base / 2,
    h = d.height,
    z0 = h * 0.062;
  const top = r + roll;
  const wall = Math.min(0.7, roll * 0.54, b * 0.12);
  const rimZ = h - roll;
  // Narrow foot and a thin white paper seam under the coloured sleeve.
  revolve(
    parent,
    [
      [0, 0],
      [b - 0.6, 0],
      [b, 0.38],
      [b, z0],
      [b + 0.35, z0 + 0.35],
    ],
    white,
  );
  revolve(
    parent,
    [
      [b - 0.25, z0],
      [b + 0.22, z0],
      [top, rimZ],
    ],
    p.cup,
    0.82,
  );
  // The later, rotated cup shows the label ending partway around the wall.
  // Its angular span is illustrative. No label text is reconstructed.
  const section = (u, delta = 0) => [
    b + 0.22 + u * (top - b - 0.22) + 0.14 + delta,
    z0 + u * (rimZ - z0),
  ];
  const label = [-3.12, -0.66];
  revolve(parent, [section(0.25), section(0.63)], 0xded4c4, 0.86, 64, label);
  for (const u of [0.287, 0.594])
    revolve(
      parent,
      [section(u, 0.04), section(u + 0.007, 0.04)],
      0xb5a99d,
      0.9,
      64,
      label,
    );
  revolve(
    parent,
    [
      [top - wall, rimZ],
      [Math.max(0.1, b - wall), z0],
      [Math.max(0.1, b - wall * 2), z0 - 0.38],
      [0, z0 - 0.38],
    ],
    0xeee1ce,
    0.9,
  );
  tube(parent, top, rimZ, roll, white);
  tube(parent, b - 0.23, 0.4, 0.4, white);
  contact(parent, b + 0.7, 0, 0, 0.01, 0.25);
  for (let i = 0; i < 7; i++)
    contact(
      parent,
      b + 1 + i * 1.03,
      0,
      0,
      0.013 + i * 0.001,
      0.035 * (1 - i / 8),
    );
}

export function lid(parent, d, p) {
  const r = d.lid / 2,
    h = d.deck,
    inner = d.lidInner / 2,
    edge = d.lidRim,
    v = Math.min((r - inner) * 0.27, (edge - h) * 0.24, inner * 0.2);
  // The top of the rim and the recessed surface are separately measured.
  revolve(
    parent,
    [
      [0, 0],
      [r - v, 0],
      [r, v],
      [r, edge - v],
      [r - 0.28 * v, edge - 0.28 * v],
      [r - v, edge],
      [inner + v, edge],
      [inner + 0.28 * v, edge - 0.28 * v],
      [inner, edge - v],
      [inner, h + v],
      [inner - 0.28 * v, h + 0.28 * v],
      [inner - v, h],
      [0, h],
    ],
    p.lid,
    0.42,
  );
  tube(parent, inner + 0.12 * v, h + (edge - h) * 0.44, 0.2 * v, p.lid);
  tube(parent, r - 0.1 * v, v, v * 0.19, p.lid);
  contact(parent, r + 0.4, 0, 0, 0.01, 0.2);
  for (let i = 0; i < 5; i++)
    contact(
      parent,
      r + 0.4 + i * 0.55,
      0,
      0,
      0.013 + i * 0.001,
      0.05 * (1 - i / 6),
    );
}

function placement(d, p) {
  const n = Math.hypot(p.offX, p.offY);
  if (d.lidOffset !== undefined)
    return n
      ? [(d.lidOffset * p.offX) / n, (d.lidOffset * p.offY) / n]
      : [d.lidOffset, 0];
  const shift = Math.max(0, d.lid - d.length) * 0.5;
  return [shift * p.offX, shift * p.offY];
}

export function pill(parent, d, p, carried=false) {
  const half = d.length / 2,
    w = d.width / 2,
    h = d.thickness / 2;
  // Short straight sides and rounded ends, flattened to the given thickness.
  const mesh = new T.Mesh(
    new T.CapsuleGeometry(w, Math.max(0, d.length - d.width), 20, 64),
    new T.MeshStandardMaterial({ color: p.pill, roughness: 0.31 }),
  );
  mesh.rotation.z = -Math.PI / 2;
  mesh.scale.z = h / w;
  mesh.position.set(0, 0, carried ? 0 : h + 0.01);
  mesh.castShadow = mesh.receiveShadow = true;
  parent.add(mesh);
  if (carried) return;
  for (let i = 0; i < 8; i++)
    contact(
      parent,
      half * (0.66 + i * 0.07),
      0,
      0,
      0.025 + i * 0.001,
      0.065 * (1 - i / 10),
      w / half,
    );
}

export function discard(parent) {
  parent.traverse((o) => {
    o.geometry?.dispose();
    o.material?.dispose();
  });
  parent.clear();
}

export function mount(canvas, onView) {
  const context = canvas.getContext("webgl2", {
    antialias: true,
    alpha: true,
    powerPreference: "low-power",
  });
  if (!context) return diagram(canvas, onView);
  const renderer = new T.WebGLRenderer({
    canvas,
    context,
    antialias: true,
    alpha: true,
  });
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = T.PCFShadowMap;
  const scene = new T.Scene(),
    camera = new T.PerspectiveCamera(24, 1, 0.01, 5000);
  camera.up.set(0, 0, 1);
  const hemi = new T.HemisphereLight(0xfafaff, 0xb8b1b5, 1.36);
  hemi.position.set(0, 0, 500);
  scene.add(hemi);
  const light = new T.DirectionalLight(0xfff1df, 2.5);
  light.position.set(-170, -150, 375);
  light.castShadow = true;
  light.shadow.mapSize.set(1536, 1536);
  light.shadow.bias = -0.00018;
  light.shadow.normalBias = 0.16;
  Object.assign(light.shadow.camera, {
    left: -230,
    right: 230,
    bottom: -230,
    top: 230,
    near: 1,
    far: 900,
  });
  light.shadow.camera.updateProjectionMatrix();
  scene.add(light);
  const fill = new T.DirectionalLight(0xe2f6ff, 1.4);
  fill.position.set(100, 150, 120);
  scene.add(fill);
  const ground = new T.Mesh(
    new T.PlaneGeometry(2400, 2400),
    new T.ShadowMaterial({ opacity: 0.35 }),
  );
  ground.position.z = -0.05;
  ground.receiveShadow = true;
  scene.add(ground);
  const product = new T.Group(),
    desk = new T.Group(),
    mug = new T.Group(),
    stand = new T.Group(),
    tablet = new T.Group();
  scene.add(product, desk);
  product.add(mug, stand, tablet);
  let az = -0.24,
    el = 0.55,
    view = "3d",
    drag = null,
    d;
  function render() {
    const w = canvas.clientWidth,
      h = canvas.clientHeight;
    if (!d || !w || !h) return;
    const ratio = w / h;
    const pad = Math.max(d.lid, d.outside) * 0.46;
    const span = d.lid + d.outside + pad;
    const xCup = (span - d.outside) / 2,
      xLid = -(span - d.lid) / 2;
    const height = Math.max(d.height, d.deck + d.thickness, d.lidRim);
    const focus = view === "pill";
    const aim = focus
      ? V(tablet.position.x, tablet.position.y, d.deck + d.thickness * 0.45)
      : V(0, 0, height * 0.48);
    const top = el > 1.55;
    const fovHeight = focus
      ? Math.max(d.length * 1.35, (d.length * 2.25) / ratio)
      : Math.max(
          (top
            ? Math.max(d.lid, d.outside)
            : height * Math.cos(el) +
              Math.max(d.lid, d.outside) * Math.sin(el)) * 1.45,
          (span * (w < 500 ? 1.35 : 1.2)) / ratio,
        );
    const axis = V(
      Math.sin(az) * Math.cos(el),
      -Math.cos(az) * Math.cos(el),
      Math.sin(el),
    );
    const distance = fovHeight / (2 * Math.tan((camera.fov * Math.PI) / 360));
    // Keep the depth buffer precise enough for a sub-millimetre paper wall.
    camera.near = distance * 0.08;
    camera.far = distance + 2200;
    camera.aspect = ratio;
    camera.position.copy(aim).addScaledVector(axis, distance);
    camera.lookAt(aim);
    camera.updateProjectionMatrix();
    mug.position.x = xCup;
    stand.position.x = xLid;
    mug.visible = !focus;
    renderer.render(scene, camera);
  }
  function resize() {
    renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
    renderer.setSize(canvas.clientWidth, canvas.clientHeight, false);
    render();
  }
  function update(dim, p) {
    d = dim;
    for (const a of [mug, stand, tablet, desk]) discard(a);
    cup(mug, d, p);
    lid(stand, d, p);
    pill(tablet, d, p);
    const pad = Math.max(d.lid, d.outside) * 0.46;
    const xLid = -(d.outside + pad) / 2;
    const [dx, dy] = placement(d, p);
    tablet.position.set(xLid + dx, dy, d.deck);
    tablet.rotation.z = p.turn;
    const size = Math.max(d.lid, d.outside) * 3,
      delta = size / 20;
    const gridMat = new T.LineBasicMaterial({
      color: 0xa7c2d4,
      transparent: true,
      opacity: 0.09,
      depthWrite: false,
    });
    for (let i = -20; i <= 20; i++)
      for (let vertical of [true, false]) {
        const ends = [-1, 1].map((k) =>
          vertical
            ? V(i * delta, k * size, -0.04)
            : V(k * size, i * delta, -0.04),
        );
        desk.add(
          new T.Line(new T.BufferGeometry().setFromPoints(ends), gridMat),
        );
      }
    render();
  }
  function reset(mode = "3d") {
    view = mode;
    [az, el] = {
      top: [0, Math.PI / 2 - 0.0001],
      side: [0, 0.027],
      pill: [-0.2, 0.87],
      "3d": [-0.245, 0.61],
    }[mode];
    onView(view);
    render();
  }
  function orbit(dx, dy) {
    if (view !== "pill") view = "3d";
    onView(view);
    az -= dx;
    el = clamp(el + dy, 0.024, Math.PI / 2 - 0.0001);
    render();
  }
  canvas.onpointerdown = (e) => {
    if (e.button !== 0) return;
    canvas.setPointerCapture(e.pointerId);
    drag = [e.clientX, e.clientY];
  };
  canvas.onpointermove = (e) => {
    if (!drag) return;
    orbit((e.clientX - drag[0]) * 0.009, (e.clientY - drag[1]) * 0.008);
    drag = [e.clientX, e.clientY];
  };
  canvas.onlostpointercapture = () => (drag = null);
  canvas.onkeydown = (e) => {
    const delta = {
      ArrowLeft: [-0.12, 0],
      ArrowRight: [0.12, 0],
      ArrowUp: [0, 0.12],
      ArrowDown: [0, -0.12],
    }[e.key];
    if (delta) {
      e.preventDefault();
      orbit(...delta);
    }
  };
  new ResizeObserver(resize).observe(canvas);
  canvas.addEventListener("webglcontextrestored", resize);
  resize();
  reset();
  return { update, reset };
}

// Canvas plan/elevation for laptops without WebGL.
function diagram(canvas, onView) {
  const g = canvas.getContext("2d");
  let mode = "top",
    d,
    p;
  const draw = () => {
    if (!d) return;
    const w = canvas.clientWidth,
      h = canvas.clientHeight;
    canvas.width = w * 2;
    canvas.height = h * 2;
    g.setTransform(2, 0, 0, 2, w, h);
    const gap = Math.max(d.lid, d.outside) * 0.46;
    const z = Math.min(
      (w * 0.77) / (d.lid + d.outside + gap),
      (h - 110) /
        Math.max(d.height, d.lid, d.outside, d.deck + d.thickness, d.lidRim),
    );
    const x = -(d.outside + gap) / 2,
      xc = (d.lid + gap) / 2;
    g.scale(z, z);
    function oval(x, y, a, b, c, angle = 0) {
      g.fillStyle = c;
      g.beginPath();
      g.ellipse(x, y, a / 2, b / 2, angle, 0, TAU);
      g.fill();
    }
    if (mode === "side") {
      const y = Math.max(d.height, d.deck + d.thickness, d.lidRim) / 2;
      g.fillStyle = p.cup;
      g.beginPath();
      g.moveTo(xc - d.base / 2, y);
      g.lineTo(xc - d.outside / 2, y - d.height);
      g.lineTo(xc + d.outside / 2, y - d.height);
      g.lineTo(xc + d.base / 2, y);
      g.fill();
      g.fillStyle = "#f8f1dc";
      g.fillRect(xc - d.outside / 2, y - d.height, d.outside, 2);
      const span = (u) => d.base + (d.outside - d.base) * u;
      g.beginPath();
      g.moveTo(xc - span(0.3) / 2, y - d.height * 0.3);
      g.lineTo(xc + span(0.3) / 2, y - d.height * 0.3);
      g.lineTo(xc + span(0.65) / 2, y - d.height * 0.65);
      g.lineTo(xc - span(0.65) / 2, y - d.height * 0.65);
      g.fill();
      g.fillStyle = p.lid;
      g.fillRect(x - d.lid / 2, y - d.deck, d.lid, d.deck);
      for (const left of [x - d.lid / 2, x + d.lidInner / 2])
        g.fillRect(
          left,
          y - d.lidRim,
          (d.lid - d.lidInner) / 2,
          d.lidRim - d.deck,
        );
      const projected =
        d.width + (d.length - d.width) * Math.abs(Math.cos(p.turn));
      oval(
        x + placement(d, p)[0],
        y - d.deck - d.thickness / 2,
        projected,
        d.thickness,
        p.pill,
      );
    } else {
      const [dx, dy] = placement(d, p);
      const ox = x + dx,
        oy = -dy;
      if (mode === "pill") {
        const zoom = (Math.min(w, h) * 0.52) / (d.length * z);
        g.scale(zoom, zoom);
        g.translate(-ox, -oy);
      }
      oval(x, 0, d.lid, d.lid, p.lid);
      oval(x, 0, d.lidInner, d.lidInner, "#240e2540");
      oval(ox, oy, d.length, d.width, p.pill, -p.turn);
      if (mode !== "pill") {
        oval(xc, 0, d.outside, d.outside, "#ece3cc");
        oval(xc, 0, d.inside, d.inside, "#9c8372");
        oval(
          xc,
          0,
          Math.min(d.base, d.inside) * 0.96,
          Math.min(d.base, d.inside) * 0.96,
          "#c3afa2",
        );
      }
    }
  };
  document.querySelector('[data-view="3d"]').hidden = true;
  document.getElementById("how").textContent = "2D diagram";
  new ResizeObserver(draw).observe(canvas);
  const reset = (m) => {
    mode = m === "3d" ? "top" : m;
    onView(mode);
    draw();
  };
  reset("top");
  return {
    reset,
    update(dim, prof) {
      d = dim;
      p = prof;
      draw();
    },
  };
}
