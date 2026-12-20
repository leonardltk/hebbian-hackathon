import * as T from "./assets/three.js";

const V = (...a) => new T.Vector3(...a);
const clamp = (x, lo = 0, hi = 1) => Math.max(lo, Math.min(x, hi));
const ease = (t) => ((t = clamp(t)), t * t * (3 - 2 * t));
const lerp = (p, q, t) => p.map((v, i) => v + (q[i] - v) * t);
const START = [0, -0.39, 0.36, 1.21, -1.54];
const lime = 0xc3fa50;
const flat = (color, options = {}) =>
  new T.MeshBasicMaterial({ color, ...options });
const coat = (color, metalness = 0.1, roughness = 0.45) =>
  new T.MeshStandardMaterial({ color, metalness, roughness });
function object(parent, geometry, material, pos, shadow = true) {
  const m = new T.Mesh(geometry, material);
  if (pos) m.position.set(...pos);
  m.castShadow = shadow;
  m.receiveShadow = shadow;
  parent.add(m);
  return m;
}
function group(parent, p) {
  const g = new T.Group();
  parent.add(g);
  if (p) {
    g.position.set(...p.xyz);
    g.rotation.set(...p.rpy, "ZYX");
  }
  return g;
}
function box(parent, size, pos, mat, cast = true) {
  return object(parent, new T.BoxGeometry(...size), mat, pos, cast);
}
function ring(parent, r, t, z, material) {
  return object(
    parent,
    new T.RingGeometry(r - t, r, 80),
    material,
    [0, 0, z],
    false,
  );
}
function texture(size, draw) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  draw(canvas.getContext("2d"), size);
  const tex = new T.CanvasTexture(canvas);
  tex.colorSpace = T.SRGBColorSpace;
  tex.anisotropy = 8;
  return tex;
}
function floor(scene) {
  const map = texture(2048, (g, n) => {
    const light = g.createRadialGradient(n / 2, n / 2, 10, n / 2, n / 2, 1100);
    light.addColorStop(0, "#343b44");
    light.addColorStop(0.6, "#252b32");
    light.addColorStop(1, "#161b20");
    g.fillStyle = light;
    g.fillRect(0, 0, n, n);
    for (let i = 0; i <= n; i += 32) {
      g.lineWidth = i % 128 === 0 ? 1.3 : 1;
      g.strokeStyle = i % 128 === 0 ? "#b9ccdf27" : "#b9ccdf10";
      g.beginPath();
      g.moveTo(i, 0);
      g.lineTo(i, n);
      g.moveTo(0, i);
      g.lineTo(n, i);
      g.stroke();
    }
    for (let i = 0; i < n; i += 128)
      for (let j = 0; j < n; j += 128) {
        g.fillStyle = "#adbccd66";
        g.fillRect(i - 4, j - 0.8, 8, 1.6);
        g.fillRect(i - 0.8, j - 4, 1.6, 8);
      }
    g.translate(n / 2 - 256, n / 2);
    g.strokeStyle = "#b7c2cd86";
    g.fillStyle = "#acb9c6a0";
    g.font = "500 11px monospace";
    g.textAlign = "center";
    for (let i = -1; i <= 11; i++) {
      const x = i * 64;
      if (i % 2 === 0) g.fillText(String(i * 50), x, 185);
      for (let j = 0; j < 10; j++)
        g.fillRect(x + j * 6.4, 159, 1.2, j === 0 ? 10 : j === 5 ? 6 : 3);
    }
    g.setLineDash([8, 7]);
    g.beginPath();
    g.moveTo(68, 0);
    g.lineTo(720, 0);
    g.stroke();
    g.setLineDash([]);
    g.lineWidth = 1.5;
    for (let x of [-92, 732])
      for (let y of [-146, 146]) {
        g.beginPath();
        g.moveTo(x - Math.sign(x) * 22, y);
        g.lineTo(x, y);
        g.lineTo(x, y - Math.sign(y) * 22);
        g.stroke();
      }
    g.lineWidth = 1.2;
    g.strokeStyle = "#c1ced76e";
    g.beginPath();
    g.arc(0, 0, 89, 0, Math.PI * 2);
    g.stroke();
    g.lineWidth = 2;
    g.beginPath();
    g.arc(0, 0, 84, -0.5, 0.5);
    g.stroke();
    g.resetTransform();
    const fade = g.createRadialGradient(
      n / 2,
      n / 2,
      550,
      n / 2,
      n / 2,
      n / 2 - 10,
    );
    fade.addColorStop(0, "#14191e00");
    fade.addColorStop(1, "#14191eff");
    g.fillStyle = fade;
    g.fillRect(0, 0, n, n);
  });
  const ground = object(
    scene,
    new T.PlaneGeometry(1.6, 1.6),
    new T.MeshStandardMaterial({ map, roughness: 0.92, metalness: 0.05 }),
    [0.2, 0, -0.00255],
    false,
  );
  ground.scale.set(2, 2, 1);
  const uv = ground.geometry.getAttribute("uv");
  for (let i = 0; i < uv.count; i++)
    uv.setXY(i, uv.getX(i) * 2 - 0.5, uv.getY(i) * 2 - 0.5);
  ground.receiveShadow = true;
  const contact = texture(256, (g, n) => {
    const shade = g.createRadialGradient(128, 128, 0, 128, 128, 128);
    shade.addColorStop(0, "#000e");
    shade.addColorStop(0.55, "#0007");
    shade.addColorStop(1, "#0000");
    g.fillStyle = shade;
    g.fillRect(0, 0, n, n);
  });
  object(
    scene,
    new T.PlaneGeometry(0.19, 0.17),
    flat(0xffffff, { map: contact, transparent: true, depthWrite: false }),
    [0.013, 0, -0.0024],
    false,
  );
  return contact;
}
function makeBox(scene) {
  const b = group(scene),
    edge = coat(0xb3e843, 0.22, 0.3),
    lip = flat(lime),
    inner = coat(0x5d8124, 0, 0.9);
  // Normalized unit footprint. Per-target scaling is in millimetres.
  box(b, [1, 1, 0.0018], [0, 0, -0.0015], inner);
  for (let i of [-1, 1]) {
    box(b, [1.09, 0.045, 0.014], [0, i * 0.5225, 0.0047], edge);
    box(b, [0.045, 1, 0.014], [i * 0.5225, 0, 0.0047], edge);
    box(b, [1.09, 0.045, 0.001], [0, i * 0.5225, 0.012], lip, false);
    box(b, [0.045, 1, 0.001], [i * 0.5225, 0, 0.012], lip, false);
    for (let j of [-1, 1]) {
      box(b, [0.23, 0.021, 0.0007], [i * 0.655, j * 0.77, -0.0015], lip, false);
      box(b, [0.021, 0.23, 0.0007], [i * 0.77, j * 0.655, -0.0015], lip, false);
    }
  }
  ring(b, 0.292, 0.017, 0.0002, lip);
  ring(b, 0.175, 0.014, 0.00025, lip);
  ring(b, 0.048, 0.048, 0.0003, lip);
  return b;
}

// Shared renderer and stock SO-101 display rig. Only static display assets
// are read. A standalone simulation can supply embedded copies instead.
async function modelFiles() {
  const asset=document.getElementById("mesh-data");
  const [parts,raw]=asset
    ? [JSON.parse(document.getElementById("joint-data").textContent),
        Uint8Array.from(atob(asset.textContent.trim()),c=>c.charCodeAt(0)).buffer]
    : await Promise.all([
        fetch("/assets/arm.json").then(r=>r.json()),
        fetch("/assets/arm.bin.gz").then(r=>r.arrayBuffer()),
      ]);
  const header=new Uint8Array(raw,0,2);
  if(header[0]===31 && header[1]===139){
    const stream=new Blob([raw]).stream().pipeThrough(new DecompressionStream("gzip"));
    return [parts,await new Response(stream).arrayBuffer()];
  }
  return [parts,raw];
}

export async function buildStage(canvas, soft=false) {
  const context = canvas.getContext("webgl2", {
    antialias: true,
    alpha: false,
    powerPreference: "low-power",
  });
  if (!context) return null;
  const renderer = new T.WebGLRenderer({
    canvas,
    context,
    antialias: true,
    alpha: false,
    powerPreference: "low-power",
  });
  renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = T.PCFShadowMap;
  const scene = new T.Scene(),
    camera = new T.PerspectiveCamera(26, 1, 0.01, 4);
  scene.background = new T.Color(0x191f25);
  scene.fog = new T.FogExp2(0x161a1f, 0.36);
  camera.up.set(0, 0, 1);
  const ambient = new T.HemisphereLight(0xe6efff, 0xc3cede, 1.28);
  ambient.position.set(0, 0, 0.5);
  scene.add(ambient);
  function light(x, y, z, color, power) {
    const l = new T.DirectionalLight(color, power);
    l.position.set(x, y, z);
    scene.add(l);
    return l;
  }
  const key = light(-0.24, -0.33, 0.82, 0xfff6e8, 2.55);
  key.target.position.set(0.19, 0, 0);
  scene.add(key.target);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  Object.assign(key.shadow.camera, {
    left: -0.59,
    right: 0.59,
    top: 0.52,
    bottom: -0.52,
    near: 0.03,
    far: 2,
  });
  key.shadow.bias = -0.00012;
  key.shadow.normalBias = 0.0006;
  key.shadow.radius = 3.5;
  light(0.1, 0.7, 0.46, 0xadcaff, 2.05);
  light(1, -1, 0.1, 0xb8ddff, 0.65);
  const shade = floor(scene);
  const [parts, bin] = await modelFiles();
  const rotors = [],
    white = coat(0xe5e9eb, 0.1, 0.43),
    dark = coat(0x1e2228, 0.34, 0.38);
  let root = scene;
  const cache = new Map();
  for (let part of parts) {
    if (part.xyz) {
      root = group(group(root, part));
      rotors.push(root);
    }
    for (const mesh of part.visuals) {
      // The cup scene supplies its own illustrative fingers and camera.
      if (soft && (part.name==="gripper" || part.name==="wrist_roll" && !mesh.motor)) continue;
      const [start, n, count] = mesh.mesh;
      if (!cache.has(start)) {
        const geo = new T.BufferGeometry();
        geo.setAttribute(
          "position",
          new T.BufferAttribute(new Float32Array(bin, start, n * 3), 3),
        );
        geo.setIndex(
          new T.BufferAttribute(new Uint16Array(bin, start + 12 * n, count), 1),
        );
        const shell = T.toCreasedNormals(geo, 0.61);
        cache.set(start, shell);
        geo.dispose();
      }
      object(group(root, mesh), cache.get(start), mesh.motor ? dark : white);
    }
  }
  return {scene,camera,renderer,rotors,shade};
}

export async function createScene(canvas, onMove) {
  const stage=await buildStage(canvas);
  if(!stage) return fallback(canvas,onMove);
  const {scene,camera,renderer,rotors,shade}=stage;
  const marker = makeBox(scene);
  const capsule = group(scene);
  const shell = coat(0xff6223, 0.06, 0.28);
  shell.emissive.setHex(0x782508);
  object(capsule, new T.CapsuleGeometry(0.0095, 0.013, 10, 24), shell);
  object(
    capsule,
    new T.CylinderGeometry(0.00965, 0.00965, 0.0032, 32),
    coat(0xffe6b9, 0.06, 0.25),
  );
  const shadow = object(
    scene,
    new T.PlaneGeometry(0.06, 0.044),
    flat(0xffffff, {
      map: shade,
      transparent: true,
      opacity: 0.68,
      depthWrite: false,
    }),
    [0, 0, 0.0006],
    false,
  );
  const trail = new T.Line(
    new T.BufferGeometry(),
    new T.LineDashedMaterial({
      color: 0xff9954,
      dashSize: 0.009,
      gapSize: 0.006,
      transparent: true,
      opacity: 0.92,
    }),
  );
  scene.add(trail);
  const trace = group(scene);
  let top = false,
    target,
    drag,
    animating = false,
    guide = true;
  const label = document.querySelector("#target-label");
  const ray = new T.Raycaster(),
    plane = new T.Plane(V(0, 0, 1), 0);
  function project(p) {
    const v = p.clone().project(camera);
    return [
      (v.x + 1) * 0.5 * canvas.clientWidth,
      (1 - v.y) * 0.5 * canvas.clientHeight,
    ];
  }
  function sticker() {
    const [x, y] = project(marker.position);
    label.style.left =
      x + (top ? 0 : Math.min(25, canvas.clientWidth * 0.04)) + "px";
    label.style.top = y - (top ? 34 : 30) + "px";
  }
  function draw() {
    if (canvas.clientWidth) {
      renderer.render(scene, camera);
      sticker();
    }
  }
  function resize() {
    const { clientWidth: w, clientHeight: h } = canvas;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    const anchor = top ? V(0.205, 0, 0.025) : V(0.203, 0, 0.103);
    const offset = top ? V(0, -0.001, 1) : V(0.31, -1, 0.51).normalize();
    const height = Math.max(
      top ? 0.38 : 0.46,
      (top ? 0.72 : 0.725) / camera.aspect,
    );
    const distance = height / (2 * Math.tan((Math.PI * camera.fov) / 360));
    camera.position.copy(anchor).addScaledVector(offset, distance);
    camera.lookAt(anchor);
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld();
    draw();
  }
  canvas.addEventListener("webglcontextrestored", () =>
    requestAnimationFrame(resize),
  );
  new ResizeObserver(resize).observe(canvas);
  function pose(q, opening = 0.26) {
    for (let i = 0; i < 5; i++) rotors[i].rotation.z = q[i];
    rotors[5].rotation.z = opening;
  }
  function held() {
    rotors[4].localToWorld(capsule.position.set(0.005, 0, -0.096));
    capsule.rotation.set(0.1, 0.16, 0.32);
  }
  function groundShadow() {
    shadow.position.x = capsule.position.x;
    shadow.position.y = capsule.position.y;
    shadow.material.opacity = clamp(
      0.67 - capsule.position.z * 2.45,
      0.08,
      0.62,
    );
  }
  function guidePath() {
    const a = capsule.position,
      b = marker.position;
    const points = Array.from({ length: 51 }, (_, i) => {
      const t = i / 50;
      const p = new T.Vector3().lerpVectors(a, b, t);
      p.z += 0.39 * t * (1 - t) + 0.008 * t;
      return p;
    });
    trail.geometry.dispose();
    trail.geometry = new T.BufferGeometry().setFromPoints(points);
    trail.computeLineDistances();
  }
  function idle(plan) {
    pose([(plan.aim * Math.PI) / 180, ...START.slice(1)]);
    held();
    groundShadow();
    trail.material.color.setHex(0xffb37d);
    trail.material.opacity = 0.84;
    trail.visible = guide;
    guidePath();
  }
  function boxAt(b) {
    marker.position.set(b.x / 1000, b.y / 1000, 0);
    marker.scale.set(b.depth / 1000, b.width / 1000, 1);
    label.querySelector("span").textContent = Math.round(b.x) + " mm";
    if (trail.visible) guidePath();
  }
  function update(state) {
    target = state.target;
    boxAt(target);
    if (!animating) {
      idle(state.plan);
      for (const child of [...trace.children]) {
        trace.remove(child);
        child.geometry.dispose();
        child.material.dispose();
      }
      const throws = state.records.filter(
        (x) => x.round === state.round && x.point && x.plan.kind === "throw",
      );
      for (const [idx, t] of throws.entries()) {
        const mark = ring(
          trace,
          0.005,
          0.0016,
          0.0007,
          flat(t.hit ? 0xd7fc9b : 0xff8755, {
            transparent: true,
            opacity: 0.38 + (0.6 * (idx + 1)) / throws.length,
          }),
        );
        mark.position.x = t.point[0] / 1000;
        mark.position.y = t.point[1] / 1000;
      }
    }
    draw();
  }
  function pointer(e) {
    const r = canvas.getBoundingClientRect();
    ray.setFromCamera(
      new T.Vector2(
        ((e.clientX - r.left) * 2) / r.width - 1,
        1 - ((e.clientY - r.top) * 2) / r.height,
      ),
      camera,
    );
    return ray.ray.intersectPlane(plane, V());
  }
  canvas.addEventListener("pointerdown", (e) => {
    if (animating || !target || e.button !== 0) return;
    const p = pointer(e);
    if (p && p.distanceTo(marker.position) < 0.066) {
      drag = { delta: marker.position.clone().sub(p), start: target };
      canvas.setPointerCapture(e.pointerId);
      canvas.style.cursor = "grabbing";
    }
  });
  canvas.addEventListener("pointermove", (e) => {
    const p = pointer(e);
    if (!p) return;
    if (!drag) {
      canvas.style.cursor =
        p.distanceTo(marker.position) < 0.066 ? "grab" : "default";
      return;
    }
    p.add(drag.delta);
    drag.next = {
      ...target,
      x: clamp(Math.round(1000 * p.x), 315, 450),
      y: clamp(Math.round(1000 * p.y), -75, 75),
    };
    boxAt(drag.next);
    draw();
  });
  canvas.addEventListener("pointerup", () => {
    if (!drag) return;
    const next = drag.next;
    drag = null;
    canvas.style.cursor = "grab";
    if (next && (next.x !== target.x || next.y !== target.y)) onMove(next);
  });
  canvas.addEventListener("pointercancel", () => {
    drag = null;
    boxAt(target);
    draw();
  });
  function play(m, quick = false) {
    animating = true;
    trail.visible = false;
    trail.material.color.setHex(0xff9047);
    trail.material.opacity = 1;
    const speed = quick ? 2.6 : 1.4;
    const airTime = Math.max(m.flight / speed, quick ? 0.32 : 0.69);
    const airStart = m.release / speed;
    // Slow the whole scene together during flight so a short fall is visible.
    // Rendering time alone changes. The trajectory and scored point stay fixed.
    function simTime(seconds) {
      if (seconds < airStart) return seconds * speed;
      if (seconds < airStart + airTime)
        return m.release + ((seconds - airStart) * m.flight) / airTime;
      return m.release + m.flight + (seconds - airStart - airTime) * speed;
    }
    const duration = Math.max(m.duration, m.release + m.flight);
    const begin = performance.now();
    const points = [];
    function frame(t) {
      const progress = ease(t / m.duration);
      const jaw = 0.26 + 0.78 * ease((t - m.crossing) / 0.13);
      pose(lerp(m.start, m.finish, progress), jaw);
      if (t < m.release) held();
      else {
        const u = clamp(t - m.release, 0, m.flight);
        const [x, y, z] = m.origin.map((v, i) => v + u * m.velocity[i]);
        capsule.position.set(x, y, z - 4.905 * u * u);
        capsule.rotation.set(0.1 + u * 5, 0.16, 0.32 + u * 6);
      }
      groundShadow();
      const moved =
        !points.length || points.at(-1).distanceTo(capsule.position) > 0.0003;
      if (moved) {
        points.push(capsule.position.clone());
      }
      if (moved && points.length > 1) {
        trail.visible = true;
        trail.geometry.dispose();
        trail.geometry = new T.BufferGeometry().setFromPoints(points);
        trail.computeLineDistances();
      }
      draw();
    }
    return new Promise((resolve) => {
      function tick(now) {
        const t = simTime(Math.max(0, (now - begin) / 1000));
        frame(Math.min(duration, t));
        if (t < duration) requestAnimationFrame(tick);
        else
          setTimeout(
            () => {
              animating = false;
              resolve();
            },
            quick ? 170 : 490,
          );
      }
      requestAnimationFrame(tick);
    });
  }
  resize();
  return {
    update,
    play,
    setTop(v) {
      top = v;
      resize();
    },
    setGuide(v) {
      guide = v;
      trail.visible = v;
      draw();
    },
  };
}

// Some kiosk browsers have GPU acceleration disabled. Keep the scoring lane usable.
function fallback(canvas, onMove) {
  const c = canvas.getContext("2d");
  let state;
  function draw(ball) {
    if (!state) return;
    canvas.width = 1200;
    canvas.height = 640;
    c.fillStyle = "#242931";
    c.fillRect(0, 0, 1200, 640);
    c.strokeStyle = "#394049";
    for (let i = 0; i < 1200; i += 40) {
      c.beginPath();
      c.moveTo(i, 0);
      c.lineTo(i, 640);
      c.moveTo(0, i);
      c.lineTo(1200, i);
      c.stroke();
    }
    const t = state.target,
      x = 190 + t.x * 1.8,
      y = 320 - t.y * 1.8;
    c.lineWidth = 5;
    c.strokeStyle = "#befe54";
    c.strokeRect(
      x - t.depth * 0.9,
      y - t.width * 0.9,
      t.depth * 1.8,
      t.width * 1.8,
    );
    c.beginPath();
    c.arc(x, y, 22, 0, Math.PI * 2);
    c.stroke();
    c.strokeStyle = "#d5dadf";
    c.lineWidth = 42;
    c.lineCap = "round";
    c.beginPath();
    c.moveTo(190, 320);
    c.lineTo(567, 320);
    c.stroke();
    for (let p of [
      [190, 320, 75],
      [343, 320, 48],
      [557, 320, 41],
    ]) {
      c.fillStyle = "#202631";
      c.beginPath();
      c.arc(...p, 0, 2 * Math.PI);
      c.strokeStyle = "#b8c3cd";
      c.lineWidth = 14;
      c.fill();
      c.stroke();
    }
    for (let r of state.records.filter((r) => r.round === state.round)) {
      c.fillStyle = r.hit ? "#c3fa50" : "#fa8c51";
      c.beginPath();
      c.arc(190 + r.point[0] * 1.8, 320 - r.point[1] * 1.8, 7, 0, 2 * Math.PI);
      c.fill();
    }
    c.fillStyle = "#ff632e";
    c.beginPath();
    c.arc(...(ball || [634, 320]), 18, 0, Math.PI * 2);
    c.fill();
    const label = document.querySelector("#target-label");
    label.style.left = x / 12 + "%";
    label.style.top = (y - 77) / 6.4 + "%";
    label.querySelector("span").textContent = t.x + " mm";
  }
  canvas.addEventListener("click", (e) =>
    onMove({
      ...state.target,
      x: clamp(
        Math.round(((e.offsetX * 1200) / canvas.clientWidth - 190) / 1.8),
        315,
        450,
      ),
      y: clamp(
        Math.round((320 - (e.offsetY * 640) / canvas.clientHeight) / 1.8),
        -75,
        75,
      ),
    }),
  );
  document.querySelector("#view-controls").hidden = true;
  document.querySelector("#drag-tip").textContent =
    "Click the mat to move the box";
  return {
    update(s) {
      state = s;
      draw();
    },
    async play(m) {
      for (let i = 1; i <= 24; i++) {
        draw(
          lerp(
            [634, 320],
            [190 + 1.8 * m.landing[0], 320 - 1.8 * m.landing[1]],
            i / 24,
          ),
        );
        await new Promise((r) => setTimeout(r, 24));
      }
    },
  };
}
