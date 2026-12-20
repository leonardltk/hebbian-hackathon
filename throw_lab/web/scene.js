import * as THREE from "three";
import { OrbitControls } from "/OrbitControls.js";

// MuJoCo uses Z up and stores quaternions as [w, x, y, z].
export function createScene(canvas, model, onDrop) {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color("#f4f2ee");
  scene.fog = new THREE.Fog("#f4f2ee", 2.3, 5);
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.25;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;

  const camera = new THREE.PerspectiveCamera(36, 1, 0.005, 12);
  camera.up.set(0, 0, 1);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.12;
  controls.minDistance = 0.35;
  controls.maxDistance = 2.8;
  controls.maxPolarAngle = Math.PI / 2 - 0.025;
  controls.screenSpacePanning = true;
  const focus = new THREE.Vector3(0.19, 0.035, 0.145);
  let overhead = false;
  let width = 0;
  let height = 0;
  let pending = false;
  function invalidate() {
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => {
      pending = false;
      // A change during damping schedules the next frame, then the scene rests.
      controls.update();
      renderer.render(scene, camera);
    });
  }
  controls.addEventListener("change", invalidate);
  canvas.addEventListener("webglcontextrestored", invalidate);

  scene.add(new THREE.HemisphereLight("#fffaf1", "#b7b3a7", 2.5));
  const key = new THREE.DirectionalLight("#fff7e6", 3.3);
  key.position.set(-0.35, -0.5, 1.6);
  key.target.position.set(0.18, 0, 0);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  Object.assign(key.shadow.camera, {
    left: -0.8,
    right: 0.8,
    top: 0.8,
    bottom: -0.8,
    near: 0.1,
    far: 3,
  });
  key.shadow.normalBias = 0.001;
  key.shadow.bias = -0.0001;
  key.shadow.radius = 4;
  scene.add(key, key.target);
  const fill = new THREE.DirectionalLight("#eff8ff", 1.1);
  fill.position.set(0.8, 0.5, 0.6);
  scene.add(fill);

  const floor = new THREE.Mesh(
    new THREE.PlaneGeometry(200, 200),
    new THREE.MeshStandardMaterial({ color: "#efede6", roughness: 1 }),
  );
  floor.position.z = -0.001;
  floor.receiveShadow = true;
  scene.add(floor);

  // A measured 50 mm grid, with a quieter subdivision between 250 mm lines.
  for (const major of [false, true]) {
    const points = [];
    for (let i = -30; i <= 30; i++) {
      if ((i % 5 === 0) !== major) continue;
      const n = i * 0.05;
      points.push(n, -1.5, 0.0002, n, 1.5, 0.0002);
      points.push(-1.5, n, 0.0002, 1.5, n, 0.0002);
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute(
      "position",
      new THREE.Float32BufferAttribute(points, 3),
    );
    scene.add(
      new THREE.LineSegments(
        geometry,
        new THREE.LineBasicMaterial({
          color: major ? "#c9c5b9" : "#dbd7cd",
          transparent: true,
          opacity: major ? 0.6 : 0.55,
        }),
      ),
    );
  }

  const gold = new THREE.MeshStandardMaterial({
    color: "#efbd20",
    roughness: 0.43,
    metalness: 0.12,
  });
  const charcoal = new THREE.MeshStandardMaterial({
    color: "#30332f",
    roughness: 0.54,
    metalness: 0.16,
  });
  const rubber = new THREE.MeshStandardMaterial({
    color: "#454943",
    roughness: 0.9,
  });
  const bodies = new Map();
  function body(id) {
    if (!bodies.has(id)) {
      const group = new THREE.Group();
      // Hide unposed geometry until the first recorded frame arrives.
      group.visible = false;
      bodies.set(id, group);
      scene.add(group);
    }
    return bodies.get(id);
  }
  function decode(encoded, Type) {
    const bytes = Uint8Array.from(atob(encoded), (c) => c.charCodeAt(0));
    return new Type(bytes.buffer);
  }
  const geometries = model.meshes.map((mesh) => {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute(
      "position",
      new THREE.BufferAttribute(decode(mesh.points, Float32Array), 3),
    );
    geometry.setIndex(
      new THREE.BufferAttribute(decode(mesh.indices, Uint32Array), 1),
    );
    geometry.computeVertexNormals();
    geometry.computeBoundingSphere();
    return geometry;
  });
  for (const part of model.parts) {
    const name = model.meshes[part.mesh]?.name || "";
    let geometry = geometries[part.mesh];
    // The wrist camera board is the model's only non-mesh robot geom.
    if (!geometry)
      geometry = new THREE.BoxGeometry(...part.size.map((n) => 2 * n));
    const material = /finger/.test(name)
      ? rubber
      : /sts3215|^body$|camera|moving_carrier/.test(name) || part.mesh < 0
        ? charcoal
        : gold;
    const mesh = new THREE.Mesh(geometry, material);
    mesh.position.fromArray(part.pos);
    mesh.quaternion.set(part.q[1], part.q[2], part.q[3], part.q[0]);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    body(part.body).add(mesh);
  }

  const cup = new THREE.Group();
  scene.add(cup);
  const radius = model.radius;
  const cupHeight = model.height;
  const teal = new THREE.MeshStandardMaterial({
    color: "#00796c",
    roughness: 0.32,
    metalness: 0.12,
  });
  const glass = new THREE.MeshStandardMaterial({
    color: "#159f8d",
    roughness: 0.25,
    metalness: 0,
    transparent: true,
    opacity: 0.24,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const wall = new THREE.Mesh(
    new THREE.CylinderGeometry(
      radius + 0.0015,
      radius + 0.0015,
      cupHeight - 0.004,
      80,
      1,
      true,
    ),
    glass,
  );
  wall.rotation.x = Math.PI / 2;
  wall.position.z = cupHeight / 2 + 0.002;
  wall.renderOrder = 3;
  cup.add(wall);
  const base = new THREE.Mesh(
    new THREE.CylinderGeometry(radius + 0.003, radius + 0.003, 0.004, 80),
    teal,
  );
  base.rotation.x = Math.PI / 2;
  base.position.z = 0.002;
  base.castShadow = true;
  base.receiveShadow = true;
  cup.add(base);
  const rim = new THREE.Mesh(
    new THREE.TorusGeometry(radius + 0.0015, 0.002, 12, 96),
    teal,
  );
  rim.position.z = cupHeight;
  rim.castShadow = true;
  cup.add(rim);
  const bottomRing = new THREE.Mesh(
    new THREE.TorusGeometry(radius + 0.0015, 0.001, 8, 80),
    teal,
  );
  bottomRing.position.z = 0.005;
  cup.add(bottomRing);
  const targetRing = new THREE.Mesh(
    new THREE.RingGeometry(radius + 0.014, radius + 0.015, 96),
    new THREE.MeshBasicMaterial({
      color: "#00796c",
      transparent: true,
      opacity: 0.35,
      side: THREE.DoubleSide,
    }),
  );
  targetRing.position.z = 0.0006;
  cup.add(targetRing);

  const prop = body(model.prop);
  const pill = new THREE.Mesh(
    new THREE.CapsuleGeometry(model.propRadius, model.halfLength * 2, 8, 20),
    new THREE.MeshStandardMaterial({
      color: "#ed4e25",
      roughness: 0.36,
      metalness: 0.03,
    }),
  );
  // Three's capsule points along Y. The MuJoCo geom's local rotation maps Z to -Y.
  pill.castShadow = true;
  prop.add(pill);
  const band = new THREE.Mesh(
    new THREE.TorusGeometry(model.propRadius + 0.0001, 0.00045, 6, 24),
    new THREE.MeshStandardMaterial({ color: "#ffac7e", roughness: 0.65 }),
  );
  band.rotation.x = Math.PI / 2;
  prop.add(band);

  let trailCapacity = 256;
  const trailGeometry = new THREE.BufferGeometry();
  let trailPositions = new Float32Array(trailCapacity * 3);
  let trailColors = new Float32Array(trailCapacity * 3);
  function allocateTrail() {
    trailGeometry.setAttribute(
      "position",
      new THREE.BufferAttribute(trailPositions, 3).setUsage(
        THREE.DynamicDrawUsage,
      ),
    );
    trailGeometry.setAttribute(
      "color",
      new THREE.BufferAttribute(trailColors, 3).setUsage(
        THREE.DynamicDrawUsage,
      ),
    );
    trailGeometry.setDrawRange(0, 0);
  }
  allocateTrail();
  const flight = new THREE.Line(
    trailGeometry,
    new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.9,
    }),
  );
  flight.frustumCulled = false;
  scene.add(flight);
  const trailStart = new THREE.Color("#e8cbb7");
  const trailEnd = new THREE.Color("#df4720");
  const color = new THREE.Color();

  function show(frame, trail = []) {
    if (frame) {
      for (const [id, group] of bodies) {
        const offset = (id - 1) * 7;
        if (offset + 6 >= frame.length) continue;
        group.position.fromArray(frame, offset);
        group.quaternion.set(
          frame[offset + 4],
          frame[offset + 5],
          frame[offset + 6],
          frame[offset + 3],
        );
        group.visible = true;
      }
    }
    if (trail.length > trailCapacity) {
      trailCapacity = Math.max(trail.length, trailCapacity * 2);
      trailPositions = new Float32Array(trailCapacity * 3);
      trailColors = new Float32Array(trailCapacity * 3);
      allocateTrail();
    }
    for (let i = 0; i < trail.length; i++) {
      trailPositions.set(trail[i], i * 3);
      color.copy(trailStart).lerp(trailEnd, i / Math.max(1, trail.length - 1));
      color.toArray(trailColors, i * 3);
    }
    trailGeometry.attributes.position.needsUpdate = true;
    trailGeometry.attributes.color.needsUpdate = true;
    trailGeometry.setDrawRange(0, trail.length);
    invalidate();
  }

  function view(top) {
    overhead = Boolean(top);
    const aspect = Math.max(camera.aspect, 0.5);
    const distance = Math.max(1.08, 1.02 / aspect);
    controls.target.copy(focus);
    if (overhead) {
      controls.target.z = 0;
      camera.position.set(focus.x, focus.y - 0.0001, distance * 1.1);
    } else {
      camera.position
        .copy(focus)
        .add(
          new THREE.Vector3(0.72, -1.1, 0.85)
            .normalize()
            .multiplyScalar(distance),
        );
    }
    controls.update();
    invalidate();
  }
  function setTarget(x, y) {
    cup.position.set(
      THREE.MathUtils.clamp(x, 0.22, 0.46),
      THREE.MathUtils.clamp(y, -0.21, 0.3),
      0,
    );
    invalidate();
  }
  setTarget(0.27, 0.23);

  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  const dragPlane = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0);
  const intersection = new THREE.Vector3();
  const dragOffset = new THREE.Vector3();
  const dragStart = new THREE.Vector3();
  let dragPointer = null;
  // A generous invisible hit area makes the small cup usable on touch screens.
  const hitArea = new THREE.Mesh(
    new THREE.CylinderGeometry(
      radius + 0.015,
      radius + 0.015,
      cupHeight + 0.02,
      32,
    ),
    new THREE.MeshBasicMaterial({ visible: false }),
  );
  hitArea.rotation.x = Math.PI / 2;
  hitArea.position.z = cupHeight / 2;
  cup.add(hitArea);
  function pointRay(event) {
    const rect = canvas.getBoundingClientRect();
    pointer.set(
      ((event.clientX - rect.left) / rect.width) * 2 - 1,
      (-(event.clientY - rect.top) / rect.height) * 2 + 1,
    );
    scene.updateMatrixWorld(true);
    raycaster.setFromCamera(pointer, camera);
  }
  canvas.addEventListener(
    "pointerdown",
    (event) => {
      if (dragPointer !== null || event.button !== 0) return;
      pointRay(event);
      if (
        !raycaster.intersectObject(hitArea).length ||
        !raycaster.ray.intersectPlane(dragPlane, intersection)
      )
        return;
      event.preventDefault();
      event.stopImmediatePropagation();
      dragPointer = event.pointerId;
      dragStart.copy(cup.position);
      dragOffset.copy(cup.position).sub(intersection);
      controls.enabled = false;
      canvas.setPointerCapture(event.pointerId);
      canvas.style.cursor = "grabbing";
      targetRing.material.opacity = 0.8;
      invalidate();
    },
    { capture: true },
  );
  canvas.addEventListener(
    "pointermove",
    (event) => {
      pointRay(event);
      if (dragPointer === null) {
        canvas.style.cursor = raycaster.intersectObject(hitArea).length
          ? "move"
          : "grab";
        return;
      }
      if (event.pointerId !== dragPointer) return;
      event.preventDefault();
      event.stopImmediatePropagation();
      if (raycaster.ray.intersectPlane(dragPlane, intersection)) {
        intersection.add(dragOffset);
        setTarget(intersection.x, intersection.y);
      }
    },
    { capture: true },
  );
  function release(event) {
    if (event.pointerId !== dragPointer) return;
    event.stopImmediatePropagation();
    const cancelled =
      event.type === "pointercancel" || event.type === "lostpointercapture";
    dragPointer = null;
    controls.enabled = true;
    canvas.style.cursor = "grab";
    targetRing.material.opacity = 0.35;
    invalidate();
    if (canvas.hasPointerCapture(event.pointerId))
      canvas.releasePointerCapture(event.pointerId);
    if (cancelled) cup.position.copy(dragStart);
    else if (cup.position.distanceToSquared(dragStart) > 0.00000001)
      onDrop(cup.position.x, cup.position.y);
  }
  canvas.addEventListener("pointerup", release, { capture: true });
  canvas.addEventListener("pointercancel", release, { capture: true });
  canvas.addEventListener("lostpointercapture", release, { capture: true });

  function resize() {
    const rect = canvas.getBoundingClientRect();
    const nextWidth = Math.max(1, Math.round(rect.width));
    const nextHeight = Math.max(1, Math.round(rect.height));
    if (width === nextWidth && height === nextHeight) return;
    width = nextWidth;
    height = nextHeight;
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    view(overhead);
  }
  resize();
  const observer = new ResizeObserver(resize);
  observer.observe(canvas);
  return { show, view, setTarget };
}
