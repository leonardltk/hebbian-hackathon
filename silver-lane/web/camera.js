import { plane, targetCorners, Tracker, sampleColour } from "./vision.js";
const Q = (id) => document.getElementById(id);
const CORNERS = ["near left", "far left", "far right", "near right"];
const round = (x) => Math.round(x * 10) / 10;

export class Camera {
  constructor(changed, save, report) {
    this.changed = changed;
    this.save = save;
    this.report = report;
    this.video = Q("video");
    this.canvas = Q("feed");
    this.ctx = this.canvas.getContext("2d");
    this.work = document.createElement("canvas");
    this.buffer = this.work.getContext("2d", { willReadFrequently: true });
    this.colour = [245, 100, 41];
    this.frames = [];
    this.points = [];
    this.tool = null;
    this.feedTime = -Infinity;
    this.serial = 0;
    this.sampled = false;
    this.recent = [];
    this.canvas.addEventListener("click", (e) => this.click(e).catch(report));
    navigator.mediaDevices?.addEventListener?.("devicechange", () =>
      this.devices().catch(report),
    );
    Q("device").onchange = () => this.start(Q("device").value).catch(report);
    Q("close-camera").onclick = () => this.close();
    Q("frame-index").oninput = (e) => this.showFrame(+e.target.value);
    Q("prev-frame").onclick = () => this.showFrame(this.index - 1);
    Q("next-frame").onclick = () => this.showFrame(this.index + 1);
    Q("colour").onclick = () => this.select("colour");
    Q("mark").onclick = () => this.select("box");
  }
  async devices() {
    if (!navigator.mediaDevices?.enumerateDevices) return [];
    const list = (await navigator.mediaDevices.enumerateDevices()).filter(
      (d) => d.kind === "videoinput",
    );
    Q("device").replaceChildren(
      ...list.map(
        (d, i) => new Option(d.label || "Camera " + (i + 1), d.deviceId),
      ),
    );
    const current = this.stream?.getVideoTracks()[0]?.getSettings().deviceId;
    if (current && list.some((device) => device.deviceId === current))
      Q("device").value = current;
    return list;
  }
  async start(id) {
    if (!navigator.mediaDevices?.getUserMedia)
      throw new Error(
        "Use Chrome or Safari on the laptop’s localhost address to enable the webcam.",
      );
    this.close(false);
    const capture = (deviceId) =>
      navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          ...(deviceId ? { deviceId: { exact: deviceId } } : {}),
          width: { ideal: 1280 },
          height: { ideal: 720 },
          frameRate: { ideal: 60 },
        },
      });
    try {
      this.stream = await capture(id);
      const devices = await this.devices();
      const usb = devices.find((x) =>
        /usb|webcam|logi|brio|external|c92[025]/i.test(x.label),
      );
      if (
        !id &&
        usb &&
        this.stream.getVideoTracks()[0].getSettings().deviceId !== usb.deviceId
      ) {
        for (const t of this.stream.getTracks()) t.stop();
        this.stream = await capture(usb.deviceId);
      }
      const stream = this.stream;
      stream.getVideoTracks()[0].onended = () => {
        if (this.stream === stream) {
          this.disconnected();
          this.report(
            new Error(
              "Camera disconnected. Check the USB cable and reopen the camera. Verify any buffered landing before scoring.",
            ),
          );
        }
      };
      this.video.srcObject = stream;
      await this.video.play();
      await this.devices();
      const w = Math.min(800, this.video.videoWidth);
      this.canvas.width = this.work.width = w;
      this.canvas.height = this.work.height = Math.round(
        (w * this.video.videoHeight) / this.video.videoWidth,
      );
      this.feedTime = -Infinity;
      this.confirmed = false;
      this.recent = [];
      this.rateStarted = performance.now();
      this.rateCount = this.serial;
      this.rateTimer = setInterval(() => this.showRate(), 600);
      this.showRate();
      const tick = (now, metadata) => {
        if (stream !== this.stream) return;
        const stamp = metadata?.mediaTime ?? this.video.currentTime;
        if (stamp !== this.lastStamp && this.video.readyState >= 2) {
          this.lastStamp = stamp;
          this.serial++;
          this.feedTime = performance.now();
          this.recent.push(this.feedTime);
          this.recent = this.recent.slice(-3);
          if (!this.reviewing) this.frame(now);
        }
        if (this.video.requestVideoFrameCallback)
          this.video.requestVideoFrameCallback(tick);
        else requestAnimationFrame(tick);
      };
      tick(performance.now());
      this.changed();
    } catch (e) {
      this.close();
      const reasons = {
        NotFoundError:
          "No webcam found. Plug it into this laptop and try again.",
        NotAllowedError:
          "Allow camera access for this address in your browser and macOS Privacy & Security.",
        NotReadableError:
          "The camera is busy. Close any other app using it, then try again.",
      };
      throw new Error(reasons[e.name] || e.message);
    }
  }
  disconnected() {
    if (!this.frames.length) return this.close();
    if (this.capturing) this.finish();
    this.stream = null;
    this.video.srcObject = null;
    this.feedTime = -Infinity;
    this.confirmed = false;
    this.lastStamp = null;
    clearInterval(this.rateTimer);
    this.showRate();
    this.changed();
  }
  close(notify = true) {
    clearInterval(this.rateTimer);
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
    this.video.srcObject = null;
    this.feedTime = -Infinity;
    this.confirmed = false;
    this.lastStamp = null;
    this.clear();
    this.tool = null;
    if (notify) this.changed();
  }
  get live() {
    const track = this.stream?.getVideoTracks()[0];
    return (
      !!track &&
      track.readyState === "live" &&
      !track.muted &&
      this.recent.length === 3 &&
      performance.now() - this.recent[0] < 650 &&
      performance.now() - this.feedTime < 450
    );
  }
  showRate() {
    const badge = Q("camera-rate"),
      now = performance.now();
    const frames = Math.round(
      ((this.serial - this.rateCount) * 1000) /
        Math.max(1, now - this.rateStarted),
    );
    this.rateStarted = now;
    this.rateCount = this.serial;
    badge.hidden = !!this.tool || this.reviewing;
    badge.textContent = this.live
      ? frames +
        " fps · " +
        this.video.videoWidth +
        " × " +
        this.video.videoHeight
      : "Waiting for frames";
    badge.classList.toggle("delayed", !this.live);
  }
  latest() {
    return this.live && this.capturing && !document.hidden
      ? { number: this.serial, age: performance.now() - this.feedTime }
      : null;
  }
  clear() {
    this.tracker = null;
    this.frames = [];
    this.proposal = null;
    this.settledSince = null;
    this.candidate = null;
    this.reviewing = false;
    this.capturing = false;
    this.blank = null;
    this.index = 0;
    this.points = [];
    this.tool = null;
    Q("review-film").hidden = true;
  }
  sync(s) {
    this.s = s;
    this.mat = s.calibration ? plane(s.calibration) : null;
    const active = !!this.stream || !!(this.reviewing && this.frames.length);
    Q("no-camera").hidden = active;
    Q("camera-surface").hidden = !active;
    for (const id of ["device", "colour", "mark", "mat"])
      Q(id).disabled =
        !!s.pending || this.capturing || (id === "mark" && !this.mat);
    Q("colour").title = "Click the prop to sample its colour";
    Q("close-camera").disabled = this.capturing || !!s.pending;
    this.hint();
  }
  hint() {
    let message;
    if (this.tool === "corners")
      message = `Tap the ${CORNERS[this.points.length]} corner from the arm’s viewpoint · ${this.points.length + 1}/4`;
    else if (this.tool === "box")
      message = this.points.length
        ? "Tap the opposite inside corner of the box"
        : "Tap one inside corner of the box";
    else if (this.tool === "colour")
      message =
        "Place one prop on the mat. Tap its coloured centre to sample it.";
    else if (this.capturing)
      message = "Recording on the laptop · Keep hands clear of the mat";
    else if (this.s?.pending)
      message = "Review the landing. Scrub back or tap to correct the point.";
    else if (!this.mat)
      message = "Measure the mat, then mark its four corners.";
    else if (!this.s.target)
      message = "Mark the box opening with two opposite corners.";
    else if (!this.confirmed)
      message =
        "Verify that all four corners and the box line up with the overlays.";
    else
      message = this.sampled
        ? (this.area ? "Prop colour and size sampled" : "Colour sampled only") +
          " · Clear the mat before recording"
        : "Mat calibrated · Tap Prop to sample its colour before the first attempt";
    Q("camera-instructions").textContent = message;
    Q("swatch").style.backgroundColor = "rgb(" + this.colour.join(",") + ")";
  }
  select(tool, dimensions = null) {
    if (this.s.pending || this.capturing) return;
    this.tool = this.tool === tool && tool !== "corners" ? null : tool;
    this.points = [];
    this.dimensions = dimensions;
    this.hint();
    this.changed();
  }
  async click(e) {
    if (this.capturing || this.saving) return;
    const rect = this.canvas.getBoundingClientRect();
    const p = [
      (e.clientX - rect.left) / rect.width,
      (e.clientY - rect.top) / rect.height,
    ];
    if (this.s.pending) {
      if (!this.mat?.inside(p))
        throw new Error(
          "Tap a landing inside the marked mat, or confirm in or out.",
        );
      this.proposal = {
        point: p,
        mm: this.mat.mm(p).map(round),
        source: "manual",
      };
      this.redraw();
      this.changed();
      return;
    }
    if (!this.tool) return;
    if (this.tool === "colour") {
      const image = this.snapshot();
      this.colour = sampleColour(image, p);
      this.area = this.mat
        ? new Tracker(image, this.mat, this.colour).read(
            image,
            performance.now(),
            p,
          )?.areaMM
        : null;
      this.sampled = true;
      this.tool = null;
    } else {
      if (this.tool === "box" && !this.mat.inside(p))
        throw new Error("Choose the box opening inside the calibrated mat.");
      this.points.push(p);
      if (this.tool === "corners" && this.points.length === 4) {
        const data = { ...this.dimensions, corners: this.points };
        this.saving = true;
        this.points = [];
        try {
          plane(data);
          await this.save("calibrate", data);
          this.tool = "box";
          this.confirmed = true;
        } finally {
          this.saving = false;
          this.hint();
        }
      } else if (this.tool === "box" && this.points.length === 2) {
        const [[x, y], [u, v]] = this.points.map(this.mat.mm);
        this.points = [];
        this.saving = true;
        try {
          if (Math.min(Math.abs(u - x), Math.abs(v - y)) < 10)
            throw new Error(
              "Select opposite inside corners at least 10 mm apart.",
            );
          await this.save("target", {
            target: {
              x: round((x + u) / 2),
              y: round((y + v) / 2),
              depth: round(Math.abs(u - x)),
              width: round(Math.abs(v - y)),
            },
          });
          this.tool = null;
        } finally {
          this.saving = false;
          this.hint();
        }
      }
    }
    this.hint();
    this.changed();
  }
  snapshot() {
    return this.buffer.getImageData(0, 0, this.work.width, this.work.height);
  }
  begin() {
    if (
      !this.live ||
      !this.confirmed ||
      !this.mat ||
      !this.s.target ||
      this.tool
    )
      throw new Error("Check the camera, mat, box and prop first.");
    this.clear();
    this.tracker = new Tracker(
      this.snapshot(),
      this.mat,
      this.colour,
      this.area,
    );
    this.capturing = true;
    this.started = performance.now();
    this.lastSample = -Infinity;
    this.hint();
  }
  frame(now) {
    this.buffer.drawImage(this.video, 0, 0, this.work.width, this.work.height);
    if (this.capturing && now - this.lastSample >= 30) {
      this.lastSample = now;
      const data = this.snapshot(),
        detection = this.tracker.read(data, now);
      const frame = { data, t: now - this.started, detection };
      // Preserve the arrival even if the cloud waits several seconds for a
      // final command result. Repeated settled frames add no flight detail.
      if (!detection?.settled) this.settledSince = null;
      else if (this.settledSince == null) this.settledSince = now;
      if (
        this.settledSince != null &&
        now - this.settledSince > 350 &&
        this.frames.length
      ) {
        this.frames[this.frames.length - 1] = frame;
      } else this.frames.push(frame);
      const max = Math.min(
        135,
        Math.max(12, Math.floor(110e6 / data.data.byteLength)),
      );
      if (this.frames.length > max) this.frames.shift();
      this.candidate = detection?.settled ? detection : null;
    }
    this.redraw();
  }
  finish() {
    if (this.reviewing) return;
    this.capturing = false;
    this.tracker = null;
    this.reviewing = true;
    if (this.frames.length) {
      this.index = this.frames.length - 1;
      Q("review-film").hidden = false;
      Q("frame-index").max = this.index;
      this.showFrame(this.index);
    }
    this.hint();
    this.changed();
  }
  showFrame(i) {
    if (!this.frames.length) return;
    this.index = Math.max(0, Math.min(i, this.frames.length - 1));
    const f = this.frames[this.index];
    const d = f.detection;
    // Only propose a stationary detection. A moving dot can be in mid-air.
    this.proposal = d?.settled
      ? { point: d.point, mm: d.mm.map(round), source: "tracking" }
      : null;
    Q("frame-index").value = this.index;
    Q("frame-time").textContent = "+" + (f.t / 1000).toFixed(2) + " s";
    this.redraw();
    this.changed();
  }
  redraw() {
    const g = this.ctx,
      { width: w, height: h } = this.canvas;
    if (this.reviewing && this.frames.length)
      g.putImageData(this.frames[this.index].data, 0, 0);
    else g.drawImage(this.work, 0, 0);
    const line = (points, col, closed = false, fill = null) => {
      g.beginPath();
      for (let [x, y] of points) g.lineTo(x * w, y * h);
      if (closed) g.closePath();
      if (fill) {
        g.fillStyle = fill;
        g.fill();
      }
      g.lineWidth = 2;
      g.strokeStyle = col;
      g.stroke();
    };
    const dot = ([x, y], c, r = 5) => {
      g.beginPath();
      g.arc(x * w, y * h, r, 0, Math.PI * 2);
      g.fillStyle = c;
      g.strokeStyle = "#14161a";
      g.lineWidth = 1.7;
      g.fill();
      g.stroke();
    };
    if (this.mat && this.tool !== "corners") {
      g.setLineDash([7, 5]);
      line(this.s.calibration.corners, "#e8edf6", true);
      g.setLineDash([]);
      if (this.s.target && this.tool !== "box") {
        line(
          targetCorners(this.s.target).map(this.mat.uv),
          "#c4fa59",
          true,
          "#c4fa5918",
        );
        dot(this.mat.uv([this.s.target.x, this.s.target.y]), "#c4fa59", 3);
      }
      for (const t of this.s.records.filter(
        (t) => t.round === this.s.round && t.point && t.plan.kind === "throw",
      ))
        dot(this.mat.uv(t.point), t.hit ? "#c4fa59" : "#ff9663", 3);
    }
    if (this.points.length) {
      line(this.points, "#c4fa59");
      for (const p of this.points) dot(p, "#c4fa59");
    }
    const pt =
      this.proposal?.point ||
      (this.capturing
        ? this.candidate?.point
        : this.frames[this.index]?.detection?.point);
    if (pt) {
      const [x, y] = pt;
      g.beginPath();
      g.arc(x * w, y * h, 14, 0, Math.PI * 2);
      g.lineWidth = 2;
      g.strokeStyle = this.proposal ? "#ff8548" : "#ffffff";
      g.stroke();
      dot(pt, "#ff8548", 3);
    }
  }
}
