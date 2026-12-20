"""Render a recorded trial archive to MP4, with no connection to a robot."""

import argparse
import csv
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from ..physics import make_model
from .experiment import POLICIES
from .runner import target


def read_case(directory, xy, speed):
    report = json.loads((directory / "summary.json").read_text())
    config = report["config"]
    cases = [
        c
        for c in report["cases"]
        if (xy is None or tuple(c["target_mm"]) == xy)
        and (speed is None or c["speed_rad_s"] == speed)
    ]
    if len(cases) != 1:
        raise ValueError("Select one recorded case with --target and --speed")
    case = cases[0]
    if not case["replay"]:
        raise ValueError("This run omitted poses. Run a new experiment with --record.")
    archive = directory / case["replay"]
    if archive.resolve().parent != directory.resolve():
        raise ValueError("Expected a replay archive in the experiment directory")
    with (directory / "trials.csv").open(newline="") as stream:
        rows = {
            (r["mode"], int(r["attempt"])): r
            for r in csv.DictReader(stream)
            if int(r["seed"]) == config["start_seed"]
            and [int(r["case_x_mm"]), int(r["case_y_mm"])] == case["target_mm"]
            and float(r["speed_rad_s"]) == case["speed_rad_s"]
        }
    return config, rows, archive


def scene():
    m = make_model()
    m.vis.global_.offwidth, m.vis.global_.offheight = 960, 640
    m.vis.headlight.ambient[:] = 0.48
    m.vis.headlight.diffuse[:] = 0.73
    m.vis.headlight.specular[:] = 0.12
    m.geom_size[m.geom("table").id, :2] = 0
    m.site_rgba[:, 3] = 0
    m.vis.map.zfar = 25
    m.geom("table").rgba[:] = [0.89, 0.875, 0.83, 1]
    m.geom_rgba[m.geom_bodyid == m.body("target").id] = [0.025, 0.49, 0.43, 0.48]
    m.geom("bottom").rgba[:] = [0.02, 0.41, 0.36, 1]
    m.geom("pill").rgba[:] = [1, 0.14, 0.015, 1]
    for i, mesh in enumerate(m.geom_dataid):
        if mesh >= 0 and m.mesh(mesh).name in (
            "moving_carrier",
            "moving_finger",
            "camera_mount",
        ):
            m.geom_rgba[i] = [0.18, 0.19, 0.17, 1]
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    cam = mj.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 0.91, 120, -40
    cam.lookat[:] = [0.18, 0.025, 0.15]
    return m, d, cam


def pose(m, d, frame):
    """Apply recorded world transforms directly, including the actual cup and capsule."""
    if frame.shape != (m.nbody - 1, 7):
        raise ValueError("Recorded bodies do not match the SO-101 model")
    d.xpos[1:] = frame[:, :3]
    d.xquat[1:] = frame[:, 3:]
    for i in range(1, m.nbody):
        mj.mju_quat2Mat(d.xmat[i], d.xquat[i])
    mj.mj_camlight(m, d)
    q = np.empty(4)
    for i in range(1, m.ngeom):
        body = m.geom_bodyid[i]
        d.geom_xpos[i] = d.xpos[body] + d.xmat[body].reshape(3, 3) @ m.geom_pos[i]
        mj.mju_mulQuat(q, d.xquat[body], m.geom_quat[i])
        mj.mju_quat2Mat(d.geom_xmat[i], q)


def render(directory, xy, speed, mode, output, font_path):
    import imageio_ffmpeg
    from PIL import Image, ImageDraw, ImageFont

    config, rows, archive = read_case(directory, xy, speed)
    count = config["attempts"]
    if output.exists():
        raise ValueError("Choose a new MP4 path to preserve the existing recording")
    if mode == "compare":
        if count < 2:
            raise ValueError("Compare needs at least two throws")
        chapters = [
            ("practice", count, "Practice at the original cup"),
            ("feedback", 1, "Cup moved · repeat the practice swing"),
            ("feedback", 2, "Second throw · use the last observation"),
            ("transfer", 1, "Alternative first throw · apply practice calibration"),
        ]
    else:
        chapters = [
            (mode, i, f"{mode.title()} · throw {i} of {count}")
            for i in range(1, count + 1)
        ]
    m, d, cam = scene()
    title = ImageFont.truetype(font_path, 25)
    small = ImageFont.truetype(font_path, 17)
    ink, paper, teal, rust = "#292b28", "#fbfaf8", "#006b61", "#a33517"
    with (
        np.load(archive, allow_pickle=False) as frames,
        mj.Renderer(m, 640, 960) as renderer,
    ):
        for policy, attempt, _ in chapters:
            if f"{policy}_{attempt}" not in frames:
                raise ValueError(
                    f"No poses for {policy} throw {attempt}. Check trials.csv for the outcome."
                )
        video = imageio_ffmpeg.write_frames(
            str(output),
            (960, 640),
            fps=25,
            codec="libx264",
            quality=8,
            output_params=["-movflags", "+faststart"],
        )
        video.send(None)
        try:
            for policy, attempt, label in chapters:
                row = rows[policy, attempt]
                poses = frames[f"{policy}_{attempt}"]
                release = float(row["separation_s"] or math.inf)
                opening = float(row["open_waypoint_s"] or math.inf)
                x, y = (round(float(row[f"target_{axis}_m"]) * 1000) for axis in "xy")
                for i in [*range(0, len(poses) - 1, 4), len(poses) - 1]:
                    t = i / config["frame_hz"]
                    done = i == len(poses) - 1
                    pose(m, d, poses[i])
                    renderer.update_scene(d, camera=cam)
                    image = Image.fromarray(renderer.render())
                    draw = ImageDraw.Draw(image)
                    draw.rectangle((0, 0, 960, 73), fill=paper)
                    draw.text((24, 10), label, font=title, fill=ink)
                    draw.text(
                        (24, 44),
                        f"MuJoCo simulation   /   {config['scenario']}   /   seed {config['start_seed']}",
                        font=small,
                        fill=teal,
                    )
                    draw.text(
                        (932, 23),
                        f"Cup  ({x}, {y}) mm",
                        font=small,
                        anchor="ra",
                        fill=ink,
                    )
                    draw.rectangle((0, 568, 960, 640), fill=paper)
                    draw.text(
                        (24, 588),
                        f"Pan waypoint {math.degrees(float(row['pan_rad'])):+.1f}°     "
                        f"Wrist {math.degrees(float(row['wrist_rad'])):.1f}°     "
                        f"Speed cap {float(row['speed_rad_s']):g} rad/s",
                        font=small,
                        fill=ink,
                    )
                    phase = (
                        "Swing"
                        if t < opening
                        else "Opening"
                        if t < release
                        else "In flight"
                    )
                    if t >= release and poses[i, -1, 2] < 0.093:
                        phase = "Settling"
                    if done:
                        phase = row["outcome"].replace("_", " ").title()
                        if row["rim_error_m"]:
                            phase += f"  ·  {round(float(row['rim_error_m']) * 1000)} mm at rim"
                    color = rust if done and row["hit"] != "1" else teal
                    draw.text((932, 586), phase, font=title, fill=color, anchor="ra")
                    pixels = image.tobytes()
                    for _ in range(24 if done else 1):
                        video.send(pixels)
        finally:
            video.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--target", type=target)
    parser.add_argument("--speed", type=float)
    parser.add_argument(
        "--mode", choices=("compare", "practice", *POLICIES), default="compare"
    )
    parser.add_argument("--font", default="/System/Library/Fonts/Helvetica.ttc")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        render(
            args.directory, args.target, args.speed, args.mode, args.output, args.font
        )
    except (ValueError, OSError, ImportError) as exc:
        parser.error(str(exc))
    print(args.output)


if __name__ == "__main__":
    main()
