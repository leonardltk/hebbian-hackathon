"""Replay measured controller-driven poses, including static and slow-motion release."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .replay import scene


def render(folder, output, font):
    import imageio_ffmpeg
    from PIL import Image, ImageDraw, ImageFont

    if output.exists():
        raise ValueError("Choose a new output path")
    evidence = json.loads((folder / "audit.json").read_text())
    plan = json.loads((folder / "plan.json").read_text())
    with np.load(folder / "physics.npz", allow_pickle=False) as log:
        series = log["states"]
        names = list(log["stages"])

    def start(label):
        return int(np.flatnonzero(series[:, 1] == names.index(label))[0])

    def origin(label):
        with np.load(folder / f"{label}.npz", allow_pickle=False) as trace:
            return int(
                np.abs(series[:, 3:9] - trace["samples"][0, 7:13]).max(axis=1).argmin()
            )

    swing = origin("throw")
    drop = origin("drop")
    chapters = [
        (
            "Lift from the simulated rest",
            start("entry"),
            start("dry_prepare"),
            3,
            "Initial finger contact · verify the support at the bench",
        ),
        (
            "Empty-hand rehearsal",
            start("dry_swing"),
            start("dry_return"),
            1.5,
            "Same RUA waypoint as the loaded swing",
        ),
        (
            "Stationary release check",
            drop,
            start("static_return") - 1,
            1,
            "Scripted load · both fingers confirmed",
        ),
        (
            "One loaded swing",
            swing,
            start("empty_return") - 1,
            1,
            "0.50 rad/s cap · scripted load",
        ),
        (
            "Release in slow motion",
            swing + 1700,
            swing + 2460,
            0.125,
            "Jaw command to separation",
        ),
        (
            "Empty return to standby",
            start("empty_return"),
            start("complete") - 1,
            2,
            "Standby is a powered hold · shutdown path needs review",
        ),
    ]
    m, d, cam = scene()
    d.mocap_pos[0] = [*plan["target_m"], 0]
    ink, teal, paper, rust = "#1e2726", "#006b61", "#fbfaf8", "#b83d18"
    title = ImageFont.truetype(font, 25)
    sub = ImageFont.truetype(font, 18)
    small = ImageFont.truetype(font, 16)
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
        with mj.Renderer(m, 640, 960) as renderer:
            for number, (label, first, last, rate, note) in enumerate(chapters, 1):
                if number == 5:
                    cam.distance, cam.azimuth, cam.elevation = 0.41, 142, -22
                    cam.lookat[:] = [0.33, -0.045, 0.12]
                else:
                    cam.distance, cam.azimuth, cam.elevation = 0.91, 120, -40
                    cam.lookat[:] = [0.18, 0.025, 0.15]
                for i in [*range(first, last, round(rate * 40)), last]:
                    d.qpos[:] = series[i, 3:16]
                    mj.mj_forward(m, d)
                    renderer.update_scene(d, camera=cam)
                    image = Image.fromarray(renderer.render())
                    draw = ImageDraw.Draw(image)
                    draw.rectangle((0, 0, 960, 76), fill=paper)
                    draw.text(
                        (22, 10), f"{number:02d}    {label}", font=title, fill=ink
                    )
                    draw.text(
                        (22, 45),
                        "SO-101   /   RUA 0.3.0   /   MuJoCo simulation only",
                        font=small,
                        fill=teal,
                    )
                    draw.text(
                        (936, 21), f"{rate:g}×", font=title, anchor="ra", fill=ink
                    )
                    draw.rectangle((0, 570, 960, 640), fill=paper)
                    phase = ""
                    if number in (3, 4, 5):
                        info = evidence["drop" if number == 3 else "throw"]
                        t = (i - (drop if number == 3 else swing)) * 0.001
                        phase = (
                            "Held"
                            if t < info["jaw_command_s"]
                            else "Opening"
                            if t < info["separation_s"]
                            else "In flight"
                            if t < info["first_touch_s"]
                            else "Settling"
                        )
                        if t >= info["scored_s"] - 0.001:
                            phase = info["outcome"].title()
                        if number == 5:
                            note = f"Jaw command to separation    {info['jaw_to_separation_s'] * 1000:.0f} ms"
                        draw.text(
                            (934, 590),
                            f"{t:.3f} s    {phase}",
                            font=title,
                            anchor="ra",
                            fill=teal,
                        )
                    elif (
                        number == 1
                        and (i - first) * 0.001
                        < evidence["clearance"]["stages"]["entry"]["last_contact_s"]
                    ):
                        draw.text(
                            (934, 590),
                            "Table contact",
                            font=title,
                            anchor="ra",
                            fill=rust,
                        )
                    draw.text((24, 596), note, font=sub, fill=ink)
                    draw.rectangle(
                        (0, 568, round((i - first) / (last - first) * 959), 571),
                        fill=teal,
                    )
                    pixels = image.tobytes()
                    for _ in range(17 if i == last else 1):
                        video.send(pixels)
    finally:
        video.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--font", default="/System/Library/Fonts/Helvetica.ttc")
    args = parser.parse_args()
    render(args.directory, args.output, args.font)
    print(args.output)


if __name__ == "__main__":
    main()
