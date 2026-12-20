# Throw Again

Silver Lane’s 36-second concept film. Use the 1080p MP4 for presentation or the 720p MP4 for chat. Both have burned-in titles and an original stereo score.

## What the film shows

The first three tries are grip-and-release animations. For tries 4–8, a small scripted controller updates speed, release timing and direction from the previous landing error. The renderer estimates ball velocity from the animated gripper, applies gravity and scores the first point of contact against a target on a horizontal surface. A synthetic camera rounds the displacement to a pixel grid. The displayed 2 mm is an illustrative result of this idealised model.

The Codex, Astra 6.3 and Hebbian RUA sequence depicts the proposed application. No live model, camera, SDK control session or physical robot was used to make the throws. The rig poses are animation data and have no hardware validation. Code on screen is pseudocode.

## Editing and rebuilding

Use a Mac with Metal ray tracing, Command Line Tools, FFmpeg with libx264, Python 3.12, NumPy and Pillow. The renderer uses the stock SO-101 display meshes and URDF already present in `.rua-tools/rua/robots/so101`. The artwork uses Helvetica Neue and Menlo from macOS. Allow about 7 GB of temporary storage for uncompressed frames.

Run from this directory. The raw images are temporary. The export script also refreshes the cover in the parent directory.

```sh
D=/private/tmp/silver-lane-film
./build
python3 studio.py bake
python3 film.py master 14
"$D/light" studio.metal "$D/arm.dat" "$D/master.dat" "$D/master.rgb"
python3 sound.py
python3 export.py
cp "$D/throw-final.mp4" '../Throw Again - Silver Lane.mp4'
ffmpeg -i "$D/throw-final.mp4" -vf 'scale=1280:720:flags=lanczos' -c:v libx264 -crf 21 -preset fast -threads 7 -pix_fmt yuv420p -maxrate 2600k -bufsize 5M -c:a copy -movflags +faststart '../Throw Again - Compact.mp4'
```

For a visual check, run `python3 graphics.py` while the master frames are present. The contact sheet is `$D/type.jpg`. To check the simulated measurements, render eight independent overhead views, then locate the ball by its colour.

```sh
python3 check.py
"$D/light" studio.metal "$D/arm.dat" "$D/verify.dat" "$D/verify.rgb"
python3 check.py read
```

The original check found a maximum difference of 0.56 mm between the simulated distances and those measured from the separate renders. This only checks consistency inside the film.

## Credits

The Robot Studio, SO-ARM100 stock SO-101 geometry, upstream revision a758567c3978dfeefe282ede0500085a48fe8f78, distributed through Hebbian Robotics’ SO-101 assets with RUA 0.3.0. The source model is licensed under Apache 2.0. See the [asset notice](../.rua-tools/rua/node_modules/@hebbian/so101-model/NOTICE) and [licence](../.rua-tools/rua/robots/so101/LICENSE.txt). The film uses custom materials, lighting and animation.
