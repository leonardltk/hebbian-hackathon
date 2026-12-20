"""Make a team-only source copy from a positive list of app files."""

import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / ".throw-again" / "Throw Again - App.zip"
FILES = {
    ".gitignore",
    "README.md",
    "ARM.md",
    "requirements.txt",
    "throw",
    "Throw Again.command",
    "arm-check",
    "arm-viewer",
    "silver_lane.py",
    # Only the view-only portion of the other team's work is needed.
    "cup_tracker/__init__.py",
    "cup_tracker/vision.py",
    "cup_tracker/feed.py",
    "cup_tracker/requirements.txt",
    "scripts/package_app.py",
    "scripts/package_study.py",
    "scripts/study_views.py",
    "scripts/pack_arm.py",
    "scripts/three.mjs",
    "web/app.js",
    "web/camera.js",
    "web/display.js",
    "web/scene.js",
    "web/cup.html",
    "web/cup.css",
    "web/cup.js",
    "web/cup-physics.js",
    "web/cup-session.js",
    "web/cup-motion.js",
    "web/cup-scene.js",
    "web/vision.js",
    "web/index.html",
    "web/objects.html",
    "web/objects.css",
    "web/objects.js",
    "web/object-scene.js",
    "web/object-model.js",
    "web/object-profile.js",
    "web/object-trace.js",
    "web/object-observations.js",
    "web/icon.svg",
    "web/style.css",
    "web/assets/NOTICE.txt",
    "web/assets/arm.bin.gz",
    "web/assets/arm.json",
    "web/assets/three.js",
    "web/assets/three-license.txt",
    "web/assets/so101-license.txt",
    "web/assets/geist.woff2",
    "web/assets/mono.woff2",
    "web/assets/geist-license.txt",
    "web/assets/mono-license.txt",
    "tests/__init__.py",
    "tests/arm_smoke.py",
    "tests/browser_smoke.py",
    "tests/transport_smoke.py",
    "tests/rig.py",
    "tests/test_arm.py",
    "tests/test_feedback.py",
    "tests/test_coach.py",
    "tests/vision.test.mjs",
    "tests/objects.test.mjs",
    "tests/cup.test.mjs",
    "tests/cup_smoke.py",
    "tests/test_study.py",
    "tests/study_smoke.py",
    "throwing/__init__.py",
    "throwing/coach.py",
    "throwing/lane.py",
    "throwing/learning.py",
    "throwing/physics.py",
    "throwing/robot.py",
    "throwing/server.py",
    "throwing/wrist.py",
}
CREDENTIAL = re.compile(rb"rua_cloud_account_[a-fA-F0-9]{64}|sk-[a-zA-Z0-9_-]{30,}")


def main():
    OUTPUT.parent.mkdir(mode=0o700, exist_ok=True)
    files = []
    for name in sorted(FILES):
        path = ROOT / name
        if (
            path.is_symlink()
            or not path.resolve().is_relative_to(ROOT)
            or not path.is_file()
        ):
            raise RuntimeError(f"Missing file or link {name}")
        if CREDENTIAL.search(path.read_bytes()):
            raise RuntimeError(f"Remove credentials before packaging {name}")
        files.append(path)
    temp = OUTPUT.with_suffix(".new")
    with ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=7) as package:
        for path in files:
            package.write(path, Path("Throw Again") / path.relative_to(ROOT))
    with ZipFile(temp) as package:
        if package.testzip() or any(
            CREDENTIAL.search(package.read(n)) for n in package.namelist()
        ):
            raise RuntimeError("Archive validation failed")
        if len(package.namelist()) != len(FILES):
            raise RuntimeError("Unexpected file count")
    temp.replace(OUTPUT)
    print(f"Verified {len(files)} files in {OUTPUT}")


if __name__ == "__main__":
    main()
