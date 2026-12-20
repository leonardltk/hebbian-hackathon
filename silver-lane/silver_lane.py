"""Read the assigned desk via RUA Cloud. The optional viewer includes live controls."""

import argparse
import os
import re
import stat
from pathlib import Path

ROOT = Path(__file__).resolve().parent
API = "https://api.hebbianrobotics.com"
ROBOT = os.environ.get("SILVER_ROBOT", "").strip()
ARM_ID = os.environ.get("SILVER_ARM_ID", "").strip()
ROLE = os.environ.get("SILVER_ROLE", "").strip()
CAMERA = os.environ.get("SILVER_CAMERA", "").strip()
WORKSPACE = os.environ.get("SILVER_WORKSPACE", "").strip()
SERIAL = os.environ.get("SILVER_SERIAL", "").strip()
INVENTORY = os.environ.get("SILVER_INVENTORY", "").strip()


def read_token():
    """Only accept the single raw RUA Cloud account token in our private file."""
    if not all((ROBOT, ARM_ID, ROLE, CAMERA, WORKSPACE, SERIAL, INVENTORY)):
        raise SystemExit("Configure the Silver Lane assignment first. See ARM.md.")
    try:
        fd = os.open(ROOT / ".env", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        raise SystemExit("Cannot open the project's private .env file.") from None
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.geteuid()
            or info.st_mode & 0o077
            or info.st_nlink != 1
        ):
            raise SystemExit("Use an owned, private .env file with permissions 600.")
        token = stream.read(1025)
    if len(token) > 1024 or not re.fullmatch(
        rb"rua_cloud_account_[0-9a-fA-F]{64}", token.strip()
    ):
        raise SystemExit("Expected one raw Hebbian RUA Cloud account token in .env.")
    return token.strip().decode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--viewer", action="store_true", help="open the local viewer with controls"
    )
    args = parser.parse_args()
    env = dict(os.environ, RUA_API_URL=API, RUA_API_TOKEN=read_token())
    env.pop("RUA_ROBOT", None)
    env.pop("RUA_CONNECTION", None)
    if args.viewer:
        command = [str(ROOT / "arm-viewer"), ROBOT, ARM_ID]
    else:
        command = [
            str(ROOT / "arm-check"),
            "--workspace",
            "Silver Lane",
            "--robot",
            ROBOT,
            "--arm",
            ARM_ID,
        ]
    os.execve(command[0], command, env)


if __name__ == "__main__":
    main()
