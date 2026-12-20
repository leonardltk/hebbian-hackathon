"""Extract the licensed display meshes and joint origins for the browser rig."""

import gzip
import json
import shutil
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
SOURCE = BASE / ".rua-tools/rua/robots/so101"
DEST = BASE / "web/assets"


def origin(element):
    node = element.find("origin")
    return {k: [float(f) for f in node.get(k).split()] for k in ("xyz", "rpy")}


def main():
    robot = ET.parse(SOURCE / "robot.urdf")
    joints = [
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
        "gripper",
    ]
    parts = []
    data = bytearray()
    meshes = {}
    for i, name in enumerate(["base", *joints]):
        joint = robot.find(f"./joint[@name='{name}']")
        link = joint.find("child").get("link") if i else "base_link"
        part = {"name": name, "visuals": []}
        if i:
            part.update(origin(joint))
            part["limits"] = [
                float(joint.find("limit").get(k)) for k in ("lower", "upper")
            ]
        for visual in robot.find(f"./link[@name='{link}']").findall("visual"):
            file = visual.find("geometry/mesh").get("filename")
            if file not in meshes:
                stl = (SOURCE / file).read_bytes()
                # Native float32 vertices, de-duplicated, with uint16 triangle indices.
                points, ids = {}, []
                for tri in struct.iter_unpack("<12fH", stl[84:]):
                    for j in (3, 6, 9):
                        pos = tri[j : j + 3]
                        ids.append(points.setdefault(pos, len(points)))
                meshes[file] = [len(data), len(points), len(ids)]
                for point in points:
                    data.extend(struct.pack("<fff", *point))
                data.extend(struct.pack(f"<{len(ids)}H", *ids))
                data.extend(bytes(-len(data) % 4))
            part["visuals"].append(
                {
                    **origin(visual),
                    "motor": visual.find("material").get("name") == "sts3215",
                    "mesh": meshes[file],
                }
            )
        parts.append(part)
    (DEST / "arm.json").write_text(json.dumps(parts, separators=(",", ":")))
    (DEST / "arm.bin.gz").write_bytes(gzip.compress(data, mtime=0))
    shutil.copyfile(SOURCE / "LICENSE.txt", DEST / "so101-license.txt")
    shutil.copyfile(
        BASE / ".rua-tools/rua/node_modules/three/LICENSE", DEST / "three-license.txt"
    )


if __name__ == "__main__":
    main()
