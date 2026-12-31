#!/usr/bin/env python3
"""Write docs/examples.html: the port's clips, playing in one offline page.

    scripts/upstream.sh oracle        # only for the sample route
    cargo build --release
    python3 scripts/examples.py

Every clip is what the release binary writes for the command shown beside it.
The page keeps joint positions, not rotations: this script walks the skeleton of
assets/rig.json once, so the page only has to draw.
"""
import array
import base64
import gzip
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from bench import ORACLE, SCENE, TARGET

ROOT = Path(__file__).resolve().parents[1]
RIG = json.loads((ROOT / "assets/rig.json").read_text(encoding="utf-8"))
ROUTE = json.loads((ORACLE / "docs/day1-route.json").read_text(encoding="utf-8"))
# id, title, arguments, recipe file. The titles are those of `--list`.
CLIPS = {
    "Gaits": [
        ("walk", "Walk", ["--example", "walk"], None),
        ("walk-left", "Walk, turning left", ["--example", "walk", "--seconds", "5", "--turn", "-72"], None),
        ("run", "Run", ["--example", "run"], None),
        ("run-right", "Run, turning right", ["--example", "run", "--seconds", "4.9", "--turn", "98"], None),
        ("sprint", "Sprint", ["--example", "sprint"], None),
    ],
    "Recipes": [
        ("route", "Route: walk, run, bend, stop", ["--route", "route.json"], ROUTE),
        ("scene", "Scene: walk, look, nod", ["--scene", "scene.json"], SCENE),
    ],
    "Bundled motions": [(name, title, ["--example", name], None) for name, title in [
        ("06-wave", "Turn and wave"), ("run-hello", "Wave on a run"), ("04-shoes", "Check a shoe"),
        ("sit", "Sit down"), ("raise-cup", "From low to high"), ("set-case", "Set it down"),
        ("tray-stop", "Steady a tray"), ("offer-left", "Offer with a left step"),
        ("chop-wrist", "Quick wrist chops"), ("open", "Turn to look"), ("align", "Turn and align"),
        ("forward", "Step forward"), ("back", "Step back"), ("left", "Step left"), ("right", "Step right"),
    ]],
}
# Points the skeleton lacks, fixed to a joint: where the head, nose and toes end.
TIPS = [("skull", "head", (0, .085, .012)), ("nose", "head", (0, .062, .118)),
        ("leftToeTip", "leftToes", (0, -.004, .055)), ("rightToeTip", "rightToes", (0, -.004, .055))]
MILLI, FINE = 1000, 4000  # steps per metre: the hips, and joints relative to them


def rotate(q, v):
    x, y, z, w = q
    a, b, c = v
    tx, ty, tz = 2 * (y * c - z * b), 2 * (z * a - x * c), 2 * (x * b - y * a)
    return a + w * tx + y * tz - z * ty, b + w * ty + z * tx - x * tz, c + w * tz + x * ty - y * tx


def multiply(p, q):
    x, y, z, w = p
    a, b, c, d = q
    return (w * a + x * d + y * c - z * b, w * b + y * d + z * a - x * c,
            w * c + z * d + x * b - y * a, w * d - x * a - y * b - z * c)


def positions(row):
    """World positions of the 51 joints and TIPS for one row of a clip."""
    rest, spot, turn, out = RIG["rest"], {}, {}, []
    for k, joint in enumerate(RIG["ids"]):
        q = row[3 + 4 * k:7 + 4 * k]
        size = math.sqrt(sum(c * c for c in q))
        q = tuple(c / size for c in q)
        parent = RIG["parent"][joint]
        if parent in spot:
            offset = [a - b for a, b in zip(rest[joint], rest[parent])]
            spot[joint] = tuple(a + b for a, b in zip(spot[parent], rotate(turn[parent], offset)))
            turn[joint] = multiply(turn[parent], q)
        else:
            assert k == 0, f"joint {joint} hangs from nothing"
            spot[joint], turn[joint] = tuple(row[:3]), q
        out.append(spot[joint])
    for _, base, offset in TIPS:
        joint = RIG["ids"][RIG["names"].index(base)]
        out.append(tuple(a + b for a, b in zip(spot[joint], rotate(turn[joint], offset))))
    return out


def pack(rows):
    """Differences between frames, column by column: small, and gzip likes them."""
    columns = list(zip(*rows))
    flat = array.array("h", (b - a for column in columns for a, b in zip((0, *column), column)))
    if sys.byteorder == "big":
        flat.byteswap()
    return base64.b64encode(gzip.compress(flat.tobytes(), 9, mtime=0)).decode()


def quantise(poses):
    rows = []
    for row in poses:
        hips, *others = positions(row)
        rows.append([round(c * MILLI) for c in hips]
                    + [round((c - h) * FINE) for point in others for c, h in zip(point, hips)])
    return rows


def prop(entry, step):
    rows = entry["xyz_xyzw"][::step]
    moving = any(row != rows[0] for row in rows)
    return dict(shape=entry["shape"], size=entry["parameter"], path=rows if moving else rows[:1])


def kitchen(setup):
    """The chopping clip's still objects, where upstream's viewer has them."""
    x, top, z, wide, deep, thick = setup["table"]
    bx, bz, bwide, bdeep = setup["boardLayout"]
    start, _, y, along, radius = setup["cyl"]
    end = min(setup["places"])  # what is left of the cucumber after the last cut
    level, lying = [0, 0, 0, 1], [0, 0, math.sqrt(.5), math.sqrt(.5)]
    return [dict(shape="table top", size=[wide, thick, deep], path=[[x, top - thick / 2, z, *level]]),
            dict(shape="board", size=[bwide, setup["top"] - top, bdeep], path=[[bx, (top + setup["top"]) / 2, bz, *level]]),
            dict(shape="cucumber", size=[radius, (end - start) / 2], path=[[(start + end) / 2, y, along, *lying]])]


def clip(folder, name, title, argv, recipe):
    if recipe:
        (folder / argv[1]).write_text(json.dumps(recipe), encoding="utf-8")
    out = "clip.json" if recipe else f"{name}.json"
    subprocess.run([TARGET / "ajian-motion", *argv, "--out", out], cwd=folder, check=True, capture_output=True)
    made = json.loads((folder / out).read_text(encoding="utf-8"))
    (folder / out).unlink()
    poses = made["poses"]
    # Thirty frames a second are plenty between drawn frames, a knife excepted.
    rate = (len(poses) - 1) / made["duration"]
    step = max(1, round(rate / (60 if "kitchen" in made else 30)))
    while (len(poses) - 1) % step:
        step -= 1
    rows = quantise(poses[::step])
    props = [prop(p, step if len(p["xyz_xyzw"]) == len(poses) else 1) for p in made.get("props", {}).values()]
    if "kitchen" in made:
        props += kitchen(made["kitchen"]["setup"])
    return dict(id=name, title=title, command=" ".join(["ajian-motion", *argv, "--out", out]),
                recipe=json.dumps(recipe, indent=1) if recipe else None, seconds=made["duration"],
                poses=len(poses), frames=len(rows), props=props, data=pack(rows))


def main():
    with tempfile.TemporaryDirectory(prefix="ajian_page_") as tmp:
        groups = [dict(title=title, clips=[clip(Path(tmp), *c) for c in clips]) for title, clips in CLIPS.items()]
    version = next(line.split('"')[1] for line in (ROOT / "Cargo.toml").read_text(encoding="utf-8").splitlines()
                   if line.startswith("version"))
    data = dict(version=version, joints=RIG["names"] + [t[0] for t in TIPS], milli=MILLI, fine=FINE, groups=groups)
    page = (ROOT / "scripts/examples.template.html").read_text(encoding="utf-8")
    text = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    assert page.count("/*DATA*/") == 1
    out = ROOT / "docs/examples.html"
    out.write_text(page.replace("/*DATA*/", text), encoding="utf-8")
    print(f"{out.relative_to(ROOT)}: {sum(len(g['clips']) for g in groups)} clips, {os.path.getsize(out) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
