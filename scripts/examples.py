#!/usr/bin/env python3
"""Write docs/examples.html: the port at work in one offline page.

    scripts/upstream.sh oracle                # only for the sample route
    cargo build --release && wasm/build.sh
    python3 scripts/examples.py

Gaits, routes and scenes are made in the page, by the engine as WebAssembly. The
bundled motions start from recorded clips too large to carry along, so they are
stored as the release binary writes them: joint positions, not rotations, which
this script works out by walking the skeleton of assets/rig.json.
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
WASM = ROOT / "wasm/target/wasm32-unknown-unknown/release/ajian_motion_wasm.wasm"
# The engine's limits and defaults: least, most, unless told otherwise.
GAITS = {kind: dict(speed=speed, seconds=[1.5, 9, seconds], turn=[-180, 180, 0], seed=[0, 2**32 - 1, 244])
         for kind, speed, seconds in [("walk", [.85, 1.48, 1.18], 4), ("run", [1.92, 4.05, 3.42], 4),
                                      ("sprint", [4.1, 6.2, 5.48], 5.4)]}
LIVE = [("walk", "Walk", "walk", {}), ("walk-left", "Walk, turning left", "walk", dict(seconds=5, turn=-72)),
        ("run", "Run", "run", {}), ("run-right", "Run, turning right", "run", dict(seconds=4.9, turn=98)),
        ("sprint", "Sprint", "sprint", {})]
RECIPES = [("route", "Route: walk, run, bend, stop", ROUTE), ("scene", "Scene: walk, look, nod", SCENE)]
# The titles are those of `--list`.
BUNDLED = [
    ("06-wave", "Turn and wave"), ("run-hello", "Wave on a run"), ("04-shoes", "Check a shoe"),
    ("sit", "Sit down"), ("raise-cup", "From low to high"), ("set-cup", "Set down a cup"),
    ("tray-stop", "Steady a tray"), ("offer-left", "Offer with a left step"),
    ("chop-wrist", "Quick wrist chops"), ("open", "Turn to look"), ("align", "Turn and align"),
    ("forward", "Step forward"), ("back", "Step back"), ("left", "Step left"), ("right", "Step right"),
]
# Points the skeleton lacks, fixed to a joint: where the head, nose and toes end.
TIPS = [("skull", "head", (0, .085, .012)), ("nose", "head", (0, .062, .118)),
        ("leftToeTip", "leftToes", (0, -.004, .055)), ("rightToeTip", "rightToes", (0, -.004, .055))]
# Every joint as its parent's place in the list, and where it sits from there.
BONES = []
for joint in RIG["ids"]:
    parent = RIG["parent"][joint]
    assert (parent in RIG["ids"]) == bool(BONES), f"joint {joint} hangs from nothing"
    BONES.append([RIG["ids"].index(parent), *(a - b for a, b in zip(RIG["rest"][joint], RIG["rest"][parent]))]
                 if BONES else [-1, 0, 0, 0])
TIPS = [(name, RIG["names"].index(base), offset) for name, base, offset in TIPS]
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
    spot, turn = [], []
    for k, (parent, *offset) in enumerate(BONES):
        q = row[3 + 4 * k:7 + 4 * k]
        size = math.sqrt(sum(c * c for c in q))
        q = tuple(c / size for c in q)
        if k:
            spot.append(tuple(a + b for a, b in zip(spot[parent], rotate(turn[parent], offset))))
            turn.append(multiply(turn[parent], q))
        else:
            spot.append(tuple(row[:3]))
            turn.append(q)
    return spot + [tuple(a + b for a, b in zip(spot[joint], rotate(turn[joint], offset)))
                   for _, joint, offset in TIPS]


def zipped(raw):
    return base64.b64encode(gzip.compress(raw, 9, mtime=0)).decode()


def pack(rows):
    """Differences between frames, column by column: small, and gzip likes them."""
    columns = list(zip(*rows))
    flat = array.array("h", (b - a for column in columns for a, b in zip((0, *column), column)))
    if sys.byteorder == "big":
        flat.byteswap()
    return zipped(flat.tobytes())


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
    size = assembly(entry) if entry["shape"] == "assembly" else entry["parameter"]
    return dict(shape=entry["shape"], size=size, path=rows if moving else rows[:1])


def assembly(entry):
    """The parts that 6.5 builds things from, as the page's boxes and cylinders, without the floor: it has its own."""
    assert all(min(row) == 1 for row in entry.get("scale", [])), "the page cannot hide or stretch a prop yet"
    return [["c" if "profile" in part else "b", part["c"], [side / 2 for side in part["size"]], part["rgb"],
             part.get("rot", [1, 0, 0, 0, 1, 0, 0, 0, 1])] for part in entry["parts"] if part["c"][1] > -.01
            or "scale" in entry]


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


def bundled(folder, name, title):
    argv, out = ["--example", name], f"{name}.json"
    subprocess.run([TARGET / "ajian-motion", *argv, "--out", out], cwd=folder, check=True, capture_output=True)
    made = json.loads((folder / out).read_text(encoding="utf-8"))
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
                seconds=made["duration"], frames=len(rows), props=props, data=pack(rows))


def gait(name, title, kind, asked):
    return dict(id=name, title=title, ask=dict(gait=kind, **{k: v[2] for k, v in GAITS[kind].items()} | asked))


def recipe(name, title, value):
    """An entry to a line, and the events of a scene too."""
    def lines(v, indent):
        return ("[\n" + ",\n".join(f"{indent}  {json.dumps(e)}" for e in v) + f"\n{indent}]"
                if isinstance(v, list) and isinstance(v[0], dict) else json.dumps(v))
    text = "{\n" + ",\n".join(f"  {json.dumps(k)}: {lines(v, '  ')}" for k, v in value.items()) + "\n}"
    assert json.loads(text) == value
    return dict(id=name, title=title, recipe=text, ask={name: value})


def main():
    engine = WASM.read_bytes()
    if str(Path.home()).encode() in engine:
        sys.exit(f"{WASM.name} names your home folder: build it with wasm/build.sh")
    with tempfile.TemporaryDirectory(prefix="ajian_page_") as tmp:
        groups = [dict(title="Gaits", clips=[gait(*c) for c in LIVE]),
                  dict(title="Recipes", clips=[recipe(*c) for c in RECIPES]),
                  dict(title="Bundled motions", clips=[bundled(Path(tmp), *c) for c in BUNDLED])]
    version = next(line.split('"')[1] for line in (ROOT / "Cargo.toml").read_text(encoding="utf-8").splitlines()
                   if line.startswith("version"))
    data = dict(version=version, joints=RIG["names"] + [t[0] for t in TIPS], bones=BONES,
                tips=[[joint, *offset] for _, joint, offset in TIPS], gaits=GAITS, milli=MILLI, fine=FINE, groups=groups)
    page = (ROOT / "scripts/examples.template.html").read_text(encoding="utf-8")
    for mark, text in {
        "/*DATA*/": json.dumps(data, separators=(",", ":")).replace("</", "<\\/"),
        "/*LOADER*/": (ROOT / "wasm/engine.js").read_text(encoding="utf-8"),
        "/*ENGINE*/": zipped(engine),
    }.items():
        assert page.count(mark) == 1
        page = page.replace(mark, text)
    out = ROOT / "docs/examples.html"
    out.write_text(page, encoding="utf-8")
    print(f"{out.relative_to(ROOT)}: {sum(len(g['clips']) for g in groups)} clips, {os.path.getsize(out) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
