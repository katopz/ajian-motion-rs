#!/usr/bin/env python3
"""Differential sweep: the Rust port against the upstream engine.

Runs seeded random cases through upstream `motion.py` in-process and through
the port's binary, and compares output bytes, stdout, exit codes, warnings and
refusals.

    scripts/upstream.sh oracle    # upstream at the pin, and its Python, in .raw/
    cargo build --release --all-features
    .raw/ajian-venv/bin/python scripts/sweep.py air            # one feature's presets
    .raw/ajian-venv/bin/python scripts/sweep.py air jump       # one family
    .raw/ajian-venv/bin/python scripts/sweep.py air jump Spring  # some of it
    .raw/ajian-venv/bin/python scripts/sweep.py --set air 5    # 5 random `--set` of each preset
    cargo build --release --bins --examples
    .raw/ajian-venv/bin/python scripts/sweep.py 0 2000              # every lane
    .raw/ajian-venv/bin/python scripts/sweep.py scenes,check 0 500  # seeds of these lanes
    .raw/ajian-venv/bin/python scripts/sweep.py --pin       # -> tests/goldens/sweep.json
    .raw/ajian-venv/bin/python scripts/sweep.py --pin-vrm   # -> synthetic_vrm{0,1}.vrm, vrm_frames.npz

Lanes:

    scenes    timed scenes            hostile   the same with damaged JSON
    gestures  scenes with hand cues   cues      the same with damaged cues
    tracks    `--input` clips         check     `--check`: report and measurements
    gait      `--example` gaits with --speed --seconds --turn --seed
    route     `--route` recipes, valid and not
    legacy    `format::legacy_gait` against the 6.3.1 `gait()` below, on the
              current movement/ modules (the port's `legacy_gait` example binary)
    presets   `--find --show --describe`, and `--preset --generate --set` up to
              where the controller would start
    expanded  the 30 clips that 6.5.0 added, through `--check` and `--input`
    args      random command lines: usage errors match in full
    vrm       `--vrm` retargets

Node must be on PATH (upstream's reconstruction runtime). AJIAN_ORACLE,
AJIAN_BIN and AJIAN_LEGACY override the clone and the binaries, AJIAN_JOBS the
worker count. Verdicts:

    same      identical bytes
    refused   both refuse with the same exit code and message
    type      both refuse a value of the wrong JSON type; the wording is ours
    zero      equal numbers, but some 0.0 carries the other sign, from LAPACK
              rounding noise: eigh in the mean rotations (about 1 reconstruction
              in 1500), and the SVD by which scipy squares up the wave hand,
              whose digits then sit within noise of straight. A reconstruction
              starts from rounded rows, so the second shows only when a scene
              also walks
    near      `--vrm` frames within 1e-6: float32 of values that carry LAPACK and
              SuperLU rounding noise
    huge      a VRM node or a checked pose 1e30 m or more away, or a clip that
              long or short in seconds: the sides meet different infinities, or
              print LAPACK's rounding noise in full
    unported  a full-body controller: both take the request, the port then says
              that it lacks the controller, and upstream is stopped there too
    DIFF      different bytes, or only one side refused, or another message

The bytes depend on the numpy/scipy builds and the CPU: pins are for macOS
arm64 wheels (Accelerate).
"""
import contextlib
import io
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import traceback
import types
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import vrm_fixture

ROOT = Path(__file__).resolve().parents[1]
ORACLE = Path(os.environ.get("AJIAN_ORACLE", ROOT / ".raw/ajian-motion"))
BIN = os.environ.get("AJIAN_BIN", str(ROOT / "target/release/ajian-motion"))
LEGACY = os.environ.get("AJIAN_LEGACY", str(Path(BIN).parent / "examples/legacy_gait"))
GOLDENS = ROOT / "tests/goldens"
PINS = GOLDENS / "sweep.json"

SCENE_KINDS = "look nod shake bow shift squat wave arm rotate walk wave arm".split()
JOINTS = [2, 3, 4, 5, 6, 7, 8, 9, 32, 33, 34, 35]
FORMS = "auto point extent palm handle path landmark beat hold".split()
PURPOSES = "inform quiet reason ask offer contrast correct emphasize repair confirm search".split()
TOPICS = ["gate", "Gate ", "the  red box", "STRASSE", "Straße", "-", "价格", "Ἀθῆναι", "x" * 48]
BAD_CUES = ["", " ", "x" * 49, "POINT", "both", None, 0, 1, 1.01, -0.01, [], {}, True, "\u00a0", "ſ"]
CLIPS = ("run walk sprint 06-wave 04-shoes tray-stop run-hello raise-cup offer-left set-cup forward back left right "
         "open align sit chop-wrist").split()
EXPANDED = [e["id"] for e in json.loads((ORACLE / "examples/expanded/index.json").read_text("utf8"))]
LIBRARY = json.loads((ORACLE / "skills65/library.json").read_text("utf8"))
ON_DEMAND = json.loads((ORACLE / "skills65/inputs.json").read_text("utf8"))
INPUTS = sorted(ON_DEMAND)
RECIPES = {**json.loads((ORACLE / "skills65/presets.json").read_text("utf8")),
           **{k: v["recipe"] for k, v in json.loads((ORACLE / "skills65/compatibility.json").read_text("utf8")).items()},
           **{"@" + k: v for k, v in ON_DEMAND.items()}}
UNPORTED = "The full-body controllers of 6.5 are not ported yet. Generate this one with the original motion.py"
TURNS = [f"turns/{k}-{s}" for k in ("run", "sprint", "walk") for s in ("left", "right")]
HOSTILE = [None, True, "x", "1", -1, 0, 1e9, 0.0, -0.0, [], {}, 2, 3, 2.0, 1.5, 100, "left", "right", -0.3]


def event(r, kind, at, duration):
    def u(a, b):
        return round(r.uniform(a, b), r.choice([0, 1, 2]))

    side = r.choice(["left", "right"])
    args = {
        "look": lambda: dict(yaw=u(-60, 60), pitch=u(-15, 30), roll=u(-14, 14)),
        "nod": lambda: dict(amount=u(2, 20), cycles=r.randint(1, 2)),
        "shake": lambda: dict(amount=u(3, 25), cycles=r.randint(1, 2)),
        "bow": lambda: dict(amount=u(3, 34)),
        "shift": lambda: dict(side=side, amount=round(r.uniform(0, 0.06), 3)),
        "squat": lambda: dict(depth=round(r.uniform(0.06, 0.35), 2)),
        "wave": lambda: dict(side=side, cycles=r.choice([1, 1.5, 2]), size=round(r.uniform(0.1, 1), 2), yaw=u(-50, 50)),
        "arm": lambda: dict(side=side, lift=u(-20, 100), spread=u(0, 60), bend=u(0, 90), twist=u(-50, 50),
                            wrist=u(-30, 30), roll=u(-30, 30)),
        "rotate": lambda: dict(joint=r.choice(JOINTS), xyz=[u(-40, 40) for _ in "xyz"]),
        "walk": lambda: dict(count=max(2, round(duration / r.uniform(0.5, 0.85))),
                             stride=round(r.uniform(0.16, 0.5), 2), side=side),
    }[kind]()
    return dict(kind=kind, at=at, duration=duration, **args)


def scene(r):
    seconds = round(r.uniform(2.5, 9), r.choice([0, 1, 2, 3]))
    events = []
    for _ in range(r.randint(1, 4)):
        kind = r.choice(SCENE_KINDS)
        if kind == "walk" and any(e["kind"] == "walk" for e in events):
            continue
        duration = round(r.uniform(0.9, max(1.0, seconds - 0.8)), 2)
        at = round(r.uniform(0.25, max(0.26, seconds - duration - 0.3)), 2)
        events.append(event(r, kind, at, duration))
    return dict(label="x", seconds=seconds, events=events)


def gesture(r, seconds):
    """One hand cue: any subset of the options, over the whole range of each."""
    duration = round(r.uniform(0.86, r.choice([1.6, max(0.9, seconds * 0.7)])), r.choice([1, 2, 3]))
    at = round(r.uniform(0.02, max(0.03, seconds - duration - 0.02)), r.choice([0, 1, 2, 3])) or 0.01
    options = dict(
        form=r.choice(FORMS), purpose=r.choice(PURPOSES), side=r.choice(["auto", "left", "right"]),
        locus=r.choice(["unknown", "left", "right", "center"]),
        visibility=r.choice(["unknown", "visible", "visible", "hidden"]),
        knowledge=r.choice(["unknown", "new", "shared", "disputed"]),
        referent=r.choice(TOPICS), feature=r.choice(TOPICS),
        range=r.choice([0, 1, round(r.random(), 2), r.random()]),
        emphasis=r.choice([0, 1, round(r.random(), 2), r.random()]),
    )
    return dict(kind="gesture", at=at, duration=duration,
                **{k: v for k, v in options.items() if r.random() < 0.6})


def gesture_scene(r):
    """Hand cues among the other events; most scenes stay off the walk."""
    if r.random() < 0.5:
        doc = scene(r)
    else:
        doc = dict(label="x", seconds=round(r.uniform(2.5, 9), r.choice([0, 1, 2, 3])), events=[])
    if r.random() < 0.85:
        doc["events"] = [e for e in doc["events"] if e["kind"] != "walk"]
    for _ in range(r.randint(1, 5)):
        doc["events"].insert(r.randint(0, len(doc["events"])), gesture(r, doc["seconds"]))
    return doc


def mutate(r, doc):
    """Delete, extend or replace one random node."""
    paths = []

    def walk(x, path):
        keys = list(x) if isinstance(x, dict) else range(len(x)) if isinstance(x, list) else ()
        for k in keys:
            paths.append(path + [k])
            walk(x[k], path + [k])

    walk(doc, [])
    path = r.choice(paths)
    for k in path[:-1]:
        doc = doc[k]
    roll = r.random()
    if roll < 0.25:
        del doc[path[-1]]
    elif roll < 0.35 and isinstance(doc, dict):
        doc["extra"] = 1
    else:
        doc[path[-1]] = r.choice(HOSTILE)


def bundled(name):
    return json.loads((ORACLE / f"examples/{name}.json").read_text(encoding="utf-8"))


def track(r):
    """A bundled clip, re-gridded, truncated or damaged."""
    clip = bundled(r.choice(["sit", "align", "chop-wrist", "open"]))
    doc = {k: clip[k] for k in clip if k in ("duration", "poses", "props")}
    poses = doc["poses"]
    way = r.randrange(9)
    if way == 0:
        n = r.randint(3, 21)
        doc["grid"] = [0, *sorted(r.sample(range(1, 40), n - 2)), 40]
        doc["poses"] = [poses[round(i * (len(poses) - 1) / 40)] for i in doc["grid"]]
    elif way == 1:
        doc["grid"] = r.choice([[0, 20, 40], [0, 1, 40], [0, 40], [0, 20.0, 40], "x", [0, "a", 40], [], 5])
        doc["poses"] = poses[:3]
    elif way == 2:
        poses[r.randrange(len(poses))][r.randrange(207)] = r.choice([5.0, None, "x", 0.02, -0.3])
    elif way == 3:
        doc["duration"] = r.choice(HOSTILE + [0.1, 0.05, 30, 31, "2.5"])
    elif way == 4:
        doc["poses"] = poses[: r.randint(0, 4)]
    elif way == 5:
        poses[r.randrange(len(poses))].pop()
    elif way == 6:
        doc["poses"] = [[-v if i >= 3 else v for i, v in enumerate(q)] if r.random() < 0.4 else q for q in poses]
    elif way == 7:
        doc["duration"] = round(r.uniform(0.1, 30), 3)
        doc["poses"] = poses[:: r.randint(1, 9)]
    else:
        doc.pop(r.choice(list(doc)))
    return doc


def checked(r):
    """A clip for `--check`: a passage of a bundled one with a few faults."""
    clip = bundled(r.choice(CLIPS + TURNS + TURNS))
    doc = {k: clip[k] for k in clip if k in ("duration", "poses", "props")}
    poses, step = doc["poses"], doc["duration"] / (len(doc["poses"]) - 1)
    if r.random() < 0.6:
        n = r.choice([r.randint(9, 40), r.randint(9, len(poses))])
        at = r.randint(0, len(poses) - n) if n < len(poses) else 0
        poses, doc["duration"] = poses[at:at + n], round(step * (n - 1), r.choice([2, 4, 9]))
    if r.random() < 0.25:
        poses = poses[::r.randint(2, 3)]
    for _ in range(r.choice([0, 1, 1, 2, 3])):
        a = r.randrange(len(poses))
        b = min(len(poses), a + r.choice([1, 2, 5, 15, 60]))
        c, way, size = r.randrange(51), r.randrange(8), r.uniform(-1, 1)
        for i in range(a, b):
            q = poses[i]
            w = 3 + 4 * c
            if way == 0:
                q[r.randrange(3)] += 0.03 * size
            elif way == 1:
                q[1] += 0.12 * size * (i - a) / (b - a)
            elif way == 2:
                q[0] += 0.4 * size * (i - a) / (b - a)
            elif way == 3:
                q[w:w + 4] = [r.gauss(0, 1) for _ in "xyzw"]
            elif way == 4:
                q[w:w + 4] = [-v for v in q[w:w + 4]]
            elif way == 5:
                q[:3] = poses[a][:3]
            elif way == 6:
                q[w:w + 4] = poses[a][w:w + 4]
            else:
                q[w] += size
    if r.random() < 0.15:
        doc["duration"] = round(doc["duration"] * r.uniform(0.2, 3), 4)
    doc["poses"] = [[round(v, 6) for v in q] for q in poses]
    if r.random() < 0.15:
        way = r.randrange(8)
        if way == 0:
            doc["duration"] = r.choice(HOSTILE + [1e-320, 1e-200, 1e-90, 1e60, 1e308, "2.5", "inf", "nan"])
        elif way == 1:
            doc["poses"][r.randrange(len(poses))][r.randrange(207)] = r.choice(
                [None, "x", "0.5", True, [], 1e200, -1e160, 1e30])
        elif way == 2:
            doc["poses"] = doc["poses"][: r.randint(0, 9)]
        elif way == 3:
            doc["poses"][r.randrange(len(poses))].pop()
        elif way == 4:
            i, w = r.randrange(len(poses)), 3 + 4 * r.randrange(51)
            doc["poses"][i][w:w + 4] = [0, 0, 0, 0]
        elif way == 5:
            doc["props"] = r.choice(HOSTILE + [["b", "a"], ["a", 1], "ba", dict(b=1, a=2), [["a"]]])
        elif way == 6:
            doc["poses"] = r.choice(HOSTILE)
        else:
            doc.pop(r.choice(list(doc)))
    return doc


def recipe(r):
    """A route: levels of (m/s, seconds held) and optional headings."""
    levels, last, count = [], None, r.randint(2, r.choice([3, 6]))
    while len(levels) < count:
        speed = r.choice([0, round(r.uniform(0.8, 6.2), 2)])
        if last is None or abs(speed - last) > 0.03:
            levels.append([speed, round(r.uniform(0, r.choice([1.5, 4])), 2)])
            last = speed
    doc = dict(levels=levels)
    if r.random() < 0.7:
        fractions = sorted({round(r.random(), 2) for _ in range(r.randint(2, 6))})
        heading, turns = 0, []
        for f in fractions:
            turns.append([f, heading])
            heading += r.choice([0, round(r.uniform(-60, 60), r.choice([0, 1]))])
        doc["turns"] = turns
    if r.random() < 0.5:
        doc["seed"] = r.choice([0, 2**32 - 1, r.randrange(2**32)])
    if r.random() < 0.5:
        doc["lead"] = r.choice(["left", "right"])
    if r.random() < 0.5:
        doc["sharpness"] = r.choice([0, 1, round(r.random(), 3)])
    return doc


def number(r, lo, hi):
    return str(round(r.uniform(lo, hi), r.choice([1, 2, 3, 6])))


def gait_argv(r):
    kind = r.choice(["run", "walk", "sprint"])
    lo, hi = {"run": (1.92, 4.05), "walk": (0.85, 1.48), "sprint": (4.1, 6.2)}[kind]
    argv = ["--example", kind]
    if r.random() < 0.8:
        argv += ["--seconds", number(r, 1.5, r.choice([3.5, 9]))]
    if r.random() < 0.7:
        argv += ["--speed", number(r, lo, hi)]
    if r.random() < 0.7:
        argv += ["--turn", r.choice(["0", "-180", "180", number(r, -45, 45), number(r, -180, 180)])]
    if r.random() < 0.6:
        argv += ["--seed", r.choice(["0", "4294967295", str(r.randrange(2**32))])]
    if r.random() < 0.1:
        flag = r.choice(["--seconds", "--speed", "--turn", "--seed"])
        argv += [flag, r.choice(["0", "-1", "1.49", "9.01", "181", "4294967296", "nan", "inf", "1e3", "x"])]
    return argv


SETTINGS = ["hz=30", "hz=60", "seed=7", "speed=x", "hz", "=1", "hz=", "a=NaN", "a=-Infinity", "a=1e999", "a=1e", "a=b=c",
            "a=01e999", "a=[1]", ""]


def preset_argv(r):
    """Lookups, and generation requests with sound and broken settings."""
    row = r.choice(LIBRARY)
    way = r.choice(["find", "find", "show", "describe", "preset", "generate", "example"])
    if way == "find":
        words = " ".join(str(v) for v in (*row.values(), *row["family"].values())).split()
        terms = []
        for _ in range(r.randint(0, 3)):
            word = r.choice(words)
            at = r.randrange(len(word))
            terms.append(r.choice([str, str.upper, str.lower])(word[at:at + r.randint(1, 8)]))
        text = r.choice([" ", "  ", "\t"]).join(terms)
        return [f"--find={text}"]
    if way == "show":
        return ["--show", r.choice([row["key"], row["key"], row["key"].lower(), "", "@suitcase"])]
    if way == "describe":
        return ["--describe", r.choice([*INPUTS, "", "Suitcase"])]
    value = {"preset": r.choice([row["key"]] * 4 + ["", "none", "@suitcase"]), "generate": r.choice([*INPUTS, "x"]),
             "example": r.choice([*EXPANDED, "sit", "run"])}[way]
    argv = [f"--{way}", value]
    for _ in range(r.choice([0, 0, 1, 1, 2])):
        argv += ["--set", r.choice(SETTINGS)]
    if r.random() < 0.15:
        argv += r.choice([["--seed", "3"], ["--keys", "7"], ["--speed", "2"], ["--avoidance", "0.5"], ["--list"]])
    return argv + ["--out", r.choice(["new.json", "new.json", "new.bvh", "new.txt", "in.json"])]


def random_argv(r):
    """Mostly refused: flags, abbreviations, `=` forms and odd values."""
    flags = "--example --input --scene --route --list --generate --describe --find --show --preset --set --check --keys --speed --turn --seed --seconds --vrm " \
            "--avoidance --out".split()
    values = ["sit", "run", "walk", "in.json", "none.json", "7", "14", "2", "2.5", "-1", "-1.5", "-1e5", "1_0", " 3 ",
              "-1 0", "", "-", "x", "nan", "+4", "0x1", "1__0", "_1", "99999999999999999999", "out.bvh", "out.txt", "."]
    good = {"--example": ["sit", "run", "open", "vault-dash"], "--generate": ["bucket"], "--describe": ["crate"],
            "--find": ["stair"], "--show": ["move/shift"], "--preset": ["move/shift"], "--set": ["hz=30"], "--input": ["in.json", "none.json", "."], "--keys": ["7", "13"],
            "--out": ["new.json", "new.bvh", "in.json", "new.txt", "new"], "--seconds": ["2", "3.5"], "--speed": ["2.5"],
            "--turn": ["30", "-30"], "--seed": ["7", "-7"], "--avoidance": ["0.5", "2"], "--vrm": ["none.vrm"],
            "--scene": ["in.json", "none.json"], "--route": ["in.json", "none.json"], "--check": ["in.json", "none.json"]}
    argv = []
    for _ in range(r.randint(0, 4)):
        flag = r.choice(flags)
        name = flag if r.random() < 0.7 else flag[: r.randint(3, len(flag))]
        value = r.choice(good.get(flag, ["x"]) if r.random() < 0.75 else values)
        way = r.random()
        if flag == "--list" and way < 0.8 or way < 0.05:
            argv.append(name)
        elif way < 0.25:
            argv.append(f"{name}={value}")
        else:
            argv += [name, value]
    if r.random() < 0.6:
        argv += ["--out", r.choice(good["--out"])]
    if r.random() < 0.1:
        argv.insert(r.randint(0, len(argv)), r.choice(["stray", "--", "--nope", "--nope=3", "-x", "-5", "--s"]))
    return argv


@dataclass
class Case:
    argv: list
    flag: str = None  # how the document is passed, if there is one
    doc: object = None
    suffix: str = ".json"
    clip: str = None  # the document is this bundled clip
    fixture: str = None  # or this file of tests/goldens
    out: bool = True  # whether to append `--out`
    legacy: bool = False


def make(lane, seed):
    if lane in ("basic", "fixed"):
        return (BASICS if lane == "basic" else REGRESSIONS)[seed]
    r = random.Random(f"{lane}:{seed}")
    suffix = ".bvh" if seed % 5 == 0 else ".json"
    keys = r.choice([[], [], ["--keys", str(r.choice([7, 13, 21]))]])
    if lane in ("scenes", "hostile"):
        doc = scene(r)
        for _ in range(r.randint(1, 2) if lane == "hostile" else 0):
            if doc:
                mutate(r, doc)
        return Case(keys, "--scene", doc, suffix)
    if lane in ("gestures", "cues"):
        doc = gesture_scene(r)
        for _ in range(r.randint(1, 2) if lane == "cues" else 0):
            cues = [e for e in doc["events"] if e["kind"] == "gesture"]
            r.choice(cues)[r.choice("at duration form purpose side locus visibility knowledge referent feature range "
                                    "emphasis extra".split())] = r.choice(BAD_CUES)
        return Case(keys, "--scene", doc, suffix)
    if lane == "tracks":
        return Case(keys, "--input", track(r), suffix)
    if lane == "check":
        if seed < len(CLIPS):
            return Case([], "--check", bundled(CLIPS[seed]), clip=CLIPS[seed])
        return Case([], "--check", checked(r))
    if lane == "gait":
        return Case(gait_argv(r), suffix=suffix)
    if lane == "route":
        doc = recipe(r)
        for _ in range(r.randint(1, 2) if seed % 3 == 2 else 0):
            if doc:
                mutate(r, doc)
        argv = ["--seed", str(r.choice([0, 7, -1, 2**32]))] if r.random() < 0.2 else []
        return Case(argv, "--route", doc, suffix)
    if lane == "legacy":
        kind = ("run", "walk", "sprint")[seed % 3]
        lo, hi = {"run": (1.92, 4.05), "walk": (0.85, 1.48), "sprint": (3, 6)}[kind]
        seconds = "-" if r.random() < 0.1 else number(r, *r.choice([(1.5, 3.5), (1.5, 9), (1.4, 9.1)]))
        speed = "-" if r.random() < (0.95 if kind == "sprint" else 0.1) else number(r, lo - 0.02, hi + 0.02)
        return Case([kind, speed, seconds], legacy=True)
    if lane == "presets":
        return Case(preset_argv(r), None, {}, out=False)
    if lane == "expanded":
        doc = bundled("expanded/" + EXPANDED[seed % len(EXPANDED)])
        way = seed // len(EXPANDED) % 4
        if way == 0:
            return Case([], "--check", doc)
        return Case(keys, "--input", doc, ".bvh" if way == 1 else ".json")
    if lane == "args":
        doc = r.choice([dict(levels=[[1, 2], [2, 1]]), scene(r), [], 3])
        return Case(random_argv(r), None, doc, out=False)
    raise SystemExit(f"no lane {lane!r}, choose from {', '.join(LANES)}")


LANES = "scenes hostile gestures cues tracks check gait route legacy presets expanded args vrm".split()


def legacy_gait(kind, speed=None, seconds=None):
    """`movement.format.gait` as 6.3.1 shipped it."""
    from movement import coordinated_run, locomotion, sprint
    from movement.format import resample, rows

    s = float(seconds if seconds is not None else (5.4 if kind == "sprint" else 4))
    if not 1.5 <= s <= 9:
        raise ValueError("Seconds must be in [1.5, 9]")
    if kind == "run":
        v = float(speed if speed is not None else 3.42)
        if not 1.92 <= v <= 4.05:
            raise ValueError("Run speed must be 1.92 to 4.05 m/s")
        actor = coordinated_run.generate(v, s)
    elif kind == "walk":
        v = float(speed if speed is not None else 1.18)
        if not 0.85 <= v <= 1.48:
            raise ValueError("Walk speed must be 0.85 to 1.48 m/s")
        actor = locomotion.generate(v, False, s)
    else:
        if speed is not None:
            raise ValueError("Sprint uses a built-in acceleration curve")
        actor = sprint.race(dur=s)
    root, q = actor.finish()
    poses = resample(np.column_stack((root, q.reshape(len(root), -1))), np.linspace(0, 1, round(s * 60) + 1))
    return dict(duration=s, poses=rows(poses))


@dataclass
class Result:
    code: int
    stdout: str
    warned: list
    error: str  # all of stderr for a usage error, else its last line


def upstream(argv, legacy=False):
    """motion.py, in process and in the current directory."""
    import motion

    out, err = io.StringIO(), io.StringIO()
    code = 0
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
            warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        try:
            if legacy:
                kind, *numbers, path = argv
                clip = legacy_gait(kind, *(None if v == "-" else float(v) for v in numbers))
                Path(path).write_text(json.dumps(clip, allow_nan=False, separators=(",", ":")), encoding="utf-8")
            else:
                sys.argv = ["motion.py", *argv]
                motion.main()
        except SystemExit as e:
            code = e.code or 0
        except Exception as e:
            code = 1
            # scipy's matrix refusals print the matrix over further lines.
            err.write(traceback.format_exception_only(e)[0].split("\n")[0])
    warned = [str(w.message) for w in caught if w.category is UserWarning]
    return Result(code, out.getvalue(), warned, err.getvalue() if code == 2 else last_line(err.getvalue()))


def port(argv, legacy=False):
    q = subprocess.run([LEGACY if legacy else BIN, *argv], capture_output=True, text=True, encoding="utf8")
    lines = q.stderr.splitlines(keepends=True)
    tag = "UserWarning: "
    warned = [line[len(tag):].rstrip("\n") for line in lines if line.startswith(tag)]
    error = "".join(line for line in lines if not line.startswith(tag))
    return Result(q.returncode, q.stdout, warned, error if q.returncode == 2 else last_line(error))


def last_line(text):
    return (text.strip().split("\n") or [""])[-1]


def files(root):
    return {p.name: p.read_bytes() for p in sorted(Path(root).iterdir()) if p.name != "in.json"}


def run_side(side, root, c):
    """One side in its own directory, where both see the same relative paths."""
    root.mkdir()
    if c.doc is not None or c.flag:
        (root / "in.json").write_text(json.dumps(c.doc), encoding="utf-8")
    argv = [*([c.flag, "in.json"] if c.flag else []), *c.argv]
    if c.legacy:
        argv.append("out.json")
    elif c.out:
        argv += ["--out", "out" + c.suffix]
    os.chdir(root)
    try:
        return side(argv, c.legacy), files(root)
    finally:
        os.chdir(ROOT)


def run_case(key):
    lane, seed = key
    c = make(lane, seed)
    with tempfile.TemporaryDirectory(prefix="ajian_sweep_") as tmp:
        a, want = run_side(upstream, Path(tmp, "a"), c)
        b, got = run_side(port, Path(tmp, "b"), c)
    why = ""
    if a.code != b.code or a.warned != b.warned:
        verdict = "DIFF"
        why = f"warnings {a.warned} port {b.warned}" if a.warned != b.warned else ""
    elif a.code:
        typed = a.error.startswith("TypeError") and b.error.startswith("TypeError")
        verdict = "unported" if UNPORTED in a.error and a.error == b.error else "refused" if a.error == b.error else "type" if typed else "DIFF"
        # json.dump dies halfway through the file here.
        if want != got and "Out of range float" not in a.error:
            verdict, why = "DIFF", "files differ"
    elif a.stdout != b.stdout:
        verdict = "DIFF"
        pairs = zip(a.stdout.splitlines(), b.stdout.splitlines())
        why = next((f"stdout {x!r} port {y!r}" for x, y in pairs if x != y), "stdout length")
    elif want == got:
        verdict = "same"
    else:
        verdict = "zero" if zero_sign_only(want, got) else "DIFF"
        why = "" if verdict == "zero" else first_difference(want, got)
    if verdict == "DIFF" and lane == "check" and extreme(c.doc):
        verdict = "huge"
    note = f"{c.argv} upstream={a.code}:{last_line(a.error)!r} port={b.code}:{last_line(b.error)!r} {why}"
    return verdict, f"{lane}:{seed}", note, bool(a.warned)


def extreme(doc):
    """A pose value or a duration no float32, let alone a body, could hold."""
    rows = doc["poses"] if isinstance(doc.get("poses"), list) else []
    values = [v for row in rows if isinstance(row, list) for v in row]
    seconds = doc.get("duration")
    return any(type(v) is float and abs(v) >= 1e30 for v in values) or \
        type(seconds) is float and not 1e-30 < seconds < 1e30


def first_difference(want, got):
    if want.keys() != got.keys():
        return f"files {[*want]} port {[*got]}"
    for name in want:
        a, b = want[name], got[name]
        at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        if a != b:
            return f"{name}@{at} {a[max(0, at - 40):at + 30]!r} port {b[max(0, at - 40):at + 30]!r}"
    return ""


def zero_sign_only(want, got):
    return want.keys() == got.keys() and all(
        name.endswith(".json") and json.loads(want[name]) == json.loads(got[name]) for name in want)


def fnv1a(data):
    h = 0xCBF29CE484222325
    for b in data:
        h = (h ^ b) * 0x100000001B3 & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


# Each of these caught a port bug the captures did not; they pin as fixed:0, fixed:1, ...
SIGNAL = json.loads((GOLDENS / "input_signal.json").read_text(encoding="utf-8"))
SPARSE = dict(duration=2, grid=[0, 10, 20, 30, 40], poses=SIGNAL["poses"][::10])
BAD_GRID = dict(duration=2, grid=[0, 5, 5, 6, 40], poses=[[0.0] * 3] * 5)
REGRESSIONS = [
    # round() is half-to-even: 3.3875 s * 120 Hz = 406.5 samples.
    Case(["run", "2.087768", "3.3875"], legacy=True),
    Case(["sprint", "-", "4.1875"], legacy=True),
    # The sole-height matrix product rounds differently below 320 samples.
    Case(["run", "1.995", "2.4989"], legacy=True),
    # `x ** 2` on a Python float is C pow, not x * x.
    Case(["run", "3.692578", "4.0154"], legacy=True),
    # A walk near the clip start reaches the reflected edge of the phase filter.
    Case([], "--scene", dict(label="x", seconds=3.2, events=[
        dict(kind="walk", at=0.27, duration=1.84, count=3, stride=0.25, side="left")])),
    # A near-tie in the f32 key-tick optimiser.
    Case(["--keys", "13"], "--scene", dict(label="x", seconds=7.04, events=[
        dict(kind="squat", at=0.43, duration=4.71, depth=0.19)])),
    # Upstream dies on a bare assert.
    Case([], "--scene", dict(label="x", seconds=3.318, events=[
        dict(kind="arm", at=1.24, duration=1.43, side="right", lift=99.51, spread=12.9, bend=88.7, twist=12.95,
             wrist=-11.6, roll=-18.0)])),
]
# One case per thing the command line does, before the random ones.
BASICS = [
    Case(["--list"], out=False),
    *(Case(["--example", name]) for name in CLIPS),
    *(Case(["--example", kind, "--turn", turn]) for kind in ("walk", "run", "sprint") for turn in ("90", "-90")),
    *(Case(["--example", *line.split()]) for line in (
        "run --seconds 1.5 --speed 1.92", "run --seconds 9 --speed 4.05", "walk --seconds 2.75 --speed 1.07")),
    Case([], "--input", SIGNAL, ".bvh", fixture="input_signal.json"),
    *(Case(["--keys", n], "--input", SIGNAL, fixture="input_signal.json") for n in ("7", "13", "21")),
    Case([], "--input", SPARSE),
    Case(["--keys", "13"], "--input", bundled("set-cup"), clip="set-cup"),
    Case([], "--scene", dict(label="Hello", seconds=4, events=[
        dict(kind="shift", at=0.2, duration=3.45, side="right", amount=0.025),
        dict(kind="wave", side="right", at=0.55, duration=2.9, cycles=2, size=0.64),
        dict(kind="nod", at=1.1, duration=0.86, cycles=1, amount=8)])),
    Case([], "--scene", dict(label="Everything", seconds=9, events=[
        dict(kind="look", at=0.5, duration=2.0, yaw=40, pitch=12, roll=-8),
        dict(kind="shake", at=1.0, duration=1.4, cycles=2, amount=18),
        dict(kind="bow", at=2.6, duration=1.3, amount=24),
        dict(kind="shift", at=3.0, duration=3.0, side="left", amount=0.04),
        dict(kind="squat", at=3.4, duration=1.5, depth=0.3),
        dict(kind="arm", side="left", at=4.4, duration=2.2, lift=40, spread=25, bend=40, twist=-15, wrist=10, roll=12),
        dict(kind="rotate", at=5.2, duration=1.8, joint=3, xyz=[12.0, -6.0, 9.0]),
        dict(kind="walk", at=6.4, duration=2.1, count=3, stride=0.42, side="right")])),
    Case([], "--scene", dict(label="Walkway", seconds=5, events=[
        dict(kind="walk", at=0.5, duration=2.4, count=4, stride=0.36, side="left"),
        dict(kind="wave", side="left", at=2.0, duration=2.2, cycles=1.5)])),
    Case(["--find", "Stair run"], out=False),
    Case(["--find", "zzz"], out=False),
    Case(["--show", "stairFlow/ArmDownFree"], out=False),
    Case(["--describe", "suitcase"], out=False),
    Case(["--example", "vault-dash"]),
    Case(["--set", "hz=30", "--example", "sit"]),
    Case([], "--route", json.loads((ORACLE / "docs/day1-route.json").read_text(encoding="utf-8"))),
    # Refusals: no output, an existing one, and each kind of bad value.
    Case(["--example", "sit"], out=False),
    Case(["--example", "sit", "--out", "in.json"], None, {}, out=False),
    Case(["--example", "sit", "--out", "out.txt"], out=False),
    Case(["--example", "sit", "--seconds", "3"]),
    Case(["--example", "run", "--speed", "9"]),
    Case(["--example", "run", "--seconds", "20"]),
    Case(["--example", "walk", "--seconds", "2", "--speed", "2.0"]),
    Case(["--keys", "9"], "--input", SIGNAL, fixture="input_signal.json"),
    Case([], "--input", BAD_GRID),
    Case([], "--input", bundled("run"), clip="run"),  # moving feet
]
PINNED = [*(("basic", i) for i in range(len(BASICS))),
          *(("fixed", i) for i in range(len(REGRESSIONS))),
          *((lane, i) for lane, count in dict(scenes=20, hostile=12, gestures=24, cues=12, tracks=60, check=18, gait=30,
                                              route=24, legacy=9, args=60).items() for i in range(count))]


def pin_case(key):
    lane, seed = key
    c = make(lane, seed)
    with tempfile.TemporaryDirectory(prefix="ajian_sweep_") as tmp:
        a, want = run_side(upstream, Path(tmp, "a"), c)
    row = dict(case=f"{lane}:{seed}", argv=c.argv, suffix=c.suffix, code=a.code)
    row.update({k: v for k, v in dict(legacy=c.legacy, bare=not c.out, warned=a.warned).items() if v})
    if c.clip:
        row.update(flag=c.flag, clip=c.clip)
    elif c.fixture:
        row.update(flag=c.flag, fixture=c.fixture)
    elif c.flag or c.doc is not None:
        row.update(flag=c.flag, input=c.doc)
    if a.code:
        return dict(row, error=a.error)
    if a.stdout and lane in ("basic", "check"):
        row.update(stdout=a.stdout)
    data = b"".join(want.values())
    if c.flag == "--scene" and {"walk", "wave"} <= {e["kind"] for e in c.doc["events"]}:  # the verdict `zero`
        data = data.replace(b"-0.0,", b"0.0,").replace(b"-0.0]", b"0.0]")
        row.update(unsigned_zeros=True)
    return dict(row, len=len(data), fnv1a=fnv1a(data))


def damage(r, doc):
    """One change that the VRM reader must refuse, or must read alike."""
    ext = doc["extensions"]
    nodes, by_name = doc["nodes"], {n["name"]: n for n in doc["nodes"]}
    node = by_name[r.choice(["Spine", "Hat", "left_foot", "right_hand", "left_twist"])]
    if "VRM" in ext:
        bones = ext["VRM"]["humanoid"]["humanBones"]
        row = r.randrange(len(bones))
        rebone = [lambda: bones.pop(row), lambda: bones[row].update(node=bones[row - 1]["node"])]
    else:
        bones = ext["VRMC_vrm"]["humanoid"]["humanBones"]
        a, b = r.sample(sorted(bones), 2)
        rebone = [lambda: bones.pop(a), lambda: bones[a].update(node=bones[b]["node"])]
    r.choice(rebone + [
        lambda: node.update(scale=[r.choice([1.0015, 1.01, -1.0]), 1, 1]),
        lambda: node.setdefault("children", []).append(r.randrange(len(nodes))),
        lambda: by_name["Chest"]["children"].pop(),
        lambda: node.update(extensions=dict(VRMC_node_constraint=dict(constraint=r.choice([
            dict(aim=dict(source=1)), dict(rotation=dict(source=r.randrange(len(nodes)), weight=0.4)), {}])))),
        lambda: nodes[-1].pop("skin"),
        lambda: doc["skins"][0]["joints"].reverse(),
        lambda: doc["skins"].append(dict(doc["skins"][0], joints=doc["skins"][0]["joints"][::-1])),
        lambda: doc["meshes"][0]["primitives"][0].update(mode=5),
        lambda: doc["meshes"][0]["primitives"].pop(0),
        lambda: node.pop("rotation", None),
        lambda: [by_name[f"left_{f}0"].update(translation=[0.05, 0, 0]) for f in ("Index", "Little")],
        lambda: node.update(translation=[r.choice([1e200, 1e308]), 0, 0]),
    ])()


def vrm_case(seed):
    r = random.Random(seed)
    doc, blob = vrm_fixture.build(seed % 2, seed)
    if seed % 3 == 2:
        doc = json.loads(json.dumps(doc))
        damage(r, doc)
    clip = r.choice(["run", "walk", "sprint", "sit", "align", "chop-wrist", "forward", "back", "left", "right", "scene"])
    argv = ["--example", clip]
    if clip in ("run", "walk"):
        argv += ["--seconds", str(round(r.uniform(1.5, 4), 2))]
    if seed % 5:
        argv += ["--avoidance", str(round(r.random(), 2))]
    return vrm_fixture.pack(doc, blob), argv, scene(r) if clip == "scene" else None


def run_vrm(seed):
    model, argv, doc = vrm_case(seed)
    with tempfile.TemporaryDirectory(prefix="ajian_vrm_") as tmp:
        tmp = Path(tmp)
        (tmp / "m.vrm").write_bytes(model)
        if doc:
            (tmp / "in.json").write_text(json.dumps(doc), encoding="utf-8")
            argv[:2] = ["--scene", str(tmp / "in.json")]
        argv += ["--vrm", str(tmp / "m.vrm"), "--out"]
        done = upstream([*argv, str(tmp / "a.npz")])
        code, line = done.code, last_line(done.error)
        q = subprocess.run([BIN, *argv, str(tmp / "b.npz")], capture_output=True, text=True, encoding="utf-8")
        got, said = q.returncode, last_line(q.stderr)
        worst = 0.0
        if code == got == 0:
            a, b = np.load(tmp / "a.npz"), np.load(tmp / "b.npz")
            alike = a.files == b.files and all(a[k].dtype == b[k].dtype and a[k].shape == b[k].shape for k in a.files)
            alike = alike and all((a[k] == b[k]).all() for k in a.files if k != "frames")
            worst = float(abs(a["frames"].astype(float) - b["frames"]).max()) if alike else np.inf
            verdict = "same" if worst == 0 else "near" if worst <= 1e-6 else "DIFF"
        else:
            # scipy goes on to print the matrix here.
            null = "ValueError: Non-positive determinant"
            alike = line == said or line.startswith(null) and said.startswith(null)
            values = line.startswith("ValueError") and said.startswith("ValueError")
            huge = values and (b"1e+200" in model or b"1e+308" in model)
            verdict = "DIFF" if code != got else "refused" if alike else "huge" if huge else "DIFF"
    worse = " LOOK" if worst > 1.3e-7 else ""
    return verdict, f"vrm:{seed}", f"{argv} worst={worst:.3g}{worse} upstream={code}:{line!r} port={got}:{said!r}", False


VRM_PINS = [("walk", "--example walk --seconds 2"), ("run", "--example run --seconds 1.5"),
            ("sit", "--example sit"), ("wave", "--example 06-wave")]


def pin_vrm():
    """Both seed-0 rigs, and every sixth frame of each clip on them."""
    out = {}
    with tempfile.TemporaryDirectory(prefix="ajian_vrm_") as tmp:
        for version in (0, 1):
            model = GOLDENS / f"synthetic_vrm{version}.vrm"
            model.write_bytes(vrm_fixture.pack(*vrm_fixture.build(version)))
            for tag, clip in VRM_PINS:
                takes = []
                for gain in ("0", "0.5", "1"):
                    path = f"{tmp}/{version}{tag}{gain}.npz"
                    done = upstream([*clip.split(), "--vrm", str(model), "--avoidance", gain, "--out", path])
                    assert done.code == 0, done
                    takes.append(np.load(path))
                assert all((t["frames"] == takes[0]["frames"]).all() for t in takes), "avoidance reaches the frames now"
                for k in takes[0].files:
                    out[f"vrm{version}-{tag}-{k}"] = takes[0][k][::6] if k == "frames" else takes[0][k]
    np.savez(GOLDENS / "vrm_frames.npz", **out)
    print(len(out), "arrays pinned,", (GOLDENS / "vrm_frames.npz").stat().st_size, "bytes")


def run(key):
    return run_vrm(key[1]) if key[0] == "vrm" else run_case(key)


def prepare():
    """Workers import motion.py; argparse wraps its usage at COLUMNS."""
    os.environ["COLUMNS"] = "80"
    sys.path.insert(0, str(ORACLE))
    from movement import presets

    def stop(*_, **__):
        raise ValueError(UNPORTED)

    presets.subprocess = types.SimpleNamespace(run=stop, PIPE=None)


def pose_bytes(data):
    """Allow only the sign of an exactly zero float inside the pose rows."""
    prefix, marker, body = data.partition(b'"poses":[')
    # `skills65/gift` writes its events first.
    mark = b'],"events":' if b'],"events":' in body.partition(b'],"controller":')[0] else b'],"controller":'
    rows, end, rest = body.partition(mark)
    if not marker or not end:
        raise ValueError("unexpected controller clip layout")
    rows = re.sub(rb"(?<=[,\[])-0\.0(?=[,\]])", b"0.0", rows)
    return prefix + marker + rows + end + rest


# Feature -> family -> presets, retired ids included. `GROUPS` in src/presets.rs
# says which ones the port generates; the rest must refuse as not ported.
GROUPS = {
    "skills": {"move": 41},
    "actions": {"cover": 6, "balance": 19, "regain": 2},
    "steps": {"stairFlow": 5, "quickSteps": 1, "sprintSteps": 1},
    "air": {"climb": 7, "jump": 6, "cross": 5},
    "traversal": {"vault": 5, "flight": 18, "wallLand": 3, "absorb": 1},
    "pickup": {"pick": 6, "pass": 7, "along": 2, "gather": 16},
    "interaction": {"door": 7, "threshold": 3, "drawer": 6},
    "terrain": {"terrain": 12, "stridePick": 2, "passby": 1},
    "seating": {"sit": 7, "stool": 4, "seating": 8, "rise": 2},
    "labor": {"carry": 7, "bench": 4, "hands": 3, "shovel": 3, "laborFlow": 2, "yard": 7},
    "ways": {"ways": 12, "chain": 11, "step": 1},
    "obstacle": {"entry": 3, "wallWalk": 2, "across": 2, "sill": 2, "land": 1, "shelf": 1, "counter": 1},
    "freight": {"freight": 3, "transfer": 2, "bends": 6, "reverse": 1, "pursuit": 2},
    "daily": {"daily": 30, "machine": 32, "festival": 25, "town": 18, "home": 18, "shop": 18,
              "porch": 3, "market": 12, "house": 12, "garden": 12},
    "solo": {"ball": 3, "basketball": 3, "frame": 4, "hammer": 4, "juggle": 2, "life": 3, "mix": 2,
             "movingReach": 4, "planter": 3, "pressure": 2, "room": 3, "spading": 4, "timber": 1,
             "tray": 3, "work": 2},
    "sports": {"aquatic": 6, "ride": 3},
}
# Where a moving prop's quaternion may also hold the other zero.
PROP_ZEROS = {*GROUPS["pickup"], "carry", "daily", "stridePick", "threshold/PressGate14", "bench", "hands", "shovel"}


def pickup_bytes(data):
    """Keep all bytes except signs of zero in moving prop quaternion channels.

    The near-orthogonal object frames are rounded before SVD. Two SVD
    implementations can give opposite signs when the rotation rounds to zero.
    Keep track offsets in the original byte string so re-encoding cannot hide
    a different float spelling, object order or geometry.
    """
    prefix, marker, props = data.partition(b',"props":')
    if not marker:
        raise ValueError("missing props")
    # A `skills65/gift` clip ends with its settings, the others with the props.
    props, mark, settings = props.partition(b',"controller":')
    tail = mark + settings
    tracks = json.loads(props if mark else props[:-1])
    signs = []
    chunks = [prefix, marker]
    cursor = 0
    for name, obj in tracks.items():
        if (name in ("environment", "terrain") or obj.get("shape") != "assembly"
                or "scale" not in obj or len(obj["xyz_xyzw"]) <= 2):
            continue
        key = json.dumps(name).encode() + b':{'
        start = props.index(b'"xyz_xyzw":[[', props.index(key, cursor)) + len(b'"xyz_xyzw":[[')
        end = props.index(b']]', start)
        chunks.append(props[cursor:start])
        rows = []
        for row in props[start:end].split(b'],['):
            fields = row.split(b',')
            if len(fields) != 7:
                raise ValueError("expected XYZ and XYZW")
            for k in range(3, 7):
                signs.append(fields[k] == b'-0.0')
                if signs[-1]:
                    fields[k] = b'0.0'
            rows.append(b','.join(fields))
        chunks.append(b'],['.join(rows))
        cursor = end
    chunks += [props[cursor:], tail]
    return b''.join(chunks), signs


def where(got, want):
    """The first thing that differs, for whoever has to find out why."""
    out = [k for k in want if k != "poses" and got.get(k) != want[k]]
    a, b = (np.array(v["poses"]) for v in (got, want))
    if a.shape != b.shape:
        return f"{out}, poses {a.shape} against {b.shape}"
    gap = abs(a - b)
    if gap.max():
        frames, columns = np.nonzero(gap.max(1))[0], np.nonzero(gap.max(0))[0]
        joints = sorted({(c - 3) // 4 for c in columns if c > 2})
        out.append(f"poses by up to {gap.max():.2g}, frames {frames[0]} to {frames[-1]}, "
                   f"root {[int(c) for c in columns if c < 3]}, joint slots {joints}")
    if "props" in out:
        out += [f"prop {n!r}: {[k for k in want['props'][n] if got['props'].get(n, {}).get(k) != want['props'][n][k]]}"
                for n in want["props"] if got["props"].get(n) != want["props"][n]]
        out += [f"extra prop {n!r}" for n in got["props"] if n not in want["props"]]
    return ", ".join(map(str, out))


def skills(family, only=()):
    """Compare the full requested family without importing the legacy worker stub."""
    if not hasattr(np, "trapz"):
        np.trapz = np.trapezoid  # compatibility with pre-2.4 upstream
    sys.path.insert(0, str(ORACLE / "skills65"))
    import solve

    keys = sorted(k for k in solve.CATALOG if k.startswith(family + "/"))
    count = next(rows[family] for rows in GROUPS.values() if family in rows)
    if len(keys) != count:
        sys.exit(f"expected {count} {family} presets, found {len(keys)}")
    keys = [k for k in keys if not only or k.split("/")[1] in only]
    exact = matched = 0
    with tempfile.TemporaryDirectory() as directory:
        for key in keys:
            target = Path(directory) / (key.split("/")[1] + ".json")
            done = subprocess.run([BIN, "--preset", key, "--out", target], capture_output=True,
                                  text=True, encoding="utf-8")
            if done.returncode:
                print(key, "refused:", last_line(done.stderr))
                continue
            expected = json.dumps(solve.clip(key, {}), separators=(",", ":"),
                                  default=solve.as_json, allow_nan=False).encode()
            actual = target.read_bytes()
            if expected == actual:
                exact += 1
                matched += 1
                continue
            got, want = pose_bytes(actual), pose_bytes(expected)
            if got == want:
                matched += 1
                print(key, "pose signed zero only")
                continue
            if family in PROP_ZEROS or key in PROP_ZEROS:
                got, left = pickup_bytes(got)
                want, right = pickup_bytes(want)
                if got == want:
                    matched += 1
                    flips = sum(a != b for a, b in zip(left, right, strict=True))
                    print(key, "signed zeros only, prop quaternion differences", flips)
                    continue
            print(key, "unexpected byte difference:", where(json.loads(actual), json.loads(expected)))
    print(f"{family} ({len(keys)} presets): {exact} raw matches, {matched} matches after signed zero normalization")
    return int(matched != len(keys))


def changed(r, key, recipe):
    """One to three other scalars for a preset: mostly near its own, some odd."""
    params = recipe["params"]
    pool = {**(params.get("params", {}) if recipe["mode"] == "FreeTerrain" else {}), **params}
    names = [k for k, v in pool.items() if not isinstance(v, (list, dict))]
    out = {}
    for name in r.sample(names, min(len(names), r.choice([1, 1, 2, 3]))):
        old = pool[name]
        if r.random() < 0.06:
            value = r.choice(["x", True, False, None, -1, 0, 1e9])
        elif isinstance(old, bool):
            value = not old
        elif name == "seed":
            value = r.randrange(1 << 20)
        elif name == "hz":
            value = r.choice([24, 30, 48, 50, 72, 90, 120])
        elif isinstance(old, int):
            value = max(0, old + r.choice([-2, -1, 1, 2]))
        elif isinstance(old, float):
            value = round(old * r.uniform(0.75, 1.25) + r.choice([0, 0, r.uniform(-0.1, 0.1)]), 4)
        else:
            value = r.choice(sorted({str(p["params"].get(name)) for p in RECIPES.values()
                                     if p["mode"] == recipe["mode"] and isinstance(p["params"].get(name), str)}) or ["x"])
        out[name] = value
    return [f"{k}={v if isinstance(v, str) else json.dumps(v)}" for k, v in out.items()]


# motion.py starts its solver as another Python. Give that one the name that
# numpy 2.4 dropped, as `skills` does for its own.
SOLVER = ("import sys, runpy, numpy; numpy.trapz = getattr(numpy, 'trapz', None) or numpy.trapezoid; "
          "sys.argv = sys.argv[1:]; sys.path.insert(0, sys.argv[0].rpartition('/')[0]); "
          "runpy.run_path(sys.argv[0], run_name='__main__')")
MOTION = f"""
import runpy, subprocess, sys
run, sys.argv = subprocess.run, sys.argv[1:]
subprocess.run = lambda c, **o: run([c[0], "-B", "-X", "utf8", "-c", {SOLVER!r}, *c[c.index("utf8") + 1:]], **o)
sys.path.insert(0, sys.argv[0].rpartition("/")[0])
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def settings_case(job):
    """`--set` on a generated preset, or a controller on demand: the whole command, twice."""
    key, seed = job
    r = random.Random(f"{key}:{seed}")
    pairs = changed(r, key, RECIPES[key]) if seed else []
    argv = ["--generate", key[1:]] if key.startswith("@") else ["--preset", key]
    for pair in pairs:
        argv += ["--set", pair]
    with tempfile.TemporaryDirectory(prefix="ajian_set_") as tmp:
        a, b = Path(tmp, "a.json"), Path(tmp, "b.json")
        want = subprocess.run([sys.executable, "-c", MOTION, ORACLE / "motion.py", *argv, "--out", a], capture_output=True, text=True, encoding="utf-8")
        got = subprocess.run([BIN, *argv, "--out", b], capture_output=True, text=True, encoding="utf-8")
        # Upstream hands on the last line of whatever its solver raised.
        name = f"{key}:{seed} {pairs} "
        if want.returncode or got.returncode:
            if want.returncode and got.returncode:
                same = last_line(want.stderr) == last_line(got.stderr)
                return "refused" if same else "both refuse", name + f"{last_line(want.stderr)!r} port={last_line(got.stderr)!r}"
            side = "only upstream refuses" if want.returncode else "only the port refuses"
            return side, name + repr(last_line((want if want.returncode else got).stderr))
        x, y = pose_bytes(a.read_bytes()), pose_bytes(b.read_bytes())
        if x == y:
            return "same", name
        try:
            if pickup_bytes(x)[0] == pickup_bytes(y)[0]:
                family = (ON_DEMAND[key[1:]]["family"] if key.startswith("@") else key.split("/")[0])
                return "same" if family in PROP_ZEROS or key in PROP_ZEROS else "prop zero", name
        except ValueError:
            pass
        return "DIFF", name + where(json.loads(b.read_bytes()), json.loads(a.read_bytes()))


def settings(lane, count):
    """`sweep.py --set GROUP|FAMILY|ID [N]`: N random changes of each preset."""
    def chosen(key):
        family = key.split("/")[0]
        group = next((g for g, rows in GROUPS.items() if family in rows or key in rows), None)
        return lane in ("all", group, family, key)

    jobs = [(key, n) for key in RECIPES if chosen(key) for n in range(int(key[0] != "@"), count + 1)]
    tally = {}
    with ThreadPoolExecutor(int(os.environ.get("AJIAN_JOBS", 6))) as pool:
        for verdict, note in pool.map(settings_case, jobs):
            tally[verdict] = tally.get(verdict, 0) + 1
            if verdict not in ("same", "refused", "both refuse"):
                print(verdict, note, flush=True)
    print(f"{lane}: {len(jobs)} commands {tally}")
    return int(bool(set(tally) - {"same", "refused", "both refuse"}) or not jobs)


def main():
    lane = sys.argv[1] if len(sys.argv) > 1 else ""
    if lane == "--set":
        sys.exit(settings(sys.argv[2], int((sys.argv[3:] or [3])[0])))
    if lane in GROUPS:
        # Upstream installs family-specific modules under identical names, so a
        # family is a process. `sweep.py ways chain Plaza` compares one preset.
        family, only = (sys.argv[2:3] or [None])[0], sys.argv[3:]
        if family is None:
            runs = [subprocess.run([sys.executable, __file__, lane, family],
                                   env={**os.environ, "PYTHONIOENCODING": "utf-8"})
                    for family in GROUPS[lane]]
            sys.exit(int(any(run.returncode for run in runs)))
        if family in GROUPS[lane]:
            sys.exit(skills(family, only))
        sys.exit(f"unknown {lane} family: {family}")
    for need in (ORACLE / "motion.py", Path(BIN), Path(LEGACY)):
        if not need.is_file():
            sys.exit(f"{need} is missing, see the docstring")
    if len(sys.argv) not in (2, 3, 4) or len(sys.argv) == 2 and sys.argv[1] not in ("--pin", "--pin-vrm"):
        sys.exit(__doc__)
    prepare()
    if sys.argv[1] == "--pin-vrm":
        return pin_vrm()
    with ProcessPoolExecutor(int(os.environ.get("AJIAN_JOBS", 12)), initializer=prepare) as pool:
        if sys.argv[1] == "--pin":
            rows = [r for r in pool.map(pin_case, PINNED) if len(json.dumps(r)) < 4000 or r["case"].startswith("basic:")]
            PINS.write_text("[\n" + ",\n".join(json.dumps(r) for r in rows) + "\n]\n", encoding="utf-8")
            print(len(rows), "cases pinned,", PINS.stat().st_size, "bytes")
            from movement.format import fit_dense
            card = json.dumps(fit_dense(SIGNAL), allow_nan=False, separators=(",", ":"))
            (GOLDENS / "fitdense_signal.json").write_text(card, encoding="utf-8")
            return
        lanes = sys.argv[1].split(",") if len(sys.argv) == 4 else LANES
        if unknown := set(lanes) - set(LANES):
            sys.exit(f"no lane {', '.join(sorted(unknown))}, choose from {', '.join(LANES)}")
        lo, hi = map(int, sys.argv[-2:])
        tallies = {lane: Counter() for lane in lanes}
        keys = [(lane, seed) for seed in range(lo, hi) for lane in lanes]
        for verdict, case, detail, warned in pool.map(run, keys, chunksize=4):
            tally = tallies[case.split(":")[0]]
            tally[verdict] += 1
            tally["warned"] += warned
            if verdict in ("DIFF", "zero") or " LOOK" in detail:
                print(verdict, case, detail[:900], flush=True)
        for lane, tally in tallies.items():
            print(lane, {k: v for k, v in tally.items() if v})
        sys.exit(1 if any(t["DIFF"] for t in tallies.values()) else 0)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    main()
