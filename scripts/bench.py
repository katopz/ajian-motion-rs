#!/usr/bin/env python3
"""Speed of the Rust port against the original engine.

    scripts/upstream.sh oracle
    cargo build --release --bins --examples
    .raw/ajian-venv/bin/python scripts/bench.py [--rounds 15] [--json out.json]

The arms are interleaved: every round times each of them once on the same clip
and the figures are medians over rounds, so a change of load hits all alike. The
warm rows run inside one long-lived process per side and write nothing; the cold
rows spawn the two command lines and write a file. Every cold output is compared
byte for byte, and any difference fails the run.
"""
import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORACLE = Path(os.environ.get("AJIAN_ORACLE", ROOT / ".raw/ajian-motion")).resolve()
TARGET = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target")).resolve() / "release"
GAITS = [("walk", 4.0, 0), ("run", 4.0, 0), ("sprint", 5.4, 0), ("run", 4.0, 60), ("walk", 9.0, -90)]
SCENE = dict(label="Hello", seconds=5, events=[
    dict(kind="walk", at=0.4, duration=2.2, count=3, stride=0.4, side="left"),
    dict(kind="look", at=2.6, duration=1.6, yaw=30, pitch=5, roll=0),
    dict(kind="nod", at=3.2, duration=0.9, cycles=1, amount=8)])
COLD = [
    ("command: --example walk", ["--example", "walk"], True),
    ("command: --example sit", ["--example", "sit"], True),
    ("command: --route", ["--route", str(ORACLE / "docs/day1-route.json")], True),
    ("command: --scene", ["--scene", "scene.json"], True),
    ("command: --input", ["--input", str(ORACLE / "examples/set-cup.json")], True),
    ("command: --check", ["--check", str(ORACLE / "examples/run.json")], False),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    out = args.json.resolve() if args.json else None
    sys.path.insert(0, str(ORACLE))
    from movement.format import gait

    helper = subprocess.Popen([TARGET / "examples/bench"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              text=True, encoding="utf-8")

    def ours(*words):
        helper.stdin.write(" ".join(map(str, words)) + "\n")
        helper.stdin.flush()
        reply = helper.stdout.readline()
        if not reply:
            sys.exit(f"the bench example died on {words}")
        return int(reply) / 1e6

    def theirs(kind, seconds, turn, seed):
        start = time.perf_counter()
        # The spelling motion.py writes files with.
        json.dumps(gait(kind, None, seconds, turn=turn, seed=seed), ensure_ascii=False, allow_nan=False,
                   separators=(",", ":"))
        return (time.perf_counter() - start) * 1e3

    def rounds(n, *arms):
        for arm in arms:  # warm caches, unrecorded
            arm()
        times = [[arm() for arm in arms] for _ in range(n)]
        return [statistics.median(column) for column in zip(*times)]

    load = os.getloadavg()[0]
    rows = []
    for kind, seconds, turn in GAITS:
        clip = (kind, seconds, turn, 244)
        rows.append((f"{kind}, {seconds:g} s" + f", turn {turn}°" * (turn != 0), *rounds(
            args.rounds, lambda: theirs(*clip), lambda: ours("json", *clip), lambda: ours("typed", *clip))))
    for kind in ("walk", "run", "sprint"):
        # Upstream has no loops: its nearest answer is the shortest clip it makes.
        up, cycle = rounds(args.rounds, lambda: theirs(kind, 1.5, 0, 244), lambda: ours("cycle", kind))
        rows.append((f"{kind} loop (upstream: 1.5 s clip)", up, None, cycle))

    different = []
    with tempfile.TemporaryDirectory(prefix="ajian_bench_") as tmp:
        os.chdir(tmp)
        Path("scene.json").write_text(json.dumps(SCENE), encoding="utf-8")
        serial = iter(range(10**6))

        def spawn(command, argv, writes, said):
            def arm():
                path = Path(f"out{next(serial)}.json")
                start = time.perf_counter()
                done = subprocess.run([*command, *argv, *(["--out", path] if writes else [])],
                                      check=True, capture_output=True)
                took = (time.perf_counter() - start) * 1e3
                said.append(path.read_bytes() if writes else done.stdout)
                return took
            return arm

        for name, argv, writes in COLD:
            said = [], []
            commands = [sys.executable, "-B", ORACLE / "motion.py"], [TARGET / "ajian-motion"]
            arms = [spawn(c, argv, writes, s) for c, s in zip(commands, said)]
            rows.append((name, *rounds(max(5, args.rounds // 3), *arms), None))
            if len({*said[0], *said[1]}) != 1:
                different.append(name)

    print(f"{platform.machine()} {platform.platform()}, load {load:.1f}, {args.rounds} rounds, median ms\n")
    print("| clip | upstream | port, JSON | | port, typed | |\n|---|---:|---:|---:|---:|---:|")
    for name, up, port, typed in rows:
        cells = "".join(f" {v:.2f} | {up / v:.0f}x |" if v else " | |" for v in (port, typed))
        print(f"| {name} | {up:.1f} |{cells}")
    print("\ncold outputs: " + (f"DIFFERENT in {different}" if different else "identical bytes"))
    slower = [name for name, up, *mine in rows if any(v and v >= up for v in mine)]
    if slower:
        print("SLOWER than upstream:", ", ".join(slower))
    if out:
        out.write_text(json.dumps(dict(load=load, rounds=args.rounds, rows=rows), indent=1) + "\n", encoding="utf-8")
    sys.exit(1 if different or slower else 0)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    main()
