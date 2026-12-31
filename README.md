# ajian-motion-rs

A Rust port of [Ajian Motion](https://github.com/Ajian-Motion/ajian-motion), the
procedural human-animation engine by [@ycwdjb599-hub](https://github.com/ycwdjb599-hub)
(TY) and contributors. It writes **the same bytes** as the original
`motion.py`, without Python, NumPy, SciPy or Node, in a fraction of the time.

Ported release: **6.4.0** (the exact commit is in [`UPSTREAM`](UPSTREAM)).

```sh
cargo install --git https://github.com/katopz/ajian-motion-rs
ajian-motion --list
ajian-motion --example run --seconds 4 --speed 3.42 --turn 60 --out run.json
ajian-motion --example 06-wave --out wave.bvh
ajian-motion --check run.json
```

The command line is the original's: `--example`, `--input`, `--scene`,
`--route`, `--check`, `--vrm`, with the same options, refusals and exit codes.
Upstream's [documentation](https://github.com/Ajian-Motion/ajian-motion/tree/main/docs)
applies as it stands. The viewer and the Ajian character are not part of this
repository.

## From Rust

```rust
use ajian_motion::stride::{cycle, motion, Detail};

// Four seconds of running into a 60 degree right turn, as numbers.
let clip = motion("run", None, Some(4.0), 60.0, 244, Detail::Body)?;
println!("{} frames, hips at {:?}", clip.frames(), clip.root[0]);

// One seamless walking stride. Upstream has no loops.
let walk = cycle("walk", None, Detail::Body)?;
```

`motion` skips the JSON text and `Detail::Body` leaves the wrists and fingers at
rest. `stride::generate`, `stride::route` and `format::rebuild` return the
original's JSON documents. Axes are upstream's: +Y up, +Z ahead, +X the actor's
right, in metres, with parent-relative XYZW quaternions.

## How the port is checked

* `cargo test` replays 270-odd pinned cases: every bundled example, scenes,
  routes, reconstructions, checks, refusals, and one case per bug ever found.
* `scripts/sweep.py` runs random input through both engines and compares output
  bytes, printed text, warnings, exit codes and error messages, in eleven lanes.

The last full run, seeds 30000 to 31000 of every lane (11,000 cases) against
6.4.0, found no difference beyond the classes named below:

| lane | input | identical | refused by both | zero signs | VRM rounding |
|---|---|---:|---:|---:|---:|
| gait | `--example` with speed, length, turn, seed | 872 | 128 | | |
| route | `--route` recipes, a third damaged | 478 | 522 | | |
| legacy | the 6.3 gait engine | 951 | 49 | | |
| scenes | `--scene` | 874 | 92 | 34 | |
| gestures | scenes with hand cues | 954 | 42 | 4 | |
| hostile | damaged scenes | 120 | 874 | 6 | |
| cues | damaged hand cues | 41 | 959 | | |
| tracks | `--input` clips, most damaged | 245 | 755 | | |
| check | `--check` | 853 | 146 | | |
| args | random command lines | 35 | 965 | | |
| vrm | `--vrm` on generated models | 371 | 235 | | 393 |

One `check` and one `vrm` case are left out: they hold values beyond 1e30, where
both engines report nonsense, but not the same nonsense.

The bytes depend on the original's NumPy and SciPy builds. The reference is
`numpy 2.4.6` and `scipy 1.17.1` on macOS arm64; the port gives those bytes
there, and other platforms are not tested. What is known to differ:

* Now and then, mostly when a scene both walks and waves, a clip holds `-0.0`
  where the original has `0.0` or the reverse: LAPACK's rounding noise decides
  that sign.
* `--vrm` frames agree within 1e-6 (they are float32), not bit for bit.
* A value of the wrong JSON type, or a file that is not JSON, is refused in our
  own words, and `--help` prints only the usage lines.

## Speed

`scripts/bench.py` times both engines on the same clips, interleaved, and compares
their output.

## Following upstream

```sh
scripts/upstream.sh status      # what changed since the port's commit
scripts/upstream.sh oracle      # upstream and its Python, into .raw/
cargo build --release --bins --examples
.raw/ajian-venv/bin/python scripts/sweep.py 0 1000
.raw/ajian-venv/bin/python scripts/sweep.py --pin       # and --pin-vrm
.raw/ajian-venv/bin/python scripts/bench.py
```

A new release is ported when the sweep is clean against it; then `UPSTREAM`, the
pins and the version move together.

## License

MIT, like the original. [`NOTICE.md`](NOTICE.md) lists the sources of the ported
numerics (NumPy, SciPy, V8, fdlibm, PCG).
