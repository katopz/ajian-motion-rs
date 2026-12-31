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

**Try it:** save [`docs/examples.html`](https://raw.githubusercontent.com/katopz/ajian-motion-rs/main/docs/examples.html)
(8.6 MB) and open it in a browser. The engine runs inside the page as
WebAssembly: move the sliders or edit a route or scene, and it makes the clip on
the spot, offline. The 15 bundled motions are there too, as finished clips.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/card-dark.png">
  <img alt="ajian-motion-rs card. Four seconds of running: 43.6 ms in Python, 11.2 ms in Rust with the same output (3.9x), 7.26 ms through the typed API (6.0x). The command ajian-motion --example walk: 283.3 ms against 17.2 ms (16x)." src="bench/card-light.png">
</picture>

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

## In a browser

[`wasm/`](wasm) builds the gait, route and scene engines into one 7.7 MB file (6.1 MB
gzipped, nearly all of it model weights) that imports nothing.
[`engine.js`](wasm/engine.js) is all the JavaScript it needs:

```js
const engine = await openEngine(bytes);
const { clip, refusal } = engine({ gait: "run", speed: 3.4, seconds: 4, turn: 60, seed: 244 });
// or { route: {...} }, { scene: {...} }; clip is the JSON text motion.py would write
```

It needs WebAssembly SIMD, which every current browser has.

## How the port is checked

* `cargo test` replays 270-odd pinned cases: every bundled example, scenes,
  routes, reconstructions, checks, refusals, and one case per bug ever found.
* `scripts/sweep.py` runs random input through both engines and compares output
  bytes, printed text, warnings, exit codes and error messages, in eleven lanes.
* `node wasm/check.mjs` compares the browser build with the native one. In 600
  random cases every gait and route had the same bytes, and scenes the same
  numbers, half of them with a `-0.0` for a `0.0` or the reverse.

The last full run, seeds 40000 to 41000 of every lane (11,000 cases) against
6.4.0, found no difference beyond the classes named below:

| lane | input | identical | refused by both | zero signs | VRM rounding |
|---|---|---:|---:|---:|---:|
| gait | `--example` with speed, length, turn, seed | 854 | 146 | | |
| route | `--route` recipes, a third damaged | 474 | 526 | | |
| legacy | the 6.3 gait engine | 955 | 45 | | |
| scenes | `--scene` | 879 | 93 | 28 | |
| gestures | scenes with hand cues | 943 | 57 | | |
| hostile | damaged scenes | 105 | 892 | 3 | |
| cues | damaged hand cues | 40 | 960 | | |
| tracks | `--input` clips, most damaged | 227 | 773 | | |
| check | `--check` | 852 | 147 | | |
| args | random command lines | 39 | 961 | | |
| vrm | `--vrm` on generated models | 369 | 231 | | 396 |

One `check` and four `vrm` cases are left out: they hold values beyond 1e30, where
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

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/chart-dark.svg">
  <img alt="Median milliseconds per task, Python against Rust. The table below has every number." src="bench/chart-light.svg">
</picture>

`scripts/bench.py` times both engines on the same clips, interleaved, and compares
their output. The machine, an Apple M5 Ultra, was busy with other work, so read
the ratios rather than the times. A second run agreed to within 1x on the clips
and loops and gave 9x to 44x for the commands.

"JSON" is the original's document, "typed" is `motion` or `cycle` with
`Detail::Body`; the `command:` rows start the program and write (or check) a file.

<details>
<summary>Every number, median milliseconds</summary>

| clip | upstream | port, JSON | | port, typed | |
|---|---:|---:|---:|---:|---:|
| walk, 4 s | 29.8 | 8.65 | 3x | 5.86 | 5x |
| run, 4 s | 43.6 | 11.19 | 4x | 7.26 | 6x |
| sprint, 5.4 s | 56.7 | 16.41 | 3x | 11.47 | 5x |
| run, 4 s, turn 60° | 43.9 | 11.58 | 4x | 7.57 | 6x |
| walk, 9 s, turn -90° | 47.8 | 14.94 | 3x | 9.47 | 5x |
| walk loop (upstream: 1.5 s clip) | 19.6 | | | 1.90 | 10x |
| run loop (upstream: 1.5 s clip) | 29.2 | | | 2.04 | 14x |
| sprint loop (upstream: 1.5 s clip) | 33.6 | | | 2.34 | 14x |
| command: --example walk | 283.3 | 17.20 | 16x | | |
| command: --example sit | 221.3 | 6.43 | 34x | | |
| command: --route | 433.8 | 43.93 | 10x | | |
| command: --scene | 315.6 | 11.05 | 29x | | |
| command: --input | 558.9 | 33.68 | 17x | | |
| command: --check | 548.1 | 9.75 | 56x | | |

</details>

[Raw medians](bench/results.json)

## Following upstream

```sh
scripts/upstream.sh status      # what changed since the port's commit
scripts/upstream.sh oracle      # upstream and its Python, into .raw/
cargo build --release --bins --examples
.raw/ajian-venv/bin/python scripts/sweep.py 0 1000
.raw/ajian-venv/bin/python scripts/sweep.py --pin       # and --pin-vrm
.raw/ajian-venv/bin/python scripts/bench.py --json bench/results.json
python3 scripts/chart.py        # the figures above
wasm/build.sh && node wasm/check.mjs 600
python3 scripts/examples.py     # docs/examples.html
```

A new release is ported when the sweep is clean against it; then `UPSTREAM`, the
pins and the version move together.

## License

MIT, like the original. [`NOTICE.md`](NOTICE.md) lists the sources of the ported
numerics (NumPy, SciPy, V8, fdlibm, PCG).
