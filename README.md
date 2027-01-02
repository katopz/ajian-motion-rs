# ajian-motion-rs

A Rust port of [Ajian Motion](https://github.com/Ajian-Motion/ajian-motion), the
procedural human-animation engine by [@ycwdjb599-hub](https://github.com/ycwdjb599-hub)
(TY) and contributors. The default build reproduces the original 6.4
motion outputs without Python, NumPy, SciPy or Node.

The [pinned release](UPSTREAM) is **6.5.1**. Catalog queries work in every build
and list 500 presets. With every feature on, 163 of them generate natively.
Enable `skills-move` for the 38 built-in `move/` presets, including starts,
stops, side steps, pivots, slopes and stairs.

```sh
cargo run --features skills-move -- --preset move/Cruise --out cruise.json
```

Rust callers can use `ajian_motion::stride::generate_move("move/Cruise")?`.
The result contains a `Motion` and `ClipExtras`. Only original settings are
supported. The feature embeds nine additional parameter files.

Enable `skills-actions` for the same 38 movements plus 26 more presets
across `cover/`, `balance/` and `regain/`. This adds ten parameter files.
For example, `generate_move("cover/EyeLine")?` returns the movement, the
observation events and the wall geometry.

Enable `skills-steps` to include those 64 presets and seven more across
`stairFlow/`, `quickSteps/` and `sprintSteps/`. The four additional tables
drive posture and turn responses. For example, `generate_move("quickSteps/RollLeft")?`
returns the motion, timed cues and staircase geometry.

Enable `skills-air` for those 71 presets and 18 more across `climb/`, `jump/`
and `cross/`. For example, `generate_move("climb/LadderWalk")?` includes
rung timing and ladder geometry. Jump and crossing presets provide landing
surfaces and an empty event list.

Enable `skills-traversal` for 116 presets. This adds five vaults, 18
flight presets, three wall landings and one drop with a braking step.
`generate_move("vault/QuickRail")?` returns the obstacle without timing cues.
`generate_move("absorb/PressDrop14")?` returns six cues, from takeoff to
standing still.

Enable `skills-pickup` for 147 presets, including six standing reaches,
seven passing pickups, two sideways catches and 16 errands. For example,
`generate_move("along/BlueSwap14")?` follows a change of target. The
first item stays on the table and the second moves with the hand. Each
item has one transform and scale per body frame.

Enable `skills-interaction` for 163 presets. Seven `door/` presets use a lever
or palm contact. Six `drawer/` presets move fruit into a bowl. Three
`threshold/` presets add a loaded gate or a low shelf. For example,
`generate_move("door/FarLever")?` returns separate tracks for the door
and its handle, plus seven timed events.

These features generate poses at runtime and need no Python installation.
Custom settings, `--generate` and the remaining 337 presets are unavailable:
`--show` and `--find` describe them, and `--preset` says that the controller is
missing. Of these, 234 (180 daily-life actions and 54 others) come from a second
engine that 6.5.1 introduced in `skills65/gift`.

Upstream retired 11 preset ids in 6.5.1. They still resolve to their old
settings but are no longer listed. The four in the families above, such as
`move/MixedSteps`, still generate.

Finished clips from upstream's `Motions/JSON` work with `--check` and with
`Motion::from_clip`. To read events and props independently, pass the same
JSON value to `ajian_motion::motion::ClipExtras::from_clip`. Named events keep
their original text. Both named events and bare timestamps expose `seconds()`.
Sample each prop on its own track. A static wall may have just two poses
even when the body has hundreds.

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
  <img alt="ajian-motion-rs card. Four seconds of running: 39.8 ms in Python, 8.38 ms in Rust with the same output (4.7x), 6.15 ms through the typed API (6.5x). The command ajian-motion --example walk: 258.4 ms against 13.9 ms (19x)." src="bench/card-light.png">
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

## What changed from 6.5.0 to 6.5.1

| | 6.5.0 | 6.5.1 |
|---|---|---|
| listed presets | 200 | 500 |
| retired ids, still accepted | 0 | 11 |
| presets this port generates | 120 | 163, plus 4 retired |
| gaits, routes, scenes, reconstructions, `--vrm` | | same bytes |
| settings of the 189 presets in both | | same; only names and titles were edited |
| upstream controllers in `skills65/engine` | | same |
| new upstream engine, `skills65/gift` | | 234 of the new presets, not ported yet |
| speed of the default build | | same |

`--find npc` lists the 180 daily-life actions. In the port, pickups can now bend
below the waist (`pick/Low`) or take a supporting step (`pick/Lateral`), and a
walking reach can be cancelled halfway (`pass/Abort`).

## How the port is checked

The separate `scripts/sweep.py skills` comparison requires a binary built with
`--features skills-move`. It generates every `move/` preset in both engines,
retired ids included. It
reports raw byte matches and permits only `-0.0` versus `0.0` in pose arrays.
Tiny differences in rotations around the toe axes can change the sign of a
component that rounds to zero. Every other byte must match, including settings,
event containers and props. Build with `--features skills-actions` to also
run `scripts/sweep.py actions`. It isolates each of the three additional
families in a fresh Python process and applies the same comparison.
To check the movement, action and stair presets, build with `--features skills-steps` and run
`scripts/sweep.py skills`, `scripts/sweep.py actions` and `scripts/sweep.py steps`
with the oracle interpreter. With `--features skills-air`,
run those three comparisons and add `scripts/sweep.py air`.
With `--features skills-traversal`, also run `scripts/sweep.py traversal`.
With `--features skills-pickup`, add `scripts/sweep.py pickup`.
With `--features skills-interaction`, add `scripts/sweep.py interaction`.
For the pickups and `threshold/PressGate14`, the comparison also
accepts signed zero in moving prop
quaternions. Projecting a rounded matrix back onto a rotation can change
that sign. Prop positions, scale, geometry and all nonzero values must
still match byte for byte. Run `python scripts/test_sweep.py` with the
oracle interpreter to check the comparison rule.

The default sweep below uses a default build.


* `cargo test` replays 278 pinned cases: every bundled example, scenes,
  routes, reconstructions, checks, refusals, and one case per bug ever found.
* `scripts/sweep.py` runs random input through both engines and compares output
  bytes, printed text, warnings, exit codes and error messages, in thirteen lanes.
* `node wasm/check.mjs` compares the browser build with the native one. In 600
  random cases every gait and route had the same bytes, and scenes the same
  numbers, half of them with a `-0.0` for a `0.0` or the reverse.

The last full run, seeds 42000 to 43000 of every lane (13,000 cases) against
6.5.1, found no difference beyond the classes named below:

| lane | input | identical | refused by both | not ported | zero signs | VRM rounding |
|---|---|---:|---:|---:|---:|---:|
| gait | `--example` with speed, length, turn, seed | 893 | 107 | | | |
| route | `--route` recipes, a third damaged | 494 | 506 | | | |
| legacy | the 6.3 gait engine | 945 | 55 | | | |
| scenes | `--scene` | 882 | 88 | | 30 | |
| gestures | scenes with hand cues | 952 | 47 | | 1 | |
| hostile | damaged scenes | 101 | 898 | | 1 | |
| cues | damaged hand cues | 52 | 948 | | | |
| tracks | `--input` clips, most damaged | 235 | 765 | | | |
| check | `--check` | 829 | 170 | | | |
| presets | `--find`, `--show`, `--describe`, `--preset`, `--generate` | 368 | 521 | 111 | | |
| expanded | the 30 clips 6.5.0 added, through `--check` and `--input` | 415 | 585 | | | |
| args | random command lines | 47 | 947 | 6 | | |
| vrm | `--vrm` on generated models | 359 | 251 | | | 384 |

One `check` and six `vrm` cases are left out: they hold values beyond 1e30, where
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

The table and figures below use the 6.4.0 measurements recorded in `1c9d6c3`.
See [release scope](.docs/001_release_scope.md) and the [dependency contract](BOUNDARY.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/chart-dark.svg">
  <img alt="Median milliseconds per task, Python against Rust. The table below has every number." src="bench/chart-light.svg">
</picture>

`scripts/bench.py` times both engines on the same clips, interleaved, and compares
their output. The machine, an Apple M5 Ultra, had nothing else to do. A second run
agreed to within 3% on the clips and loops and within 9% on the commands.

"JSON" is the original's document, "typed" is `motion` or `cycle` with
`Detail::Body`; the `command:` rows start the program and write (or check) a file.

<details>
<summary>Every number, median milliseconds</summary>

| clip | upstream | port, JSON | | port, typed | |
|---|---:|---:|---:|---:|---:|
| walk, 4 s | 27.4 | 5.98 | 5x | 4.87 | 6x |
| run, 4 s | 39.8 | 8.38 | 5x | 6.15 | 6x |
| sprint, 5.4 s | 52.7 | 12.46 | 4x | 9.63 | 5x |
| run, 4 s, turn 60° | 40.6 | 8.59 | 5x | 6.40 | 6x |
| walk, 9 s, turn -90° | 45.0 | 9.88 | 5x | 7.76 | 6x |
| walk loop (upstream: 1.5 s clip) | 18.5 | | | 1.55 | 12x |
| run loop (upstream: 1.5 s clip) | 27.3 | | | 1.70 | 16x |
| sprint loop (upstream: 1.5 s clip) | 31.7 | | | 1.95 | 16x |
| command: --example walk | 258.4 | 13.90 | 19x | | |
| command: --example sit | 202.2 | 5.27 | 38x | | |
| command: --route | 335.1 | 32.21 | 10x | | |
| command: --scene | 228.3 | 6.91 | 33x | | |
| command: --input | 364.9 | 15.87 | 23x | | |
| command: --check | 467.0 | 7.85 | 60x | | |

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
