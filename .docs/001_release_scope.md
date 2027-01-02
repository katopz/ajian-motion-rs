# Release scope and evidence

## Entry points

| Target | What it runs |
|---|---|
| [Native library](../src/lib.rs) | Typed motion generation and clip reading. The optional controller features below select which built-in presets it can generate. |
| [Native executable](../src/main.rs) | Calls the [CLI](../src/cli.rs) and returns its exit code. Catalog queries also work with the default features. |
| [Browser library](../wasm/src/lib.rs) | The separate `ajian-motion-wasm` workspace exposes gait, route and scene requests through a JSON buffer. Its [manifest](../wasm/Cargo.toml) uses the native library defaults. |
| [Timing helper](../examples/bench.rs) | Reads requests from [the benchmark driver](../scripts/bench.py) and reports nanoseconds for JSON, typed and cycle generation. |
| [Legacy gait helper](../examples/legacy_gait.rs) | Lets the [differential sweep](../scripts/sweep.py) exercise the legacy gait function independently of the CLI. |

## Verified changes

| Revision | Change | Verification |
|---|---|---|
| `8958856` | Rust port of 6.4.0 | [Native tests](../tests/) |
| `e75196a`, `1c9d6c3` | Reconstruction, scene and text optimizations, then a timing run | [Recorded medians](../bench/results.json) for 6.4.0 |
| `6ea3eca`, `f1c3713` | Browser engine and corrected camera orientation | [Browser comparison](../wasm/check.mjs) and [example page](../docs/examples.html) |
| `7e9d281` | 6.5.0 catalog queries and finished-clip input | [Reference revision](../UPSTREAM) and [13-lane comparison](../README.md#how-the-port-is-checked) |
| `e9e0902` | Typed events, prop tracks and relief grids | [Clip channel tests](../tests/clip_extras.rs) |
| `c1e8009` | Opt-in `skills-move` for all 29 built-in movement presets | [Live differential sweep](../scripts/sweep.py) |
| `5bcb597` | Opt-in `skills-actions` adds cover, balance and directed recovery | [Action comparison](../scripts/sweep.py) |
| `848890d` | Opt-in `skills-steps` adds straight stairs, switchbacks and corner landings | [Stair comparison](../scripts/sweep.py) |
| `c1994ed` | Opt-in `skills-air` adds ladder climbing, jumps and crossings | [Air comparison](../scripts/sweep.py) |
| `2e18ef4` | Opt-in `skills-traversal` adds vaults, flight and landing control | [Traversal comparison](../scripts/sweep.py) |
| `4cf0fd8` | Opt-in `skills-pickup` adds standing and moving object interaction | [Pickup comparison](../scripts/sweep.py) |
| `efab728` | Opt-in `skills-interaction` adds door, drawer and threshold presets | [Interaction comparison](../scripts/sweep.py) |

With the pinned checkout in `.raw/ajian-motion`, run
`cargo test --test clip_extras -- --include-ignored`. All 200 finished clips
decoded, with 229 prop tracks (91 scaled), 1,078 named events and 23 bare
timestamps. This reader does not change the pose decoder or clip writer.

The catalog supports `--find`, `--show` and `--describe`. With
`skills-move`, use `--preset move/shift` or `stride::generate_move` with a
built-in key. The `skills-actions` feature includes movement and adds
17 presets with the same interface. The `skills-steps` feature includes both
and adds seven presets with timed cues and stair geometry. The `skills-air` feature
adds nine presets for a total of 62. The `skills-traversal` feature adds another 21 for a total of 83.
The `skills-pickup` feature adds 27 for a total of 110.
The `skills-interaction` feature adds ten for a total of 120.
These are the 6.5.0 counts. The sync section at the end has those for 6.5.1.
Custom settings, other families and
`--generate` are outside this release.

At `bbd381a`, a fresh Python solve matched all 29 Rust outputs numerically.
Only `move/shift` matched raw bytes. The other 28 matched after treating
`-0.0` and `0.0` as equivalent in pose arrays alone. The sweep compares
every other byte unchanged. Compare against fresh solves because the saved
`FastTriple` clip differs from the live result by one unit in the sixth decimal
at frame 299, column 191 (zero-based).

The live action comparison at the same upstream revision passed 4 cover,
11 balance and 2 regain presets. Only `balance/BendHigh` matched the raw
bytes. The other 16 matched after the same pose-only signed-zero rule.
Event times, names and wall geometry matched byte for byte. The original
29 movements passed again with both features enabled.

At `848890d`, all five stairFlow presets and both quickSteps and sprintSteps
presets matched fresh solves from `bbd381a` after the same pose-only signed-zero
normalization. All seven needed that normalization. Settings, event times and
prop geometry matched byte for byte. All 46 earlier presets passed again.
The release library tests passed with `skills-steps` (65) and `skills-actions`
alone (61). Clippy passed for all targets with `skills-steps` and warnings denied.

At `c1994ed`, three climbs, three jumps and three crossings matched upstream
`bbd381a` after pose-only signed-zero normalization. All nine required that
normalization. Ladder event times and all scene geometry matched byte for
byte. All earlier 53 presets passed again. Both `skills-air` and `skills-steps`
passed 66 release library tests each. All-target Clippy passed with
`skills-air` and warnings denied.

When changing the reference version, keep the [pinning procedure](../README.md#following-upstream)
and [compatibility contract](../BOUNDARY.md) together. Benchmark results belong to
the revision measured.

At `2e18ef4`, the live comparison passed for all three vaults, 15 flight
presets, both wall landings and one absorption preset. All 62 earlier
presets passed again. Two of the 83 matched byte for byte. The other 81
differed only in the sign of zero in poses. The comparison keeps every
event, setting and prop byte intact. The CLI gate checks the generated
`vault-dash` example with traversal enabled and its refusal otherwise.
Release tests and all-target Clippy with warnings denied passed for
default, `skills-air` and `skills-traversal` builds.

At `4cf0fd8`, the live pickup comparison passed four `pick`, five `pass`,
two `along` and 16 `gather` presets. One matched the raw bytes. Nine more
matched after pose zero normalization. The other 17 also differed in
the sign of 1,890 zeros across moving prop quaternion channels. The
[comparison tests](../scripts/test_sweep.py) reject nonzero changes,
including rotations as small as 1e-15, and keep all other prop bytes exact.
All earlier 83 presets passed with their original comparison rules.

All 76 pickup-enabled library tests and seven regular integration tests
passed. The separate upstream clip channel test passed against the pinned
checkout. The traversal and default builds passed 71 and 42 library tests
respectively. All three passed all-target Clippy with warnings denied.

At `efab728`, four `door`, three `threshold` and three `drawer` presets
matched live solves at six decimals. Nine differed only in pose zero signs.
For `threshold/PressGate14` the handle quaternion also had one opposite
zero sign in its X component at frame 86 (zero-based). The comparison
allows signed zeros in moving prop rotations for that one new preset.
Events, geometry, scale, positions and all nonzero values matched exactly.
The previous 110 presets passed under their existing rules.

Release tests passed for the interaction build (79 library and seven
integration tests), the separate upstream clip check, and the pickup
and default libraries (76 and 42 tests). All three builds passed strict
all-target Clippy.

## Python tool encoding

Commit `525e1ab` makes text files, command output and child Python streams
use UTF-8. Three comparison tests passed with an ASCII locale and Python
UTF-8 mode disabled. Release tests passed before and after the change
with default and all features. The separate upstream clip test passed
against the revision in `UPSTREAM`.

## Upstream sync, 2 January 2027

The pin moved from `bbd381a` to `f2fcfed`. The two commits between them add a
web gallery and README links. No engine file changed, so the version stays 6.5.0.
Against `f2fcfed`, 13 lanes of 200 random cases found no difference beyond the
classes in the [README](../README.md#how-the-port-is-checked). All 120 presets
matched under their existing rules, and the browser build agreed on 300 of 300
cases. Release tests and strict Clippy passed with default and all features.

## Upstream release 6.5.1, 2 January 2027

The pin moved from `f2fcfed` to `2d329f2`, which is release 6.5.1. The catalog
grew from 200 to 500 listed presets and retired 11 ids, which still resolve to
their old settings. No file under `skills65/engine`, `skills65/variants` or
`skills65/models` changed.

| Feature | Listed presets | Total |
|---|---:|---:|
| `skills-move` | 38 | 38 |
| `skills-actions` | 26 | 64 |
| `skills-steps` | 7 | 71 |
| `skills-air` | 18 | 89 |
| `skills-traversal` | 27 | 116 |
| `skills-pickup` | 31 | 147 |
| `skills-interaction` | 16 | 163 |

Four retired ids in these families generate too, so the comparison covers 167.
Three new presets took branches the port did not have:

- `pick/Low` bends below the waist and moves the body until the arm reaches.
- `pick/Lateral` takes a supporting step to the side.
- `pass/Abort` drops a reach halfway, without hinting at it beforehand.

All 167 match fresh solves from `2d329f2` under the existing rules. The default
sweep covered 13 lanes of 1,000 random cases and found no difference beyond the
classes in the [README](../README.md#how-the-port-is-checked). Two of the 278
pinned cases changed, both catalog listings. The browser build agreed on 600 of
600 cases. Release tests and strict Clippy passed with default and all features.

Not ported: the new `skills65/gift` engine, which generates 234 presets (180
daily-life actions, 45 solo actions and 9 field tasks), and the other
controllers that `scripts/upstream.sh status` names. Picking an object up from
the floor is refused, since no listed preset does so.

Engine output and speed are unchanged, so the timings and the
chart stay as they were. The example page was rebuilt with the 6.5.1 engine. Its
recorded clips are identical to the ones in the 6.5.0 page.
