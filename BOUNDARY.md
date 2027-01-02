# Ajian Motion dependency and compatibility contract

Visibility: public

## Owns

The native library and CLI generate, read, check and export motion clips.
The browser adapter in `wasm/` calls the same Rust library for gaits, routes
and scenes. The optional native `skills-move` feature generates built-in
move presets from fitted parameters. The `skills-actions` feature extends
that solver with cover, balance and recovery. The `skills-steps` feature adds
straight stairs, switchbacks and corner landings with their contact cues
and scene geometry. The `skills-air` feature adds ladders, jumps and obstacle
crossings. The `skills-traversal` feature adds vaults, flight, wall landings
and momentum absorption. The `skills-pickup` feature adds standing and moving
object interaction, including the turn, hand contact and prop tracks.
The `skills-interaction` feature adds hinged doors and sliding drawers,
including the loaded gate and low shelf presets. Preset ids that upstream
retired keep their settings through `assets/skills65/compatibility.json`.
Default builds omit the fitted tables for all seven groups.
The adapter has a separate Cargo workspace for the browser toolchain.

## Does not own

Character rendering and the upstream Python controllers are outside this port,
including the `skills65/gift` engine behind 234 of the 6.5.1 presets.
The 6.5 catalog describes presets even when their generators are unavailable.
An unsupported request must report the limitation. A finished clip can still
be read and checked.

## May depend on

| Crate | Location | Used by |
|---|---|---|
| `serde` | crates.io | Typed reads of events, props and scenery from finished clips |
| `serde_json` | crates.io | Native library and browser adapter, with `preserve_order` and `float_roundtrip` |
| `thiserror` | crates.io | Native library |
| `ajian-motion` | `..` relative to `wasm/Cargo.toml` | Browser adapter |

Python provides the reference engine and comparison scripts. Node runs browser
parity tests. Neither is required by the native executable.

## Compatibility

Keep JSON key order, number formatting, refusal messages and exit codes under
test. See the [comparison results](README.md#how-the-port-is-checked) for
known differences and [release notes](.docs/001_release_scope.md) for scope.

## Drift ledger

None.
