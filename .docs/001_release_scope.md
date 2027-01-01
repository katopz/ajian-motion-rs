# Release scope and evidence

| Revision | Change | Verification |
|---|---|---|
| `8958856` | Rust port of 6.4.0 | [Native tests](../tests/) |
| `e75196a`, `1c9d6c3` | Reconstruction, scene and text optimizations, then a timing run | [Recorded medians](../bench/results.json) for 6.4.0 |
| `6ea3eca`, `f1c3713` | Browser engine and corrected camera orientation | [Browser comparison](../wasm/check.mjs) and [example page](../docs/examples.html) |
| `7e9d281` | 6.5.0 catalog queries and finished-clip input | [Reference revision](../UPSTREAM) and [13-lane comparison](../README.md#how-the-port-is-checked) |
| `e9e0902` | Typed events, prop tracks and relief grids | [Clip channel tests](../tests/clip_extras.rs) |

With the pinned checkout in `.raw/ajian-motion`, run
`cargo test --test clip_extras -- --include-ignored`. All 200 finished clips
decoded, with 229 prop tracks (91 scaled), 1,078 named events and 23 bare
timestamps. This reader does not change the pose decoder or clip writer.

The 6.5.0 catalog supports `--find`, `--show` and `--describe`. Examples 36–65,
`--preset` and `--generate` still require the upstream full-body controllers.
Use `--check` or `Motion::from_clip` for a finished upstream JSON clip.

When changing the reference version, keep the [pinning procedure](../README.md#following-upstream)
and [compatibility contract](../BOUNDARY.md) together. Benchmark results belong to
the revision measured.
