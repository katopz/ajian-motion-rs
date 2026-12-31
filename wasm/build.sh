#!/bin/sh
# Builds the browser engine: wasm/build.sh, with any further cargo arguments.
# Panic messages name source files; the remap keeps the home folder out of them.
set -eu
cd "$(dirname "$0")"
RUSTFLAGS="-C target-feature=+simd128 --remap-path-prefix=$HOME=~" \
  exec cargo build --release --target wasm32-unknown-unknown "$@"
