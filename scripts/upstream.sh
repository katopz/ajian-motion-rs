#!/usr/bin/env bash
# Where upstream stands, and how to get it as the reference engine.
#
#   scripts/upstream.sh status      what upstream changed since the port's pin
#   scripts/upstream.sh oracle [REV]  check REV (default: the pin) out as the oracle
#
# The pin is UPSTREAM. AJIAN_ORACLE overrides the clone,
# AJIAN_VENV the Python environment. `status` exits 0 when the port is current
# and 10 when upstream moved.
set -euo pipefail
cd "$(dirname "$0")/.."
PIN="$(cat UPSTREAM)"
ORACLE="${AJIAN_ORACLE:-.raw/ajian-motion}"
VENV="${AJIAN_VENV:-$(dirname "$ORACLE")/ajian-venv}"
URL=https://github.com/Ajian-Motion/ajian-motion
# Whatever can change an output byte. The rest is prose, tests and the viewer.
ENGINE=(motion.py movement runtime model rig.json examples requirements.txt skills65/*.json)
# Upstream's, and not in the port: said on every run, so that "current" never hides it.
UNPORTED=(skills65/engine skills65/gift skills65/variants skills65/models skills65/solve.py skills65/scenery65.py)

fetch() {
    [ -e "$ORACLE/.git" ] || git clone -q "$URL" "$ORACLE"
    git -C "$ORACLE" fetch -q --tags origin
}

case "${1:-}" in
status)
    fetch
    head="$(git -C "$ORACLE" rev-parse origin/HEAD)"
    if [ "$head" = "$PIN" ]; then
        echo "current: the port is at upstream's head ${PIN:0:7}"
        echo "not ported: ${UNPORTED[*]}"
        exit 0
    fi
    echo "upstream moved: ${PIN:0:7} -> ${head:0:7}"
    git -C "$ORACLE" log --oneline "$PIN..$head"
    echo
    echo "engine (port these):"
    git -C "$ORACLE" diff --stat=100 "$PIN" "$head" -- "${ENGINE[@]}"
    echo
    echo "not ported, and changed:"
    git -C "$ORACLE" diff --shortstat "$PIN" "$head" -- "${UNPORTED[@]}"
    echo
    echo "elsewhere (a new folder here may be a new engine):"
    git -C "$ORACLE" diff --dirstat=files,1 "$PIN" "$head"
    echo
    echo "upstream tests and documents (read for intent, new flags, licences):"
    git -C "$ORACLE" diff --stat=100 "$PIN" "$head" -- tests docs learning licenses LICENSE NOTICE.md CHANGELOG.md README.md
    exit 10
    ;;
oracle)
    fetch
    rev="${2:-$PIN}"
    # Untracked files stay; tracked edits make git refuse, which is right.
    git -C "$ORACLE" checkout -q --detach "$rev"
    if [ ! -x "$VENV/bin/python" ]; then
        uv venv -q --python 3.11 "$VENV"
        uv pip install -q --python "$VENV/bin/python" numpy==2.4.6 scipy==1.17.1
    fi
    echo "oracle: $ORACLE at $(git -C "$ORACLE" rev-parse --short HEAD), $("$VENV/bin/python" -c 'import numpy, scipy; print("numpy", numpy.__version__, "scipy", scipy.__version__)')"
    echo "upstream asks for: $(tr '\n' ' ' < "$ORACLE/requirements.txt")"
    ;;
*)
    sed -n '2,11p' "$0" | cut -c3-
    exit 2
    ;;
esac
