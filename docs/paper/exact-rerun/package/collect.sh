#!/usr/bin/env bash
# Only needed if the collector job was not accepted by LSF: run after all jobs have ended.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "$0")" && pwd)
BASE=$(cd -- "$ROOT/.." && pwd)
WORK=${RUSTSCENIC_WORK:-"$ROOT/work"}
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
mkdir -p "$WORK"
source "$ROOT/lib/pick-python.sh"
PYTHON_BIN=$(pick_python "$WORK" "$ROOT")
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PYTHON_BIN")")/lib"
exec "$PYTHON_BIN" "$ROOT/orchestrate.py" collect "$WORK"
