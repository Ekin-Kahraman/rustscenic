#!/usr/bin/env bash
# Usage, on the Minerva login node, from this folder:  bash start.sh acc_DiseaseGeneCell
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "$0")" && pwd)
ACCOUNT=${1:?Usage: bash start.sh acc_DiseaseGeneCell}
BASE=$(cd -- "$ROOT/.." && pwd)
WORK=${RUSTSCENIC_WORK:-"$ROOT/work"}
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
mkdir -p "$WORK"
source "$ROOT/lib/pick-python.sh"
PYTHON_BIN=$(pick_python "$WORK" "$ROOT")
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PYTHON_BIN")")/lib"
exec "$PYTHON_BIN" "$ROOT/orchestrate.py" submit "$ACCOUNT" "$BASE" "$WORK"
