#!/usr/bin/env bash
# After every job has ended: resubmits only jobs with an unfinished arm; finished arms are kept.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "$0")" && pwd)
ACCOUNT=${1:?Usage: bash retry.sh acc_DiseaseGeneCell}
BASE=$(cd -- "$ROOT/.." && pwd)
WORK=${RUSTSCENIC_WORK:-"$ROOT/work"}
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
mkdir -p "$WORK"
source "$ROOT/lib/pick-python.sh"
PYTHON_BIN=$(pick_python "$WORK" "$ROOT")
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PYTHON_BIN")")/lib"
exec "$PYTHON_BIN" "$ROOT/orchestrate.py" retry "$ACCOUNT" "$BASE" "$WORK"
