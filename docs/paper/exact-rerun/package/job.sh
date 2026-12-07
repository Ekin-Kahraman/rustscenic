#!/usr/bin/env bash
# Run by LSF only: one job of the plan, or the collector.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "$0")" && pwd)
JOB=$1
WORK=$2
PYTHON_BIN=$3
RESUME=${4:-}
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=16
if [[ "$JOB" == collect ]]; then
  exec "$PYTHON_BIN" "$ROOT/orchestrate.py" collect "$WORK"
fi
exec "$PYTHON_BIN" "$ROOT/orchestrate.py" worker "$JOB" "$WORK" ${RESUME:+--resume}
