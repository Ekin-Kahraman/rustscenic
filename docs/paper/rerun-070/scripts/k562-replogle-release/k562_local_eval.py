"""Re-run the unchanged frozen K562 evaluation (rerun package holdout.evaluate) locally on returned predictions.
Arguments: job folder holding rustscenic/ and reference/, seed, inputs folder.  Writes <job>/evaluation."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
PK = Path('<local working copy>/RustScenic-Preprint-20261120/rerun-070-20261128/rustscenic-rerun-070')
sys.path[:0] = [str(PK / 'families/k562'), str(PK)]
from holdout import evaluate
job, seed, inputs = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
evaluate(job / 'evaluation', seed, inputs)
