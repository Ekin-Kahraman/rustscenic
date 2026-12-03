"""Call the unchanged evaluate_fits.score() (copied into diag-{old,new}/fix) and print full precision."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import pandas as pd
fix = Path(sys.argv[1]); sys.path.insert(0, str(fix))
import evaluate_fits as ef
out = []
for ds, jobs in (('k562', sys.argv[2:4]), ('rpe1', sys.argv[4:6])):
    lab = ef.labels(ds)
    for job in jobs:
        f = ef.score(ds, job, lab); f.insert(0, 'fit', Path(job).name); f.insert(0, 'dataset', ds); out.append(f)
t = pd.concat(out, ignore_index=True)[['dataset', 'fit', 'labels', 'TFs', 'AP_raw_importance', 'AP_pearson', 'AP_original', 'AP_diverse_importance']]
t.to_csv(fix / 'evaluate-fits-precise.csv', index=False)
print(t.to_string(index=False, float_format=lambda x: f'{x:.6f}'))
