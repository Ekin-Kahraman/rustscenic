"""Rebuild Table S16 (tables/rna-reference-recovery.csv) from per-run reference-recovery.json files.

Step 1 (old): flatten the 6 November returned runs and check them against the returned
evidence CSV (evidence/biology/returned/rna-reference-recovery.csv), then apply the
groupby from validation/paper/build.py (lines 107-110) and check against tables/rna-reference-recovery.csv.
Step 2 (new): same flattening for the 0.7.0 RustScenic runs, with pySCENIC ('reference') rows kept
from the 6 November return, then the same groupby.
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

OLD = Path(sys.argv[1])        # .../RustScenic-Biology-Results-Audit-20261106/returned/results
NEW = Path(sys.argv[2])        # .../extracted/holdout/results
REPO = Path(sys.argv[3])       # .../rustscenic-biological-fidelity/docs/paper
OUT = Path(sys.argv[4])

COLS = ['average_precision', 'reference_prevalence', 'retained_reference_recall', 'retained_hits_over_uniform']


def flatten(results, method):
    rows = []
    for ds in ('hESC', 'mDC', 'mESC'):
        for seed in (777, 778, 779):
            run = f'rna-{ds}-seed{seed}'
            for r in json.loads((results / run / method / 'reference-recovery.json').read_text()):
                row = {k: v for k, v in r.items() if k != 'per_tf'}
                rows.append({'run': run, 'method': method, **row})
    return pd.DataFrame(rows)


def aggregate(frame):
    # identical to validation/paper/build.py lines 108-109
    return frame.groupby(['reference', 'method', 'stage'])[COLS].mean().reset_index()


old = pd.concat([flatten(OLD, 'rustscenic'), flatten(OLD, 'reference')], ignore_index=True)
returned = pd.read_csv(REPO / 'evidence/biology/returned/rna-reference-recovery.csv')
key = ['run', 'method', 'reference', 'stage']
m = returned.merge(old, on=key, suffixes=('_ret', '_json'))
assert len(m) == len(returned) == len(old) == 48, (len(m), len(returned), len(old))
worst = 0.0
for c in [c for c in returned.columns if c not in key]:
    a, b = m[c + '_ret'].astype(float), m[c + '_json'].astype(float)
    both_nan = a.isna() & b.isna()
    worst = max(worst, float((a - b)[~both_nan].abs().max() or 0))
    assert ((a - b).abs()[~both_nan] < 1e-12).all() and (a.isna() == b.isna()).all(), c
print(f'old per-run JSON vs returned evidence CSV: 48 rows, max abs diff {worst:.2e}')

old_table = aggregate(returned)
published = pd.read_csv(REPO / 'tables/rna-reference-recovery.csv')
cmp = published.merge(old_table, on=['reference', 'method', 'stage'], suffixes=('_pub', '_rebuilt'))
assert len(cmp) == len(published) == 16
d = max(float((cmp[c + '_pub'] - cmp[c + '_rebuilt']).abs().max(skipna=True)) for c in COLS)
print(f'rebuilt old Table S16 source vs tables/rna-reference-recovery.csv: max abs diff {d:.2e}')

new = pd.concat([flatten(NEW, 'rustscenic'), flatten(OLD, 'reference')], ignore_index=True)
new.to_csv(OUT / 'rna-reference-recovery-per-run-070.csv', index=False)
new_table = aggregate(new)
new_table.to_csv(OUT / 'rna-reference-recovery-070.csv', index=False)
both = published.merge(new_table, on=['reference', 'method', 'stage'], suffixes=('_pub', '_070'))
both.to_csv(OUT / 'rna-reference-recovery-pub-vs-070.csv', index=False)
pd.set_option('display.width', 250)
print(both.to_string(index=False, float_format=lambda v: f'{v:.6f}'))

# per-seed AP for figure dots and spread
per_seed = new[new.method.eq('rustscenic')].pivot_table(index=['reference', 'stage'], columns='run',
                                                         values='average_precision', aggfunc='first')
print(per_seed.to_string(float_format=lambda v: f'{v:.6f}'))
old_seed = old[old.method.eq('rustscenic')].pivot_table(index=['reference', 'stage'], columns='run',
                                                        values='average_precision', aggfunc='first')
old_seed.to_csv(OUT / 'old-rustscenic-per-seed-ap.csv')
per_seed.to_csv(OUT / 'new-rustscenic-per-seed-ap.csv')
