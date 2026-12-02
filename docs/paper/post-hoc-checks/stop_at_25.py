"""Share of genes that stopped at the earliest possible point (25 trees) in each current-rule run of the
pre-specified test, and in every run of a dataset (28 November 2026, post hoc, after review).

usage: python3 -I stop_at_25.py <returned archive>/jobs > stop_at_25.out
"""
import sys
from pathlib import Path
import pandas as pd
J = Path(sys.argv[1])
rows = {}
for d in sorted(J.iterdir()):
    if not d.is_dir(): continue
    ds, seed = d.name.rsplit('-', 1)
    for arm in ('native_cross', 'reference_cross', 'native_same', 'reference_original'):
        f = d / arm / 'trees.csv'
        if f.exists():
            t = pd.read_csv(f).astype({'target': str}).set_index('target').trees
            rows[(ds, arm, seed)] = t
for (ds, arm, seed), t in sorted(rows.items()):
    print(f'{ds:13s} {arm:19s} {seed} n={len(t)} min={t.min()} share_at_25={(t==25).mean():.4f} median={t.median()} mean={t.mean():.2f}')
print('# genes at 25 in EVERY current-rule run (both tools, all seeds) per dataset')
for ds in sorted({k[0] for k in rows}):
    cur = [t for (d, a, s), t in rows.items() if d == ds and a in ('native_cross', 'reference_cross')]
    df = pd.concat(cur, axis=1, join='inner')
    allat = (df == 25).all(axis=1).mean()
    print(f'{ds:13s} runs={df.shape[1]} genes={df.shape[0]} share_at_25_in_every_run={allat:.4f}')
