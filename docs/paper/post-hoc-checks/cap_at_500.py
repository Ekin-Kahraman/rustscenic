"""Share of genes whose original-rule fit would reach the 500-tree ceiling of rustscenic.pipeline.run,
in each original-rule run of the pre-specified test (1 December 2026, post hoc, after review).

A gene is counted when the uncapped run fitted at least 500 trees, so a 500-tree ceiling would have
stopped it before the original rule did.

usage: python3 -I cap_at_500.py <returned archive>/jobs > cap_at_500.out
"""
import sys
from pathlib import Path
import pandas as pd
J = Path(sys.argv[1])
for d in sorted(J.iterdir()):
    if not d.is_dir(): continue
    ds, seed = d.name.rsplit('-', 1)
    for arm in ('native_same', 'reference_original'):
        f = d / arm / 'trees.csv'
        if f.exists():
            t = pd.read_csv(f).trees
            print(f'{ds:13s} {arm:19s} {seed} n={len(t)} share_at_or_above_500={(t >= 500).mean():.4f} max={t.max()}')
