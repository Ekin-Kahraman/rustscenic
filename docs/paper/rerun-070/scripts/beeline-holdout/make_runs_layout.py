"""Lay out the 0.7.0 b-rna networks as beeline_score.py expects: <runs>/<dataset>/native_cross-<seed>.parquet plus a
.json cost record. The parquet is a symlink to the returned network.parquet (unchanged). The .json fields mirror
beeline_arms.py (seconds from complete.json's gene_network stage; trees = per-target importance sum); they only feed
beeline_score.py's cost table, which this comparison does not use."""
import json, sys
from pathlib import Path
import pandas as pd
new, runs = Path(sys.argv[1]), Path(sys.argv[2])
for ds in ('hESC', 'mDC', 'mESC'):
    (runs / ds).mkdir(parents=True, exist_ok=True)
    for seed in (777, 778, 779):
        src = new / f'rna-{ds}-seed{seed}/rustscenic'
        link = runs / ds / f'native_cross-{seed}.parquet'
        if not link.exists():
            link.symlink_to(src / 'network.parquet')
        net = pd.read_parquet(src / 'network.parquet')
        trees = net.groupby('target').importance.sum()
        meta = {'arm': 'native_cross', 'seed': seed, 'dataset': ds,
                'seconds': json.loads((src / 'complete.json').read_text())['stages']['gene_network'],
                'edges': len(net), 'trees_mean': float(trees.mean()), 'trees_median': float(trees.median()),
                'note': 'b-rna 0.7.0 network.parquet; cost fields not used'}
        (runs / ds / f'native_cross-{seed}.json').write_text(json.dumps(meta, indent=2) + '\n')
print('ok')
