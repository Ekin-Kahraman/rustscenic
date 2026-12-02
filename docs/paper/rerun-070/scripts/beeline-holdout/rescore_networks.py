"""Independently rescore saved networks with the frozen reference_metrics.py and compare with
the job's own reference-recovery.json (the same calls analysis_worker.py makes, lines 59-64).

Old runs: inference network = reused 28 October network (package reused-networks/), pruned = pruned-network.parquet.
New runs: inference network = network.parquet (refitted, positive weights), pruned = pruned-network.parquet.
Also checks that the positive edges of grn.parquet equal network.parquet (new runs), since the coverage
audit reads grn.parquet.
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

PKG = Path(sys.argv[1])        # 6 November rustscenic-paper-validation package (reference_metrics.py, rna-inputs, reused-networks)
OLD = Path(sys.argv[2])
NEW = Path(sys.argv[3])
sys.path.insert(0, str(PKG))
from reference_metrics import reference_metrics, retained_support  # noqa: E402

FIELDS = ['average_precision', 'reference_prevalence', 'eligible_reference_links', 'top50_fold_over_uniform',
          'retained_reference_hits', 'retained_reference_recall', 'retained_hits_over_uniform',
          'retained_hits_over_matched_original']


def check(run_dir, inference, pruned, info, folder):
    recorded = json.loads((run_dir / 'reference-recovery.json').read_text())
    worst = 0.0
    for ref in info['references']:
        truth = pd.read_csv(folder / ref['file'], sep='\t')
        for stage, net in (('inference', inference), ('motif_pruned', pruned)):
            got = reference_metrics(net, truth, info['genes'], info['tfs'])
            if stage == 'motif_pruned':
                got.update(retained_support(pruned, inference, truth, info['genes'], info['tfs']))
            rec = next(r for r in recorded if r['reference'] == ref['file'] and r['stage'] == stage)
            for f in FIELDS:
                if f in rec:
                    worst = max(worst, abs(float(got[f]) - float(rec[f])))
    return worst


overall = {'old': 0.0, 'new': 0.0}
for ds in ('hESC', 'mDC', 'mESC'):
    folder = PKG / 'rna-inputs' / ds
    info = json.loads((folder / 'input.json').read_text())
    for seed in (777, 778, 779):
        run = f'rna-{ds}-seed{seed}'
        old_dir = OLD / run / 'rustscenic'
        old_net = pd.read_parquet(PKG / f'reused-networks/{ds}-seed{seed}-rustscenic/network.parquet')
        w_old = check(old_dir, old_net, pd.read_parquet(old_dir / 'pruned-network.parquet'), info, folder)
        new_dir = NEW / run / 'rustscenic'
        net = pd.read_parquet(new_dir / 'network.parquet')
        grn = pd.read_parquet(new_dir / 'grn.parquet')
        pos = grn.loc[grn.importance > 0, ['TF', 'target', 'importance']].sort_values(['TF', 'target']).reset_index(drop=True)
        same = pos.equals(net[['TF', 'target', 'importance']].reset_index(drop=True))
        w_new = check(new_dir, net, pd.read_parquet(new_dir / 'pruned-network.parquet'), info, folder)
        overall['old'] = max(overall['old'], w_old)
        overall['new'] = max(overall['new'], w_new)
        print(f'{run}: old max abs diff {w_old:.2e}; new max abs diff {w_new:.2e}; '
              f'grn.parquet positive edges == network.parquet: {same}; new edges {len(net)}, old edges {len(old_net)}')
print('overall', overall)
