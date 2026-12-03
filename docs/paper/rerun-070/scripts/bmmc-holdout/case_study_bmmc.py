"""BMMC part of validation/biological_case_study/case_study.py, pointed at a chosen results folder.

Imports assess, score_sets and verify_rank_cache unchanged from the repository.
Differences from case_study.run(): the results folder is an argument; the
training-topic diagnostic (needs cell-topic.parquet, not returned by the 0.7.0
rerun) and the Kang part (needs new external scores) are skipped. The BMMC loop
body is otherwise copied line for line.
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, '<repository root>/validation/biological_case_study')
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from case_study import assess, score_sets, verify_rank_cache, MARKERS

p = argparse.ArgumentParser()
p.add_argument('--results', type=Path, required=True)
p.add_argument('--label', required=True)
p.add_argument('--out', type=Path, required=True)
a = p.parse_args()
root = Path('<local working copy>')
inputs = root / 'RustScenic-Paper-Validation-20261106/rustscenic-paper-validation/holdout-inputs'
bio = a.results
bmeta = pd.read_csv(inputs / 'cell-metadata.tsv', sep='\t', dtype={'donor': str}).set_index('cell')
test = bmeta.index[bmeta.split.eq('test')]
with h5py.File(inputs / 'rna.h5') as h:
    genes, cells = h['features'].asstr()[:].tolist(), h['cells'].asstr()[:].tolist()
    x = sparse.csr_matrix((h['data'][:], h['indices'][:], h['indptr'][:]), shape=(len(cells), len(genes)))
expression = pd.DataFrame(x[:, [genes.index(tf) for tf in MARKERS]].toarray(), index=cells, columns=MARKERS)
contributions = sparse.load_npz(root / 'RustScenic-Biological-Fidelity-20261107/rna-rank-contributions.npz')
assert contributions.shape == x.shape and cells == bmeta.index.tolist()
verify_rank_cache(x, contributions)
records, checks = [], []
metas = {'BMMC': bmeta}

def add(frame, cohort, n, seed, method, measurement):
    if cohort == 'BMMC':
        frame = frame.loc[test]
    records.extend(assess(frame, metas[cohort], cohort, n, seed, method, measurement))

add(expression, 'BMMC', 20000, 0, 'expression', 'TF expression')
for n in (5000, 20000):
    for seed in (777, 778, 779):
        pair = bio / f'bmmc-train{n}-seed{seed}'
        for method in ('rustscenic', 'reference'):
            sets = json.loads((pair / method / 'regulons.json').read_text())
            marker_sets = {tf: sets[tf] for tf in MARKERS if tf in sets}
            frame = pd.read_parquet(pair / f'{method}-common-scorer.parquet')
            recalculated = score_sets(contributions, genes, cells, marker_sets)
            if marker_sets:
                error = float(np.max(np.abs(recalculated.loc[frame.index].to_numpy() - frame[recalculated.columns].to_numpy())))
                if error > 1e-12:
                    raise ValueError('Cached ranking does not reproduce saved scores')
            else:
                error = 0.
            checks.append(dict(training_cells=n, seed=seed, method=method, max_abs_cached_scorer_error=error))
            add(frame, 'BMMC', n, seed, method, 'Gene activity')
            regions = pd.read_parquet(pair / f'{method}-regions-common-scorer.parquet')
            add(regions, 'BMMC', n, seed, method, 'Observed-region activity')
            for repeat in range(5):
                rng = np.random.default_rng(20261106 + repeat)
                random = {tf: sorted(rng.choice([g for g in genes if g != tf], len(targets), replace=False))
                          for tf, targets in sorted(marker_sets.items())}
                random_scores = score_sets(contributions, genes, cells, random).loc[test]
                for row in assess(random_scores, bmeta, 'BMMC', n, seed, method, 'Random-target gene activity'):
                    row['repeat'] = repeat; records.append(row)
            no_self = {tf: [g for g in targets if g != tf] for tf, targets in marker_sets.items()}
            no_self = {tf: v for tf, v in no_self.items() if v}
            add(score_sets(contributions, genes, cells, no_self), 'BMMC', n, seed, method, 'Gene activity without self')
result = pd.DataFrame(records)
a.out.mkdir(parents=True, exist_ok=True)
result.to_csv(a.out / f'{a.label}-lineage-donor-results.csv', index=False)
keys = ['cohort', 'training_cells', 'method', 'measurement', 'TF']
assessed = result[result.status.eq('assessed')]
donor = assessed.groupby(keys + ['donor'])[['auroc', 'rank_biserial', 'mean_difference']].mean().reset_index()
summary = donor.groupby(keys).agg(donors=('donor', 'nunique'), mean_auroc=('auroc', 'mean'),
    min_donor_auroc=('auroc', 'min'), max_donor_auroc=('auroc', 'max'),
    mean_difference=('mean_difference', 'mean')).reset_index()
summary.to_csv(a.out / f'{a.label}-lineage-summary.csv', index=False)
presence = result[result.measurement.eq('Gene activity')].groupby(['training_cells', 'method', 'TF', 'seed']).status.first()
presence.reset_index().to_csv(a.out / f'{a.label}-lineage-presence.csv', index=False)
(a.out / f'{a.label}-scorer-checks.json').write_text(json.dumps(checks, indent=1) + '\n')
print(summary[summary.TF.isin(['SPI1', 'GATA1'])].to_string(index=False))
