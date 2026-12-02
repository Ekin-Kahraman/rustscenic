"""Kang tables S9 (shared scorer), S11, S13 and the case-study SPI1 transfer AUROC.

--ref-from lets the 0.7.0 run reuse SCENIC+ (reference) results computed on the
identical reference networks and common-TF rosters in the old-network replay.
Bootstrap: utility.paired_summary (seed-within-donor averaging, 10,000 draws, SEED).
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, '<local working copy>/RustScenic-Directional-Confirmation-20261108/rustscenic-directional-confirmation')
sys.path.insert(0, '<repository root>/validation/biological_case_study')
import numpy as np
import pandas as pd
from utility import paired_summary
from case_study import assess

ap = argparse.ArgumentParser()
ap.add_argument('--dir', type=Path, required=True)
ap.add_argument('--ref-from', type=Path)
a = ap.parse_args()
runs = {}
for p in sorted(a.dir.glob('*-*.json')):
    if p.name[0].isdigit():
        d = json.loads(p.read_text()); runs[(d['training_cells'], d['seed'])] = d
if a.ref_from:
    for key, d in runs.items():
        r = json.loads((a.ref_from / f'{key[0]}-{key[1]}.json').read_text())
        assert r['common_tfs'] == d['common_tfs'], key
        for k, v in r['results'].items():
            if k.startswith('reference-'):
                d['results'][k] = v

def mean(n, name, metric='macro_f1'):
    vals = {}
    for s in (777, 778, 779):
        for f in runs[(n, s)]['results'][name]['folds']:
            vals.setdefault(f['donor'], []).append(f[metric])
    return float(np.mean([np.mean(v) for v in vals.values()]))

out = {}
s9 = ['common-tf-expression', 'reference-signed-all', 'reference-signed-common', 'reference-union-all',
      'reference-union-common', 'rustscenic-signed-all', 'rustscenic-signed-common', 'rustscenic-union-all',
      'rustscenic-union-common']
out['S9_shared_scorer'] = {n: {k: mean(n, k) for k in s9} for n in (5000, 20000)}
res = lambda n, k: [runs[(n, s)]['results'][k] for s in (777, 778, 779)]
out['S11'] = {}
out['S13'] = {}
for n in (5000, 20000):
    ps = paired_summary(res(n, 'rustscenic-signed-seeded-common'), res(n, 'reference-signed-common'))['macro_f1']
    out['S11'][n] = dict(rust_native_signed=mean(n, 'rustscenic-signed-seeded-common'),
                         rust_reference_signed=mean(n, 'rustscenic-signed-common'),
                         reference_signed=mean(n, 'reference-signed-common'),
                         difference=ps['difference'], ci=ps['paired_donor_bootstrap_ci95'],
                         donor_differences=ps['donor_differences'],
                         rust_native_union=mean(n, 'rustscenic-union-seeded-common'))
    out['S13'][n] = dict(
        directional_vs_contrast=paired_summary(res(n, 'rustscenic-directional-dirpkg'), res(n, 'rustscenic-contrast-dirpkg')),
        directional_vs_scenicplus=paired_summary(res(n, 'rustscenic-directional-dirpkg'), res(n, 'reference-directional-dirpkg')))
# Case study: SPI1 union activity (corrected native scorer) on Kang monocytes, 20,000-cell networks
meta = pd.read_csv('<local working copy>/RustScenic-Confirmation-20261107/rustscenic-confirmation/external/cell-metadata.tsv',
                   sep='\t', dtype={'donor': str}).set_index('cell')
rows = []
for s in (777, 778, 779):
    frame = pd.read_parquet(a.dir / f'20000-{s}-rustscenic-union-seeded.parquet')
    rows += assess(frame, meta, 'Kang', 20000, s, 'rustscenic', 'Gene activity')
r = pd.DataFrame(rows); r = r[r.status.eq('assessed')]
donor = r.groupby(['TF', 'donor']).auroc.mean().reset_index()
out['case_study_kang_auroc_20000_rust'] = donor.groupby('TF').auroc.agg(['mean', 'min', 'max', 'count']).to_dict('index')
(a.dir / 'kang-summary.json').write_text(json.dumps(out, indent=1, default=str) + '\n')
print(json.dumps(out, indent=1, default=str))
