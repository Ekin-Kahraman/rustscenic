"""Check the local replay on the 6 Nov networks against the HPC returns (scores and folds)."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
RS = Path('<local working copy>')
conf = RS / 'RustScenic-Confirmation-Results-Audit-20261107/returned/biology'
scor = RS / 'RustScenic-Scoring-Results-Audit-20261108/returned'
dirr = RS / 'Huangfu-Directional-Results-20261109/extracted/biology'
out = Path(sys.argv[1])
scor_ver = json.loads((scor / 'biology/seeded/verification.json').read_text())['records']
dir_ver = json.loads((dirr / 'verification.json').read_text())['records']
rows = []
def cmp_folds(a, b):
    same = sum(x['confusion_matrix'] == y['confusion_matrix'] for x, y in zip(a['folds'], b['folds']))
    diff = max(abs(x['macro_f1'] - y['macro_f1']) for x, y in zip(a['folds'], b['folds']))
    return same, len(a['folds']), diff
for p in sorted(out.glob('*-*.json')):
    local = json.loads(p.read_text()); n, seed = local['training_cells'], local['seed']
    ret = json.loads((conf / f'{n}-{seed}/assessment.json').read_text())
    assert ret['common_tfs'] == local['common_tfs']
    for name, r in local['results'].items():
        if name.endswith('-dirpkg'):
            method, mode = name.split('-')[0], name.split('-')[1]
            rec = [x for x in dir_ver if x['training_cells'] == n and x['seed'] == seed and x['method'] == method][0]
            ref = rec['results'][mode]
        elif '-seeded-' in name:
            mode = name.split('-')[1]
            rec = [x for x in scor_ver if x['training_cells'] == n and x['inference_seed'] == seed and x['mode'] == mode][0]
            ref = rec['result']
        else:
            ref = ret['results'][name]
        same, total, diff = cmp_folds(r, ref)
        rows.append(dict(n=n, seed=seed, name=name, identical_confusions=f'{same}/{total}', max_abs_f1_diff=diff))
    # score checks
    for method in ('rustscenic', 'reference'):
        for mode in ('union', 'signed'):
            f = out / f'{n}-{seed}-{method}-{mode}-shared.parquet'
            if f.exists():
                a = pd.read_parquet(f); b = pd.read_parquet(conf / f'{n}-{seed}/{method}-{mode}-shared.parquet')
                rows.append(dict(n=n, seed=seed, name=f'score {method}-{mode}-shared', max_abs_score_diff=float(np.abs(a[b.columns].to_numpy() - b.to_numpy()).max())))
        f = out / f'{n}-{seed}-{method}-directional.parquet'
        if f.exists():
            a = pd.read_parquet(f); b = pd.read_parquet(dirr / f'{n}-{seed}-{method}-directional.parquet')
            rows.append(dict(n=n, seed=seed, name=f'score {method}-directional', max_abs_score_diff=float(np.abs(a[b.columns].to_numpy() - b.to_numpy()).max())))
    for mode in ('union', 'signed'):
        f = out / f'{n}-{seed}-rustscenic-{mode}-seeded.parquet'
        if f.exists():
            a = pd.read_parquet(f); b = pd.read_parquet(scor / f'biology/seeded/{n}-{seed}-{mode}.parquet')
            rows.append(dict(n=n, seed=seed, name=f'score rustscenic-{mode}-seeded', max_abs_score_diff=float(np.abs(a[b.columns].to_numpy() - b.to_numpy()).max())))
t = pd.DataFrame(rows)
print(t.to_string(index=False))
t.to_csv(out / 'verification-against-hpc.csv', index=False)
