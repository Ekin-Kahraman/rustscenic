"""Summarise the six BMMC hold-out assessment.json files (old or new return).

Aggregation follows the paper: seeds averaged within donor, then donors weighted
equally (identical to the mean of per-seed means because every seed has the same
three donors). Read-only on the input folder.
"""
import argparse, json, itertools
from pathlib import Path
import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument('--results', type=Path, required=True)   # folder holding bmmc-train*-seed*/
p.add_argument('--label', required=True)
p.add_argument('--out', type=Path, required=True)
a = p.parse_args()

rows, counts, markers, regs = [], [], [], {}
for n in (5000, 20000):
    for seed in (777, 778, 779):
        d = json.loads((a.results / f'bmmc-train{n}-seed{seed}' / 'assessment.json').read_text())
        def add(group, name, res, extra=None):
            for f in res['folds']:
                assert f['status'] == 'complete' and f['converged']
                c = np.asarray(f['confusion_matrix'], float)
                sup, pred, tp = c.sum(1), c.sum(0), np.diag(c)
                f1 = np.divide(2*tp, sup+pred, out=np.zeros(len(tp)), where=(sup+pred) > 0)
                assert abs(f1[sup > 0].mean() - f['macro_f1']) < 1e-12
                rows.append(dict(n=n, seed=seed, group=group, name=name, donor=f['donor'],
                                 macro_f1=f['macro_f1'], balanced_accuracy=f['balanced_accuracy'],
                                 features=f['features'], **(extra or {})))
        for k, v in d['results'].items():
            add('primary', k, v)
        for v in d['label_permutations']:
            add('permuted', v['name'], v, {'rep': v['permutation']})
        for v in d['size_matched_random_regulons']:
            add('random', v['method'], v['result'], {'rep': v['replicate']})
        for k, v in d['region_activity_results'].items():
            add('region', k, v)
        for k, v in d['self_target_sensitivity']['results'].items():
            add('no_self', k, v)
        counts.append(dict(n=n, seed=seed,
            rust_tfs=len(d['results']['rust_native']['signature_names']),
            reference_tfs=len(d['results']['reference_native']['signature_names']),
            common_tfs=len(d['results']['rust_common']['signature_names']),
            common_list=' '.join(d['results']['rust_common']['signature_names']),
            rust_self_target=d['self_target_sensitivity']['regulons_containing_own_tf']['rustscenic'],
            reference_self_target=d['self_target_sensitivity']['regulons_containing_own_tf']['reference']))
        for method, items in d['marker_checks'].items():
            for m in items:
                markers.append(dict(n=n, seed=seed, method=method, TF=m['TF'], status=m['status'],
                                    donor=m.get('donor'), auroc=m.get('auroc')))
        for method in ('rustscenic', 'reference'):
            regs[(n, seed, method)] = json.loads((a.results / f'bmmc-train{n}-seed{seed}' / method / 'regulons.json').read_text())

folds = pd.DataFrame(rows)
a.out.mkdir(parents=True, exist_ok=True)
folds.to_csv(a.out / f'{a.label}-folds.csv', index=False)

def summary(frame, keys):
    donor = frame.groupby(keys + ['donor'])[['macro_f1', 'balanced_accuracy']].mean().reset_index()
    return donor.groupby(keys)[['macro_f1', 'balanced_accuracy']].mean()

out = {}
prim = summary(folds[folds.group == 'primary'], ['n', 'name'])
out['primary'] = prim.round(6).reset_index().to_dict('records')
# Paired donor differences, rust_common - reference_common
d = folds[(folds.group == 'primary')].groupby(['n', 'name', 'donor'])[['macro_f1', 'balanced_accuracy']].mean()
diff = {}
for n in (5000, 20000):
    for metric in ('macro_f1', 'balanced_accuracy'):
        x = d.loc[(n, 'rust_common')][metric] - d.loc[(n, 'reference_common')][metric]
        diff[f'{n}-{metric}'] = dict(mean=float(x.mean()), donors={k: float(v) for k, v in x.items()})
out['common_difference'] = diff
out['permuted'] = summary(folds[folds.group == 'permuted'], ['n', 'name']).round(4).reset_index().to_dict('records')
out['random_seed777'] = summary(folds[(folds.group == 'random') & (folds.seed == 777)], ['n', 'name']).round(5).reset_index().to_dict('records')
out['region'] = summary(folds[folds.group == 'region'], ['n', 'name']).round(5).reset_index().to_dict('records')
out['no_self'] = summary(folds[folds.group == 'no_self'], ['n', 'name']).round(5).reset_index().to_dict('records')
out['counts'] = pd.DataFrame(counts).drop(columns='common_list').to_dict('records')
mk = pd.DataFrame(markers)
mk.to_csv(a.out / f'{a.label}-marker-checks.csv', index=False)
assessed = mk[mk.status == 'assessed']
dm = assessed.groupby(['n', 'method', 'TF', 'donor']).auroc.mean().reset_index()
out['marker_auroc'] = dm.groupby(['n', 'method', 'TF']).auroc.agg(['mean', 'min', 'max', 'count']).round(4).reset_index().to_dict('records')
pres = mk.groupby(['n', 'seed', 'method', 'TF']).status.first().reset_index()
out['marker_presence'] = pres.pivot_table(index=['n', 'method', 'TF'], values='status',
    aggfunc=lambda s: f"{(s == 'assessed').sum()}/{len(s)}").reset_index().to_dict('records')
# Seed stability, as in the 6 November audit_results.py
stab = []
for n in (5000, 20000):
    for m in ('rustscenic', 'reference'):
        for s, t in itertools.combinations((777, 778, 779), 2):
            x, y = regs[(n, s, m)], regs[(n, t, m)]; common = x.keys() & y.keys()
            edges = lambda reg: {(tf, g) for tf, genes in reg.items() for g in genes}
            ex, ey = edges(x), edges(y)
            stab.append(dict(n=n, method=m, tf_jaccard=len(common)/len(x.keys() | y.keys()),
                             edge_jaccard=len(ex & ey)/len(ex | ey),
                             median_target_jaccard=float(np.median([len(set(x[k]) & set(y[k]))/len(set(x[k]) | set(y[k])) for k in common]))))
out['seed_stability'] = pd.DataFrame(stab).groupby(['n', 'method']).mean().round(4).reset_index().to_dict('records')
(a.out / f'{a.label}-summary.json').write_text(json.dumps(out, indent=1, default=str) + '\n')
pd.DataFrame(counts).to_csv(a.out / f'{a.label}-tf-counts.csv', index=False)
print(prim.round(5).to_string())
print(json.dumps(diff, indent=1))
