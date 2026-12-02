"""K562 (Norman) holdout: reproduce the published summary from the old per-seed rankings with the
unchanged `holdout.summarise`, then run it on the 0.7.0 rankings, and derive the coverage/diagnostic
numbers the paper quotes.  Run with python3 -I -B.  Writes only under OUT."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import json
import numpy as np
import pandas as pd

PK = Path('<local working copy>/RustScenic-Preprint-20261120/rerun-070-20261128/rustscenic-rerun-070')
OLD = Path('<repository root>/docs/paper/minerva-final/returned')
NEW = Path('<local working copy>/RustScenic-Rerun-070-Results-20261130/extracted/k562')
OUT = Path(sys.argv[1])
sys.path[:0] = [str(PK / 'families/k562'), str(PK)]
from holdout import summarise  # unchanged

SEEDS = (777, 778, 779)


def stage(name, source):
    work = OUT / name
    for seed in SEEDS:
        d = work / f'jobs/holdout-{seed}/evaluation'
        d.mkdir(parents=True, exist_ok=True)
        link = d / 'rankings.csv'
        if not link.exists():
            link.symlink_to(source / f'jobs/holdout-{seed}/evaluation/rankings.csv')
    summarise(work)
    return work / 'holdout-summary'


def same(a, b):
    a, b = pd.read_csv(a), pd.read_csv(b)
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return False
    num = a.select_dtypes('number').columns
    return bool(np.allclose(a[num], b[num], rtol=1e-12, atol=1e-15, equal_nan=True)
                and a.drop(columns=num).equals(b.drop(columns=num)))


report = {}
old_sum = stage('old', OLD)
new_sum = stage('new', NEW)
for f in ('macro-metrics.csv', 'paired-differences.csv'):
    report[f'reproduced_old_{f}'] = same(old_sum / f, OLD / 'holdout-summary' / f)
    report[f'reproduced_returned_070_{f}'] = same(new_sum / f, NEW / 'holdout-summary' / f)

# Frozen pySCENIC rows and evaluation-only outputs should be identical between the runs.
for seed in SEEDS:
    o = pd.read_csv(OLD / f'jobs/holdout-{seed}/evaluation/rankings.csv')
    n = pd.read_csv(NEW / f'jobs/holdout-{seed}/evaluation/rankings.csv')
    # pySCENIC rows: every column except shared_final_TF (which depends on the RustScenic network).
    keep = lambda f: f[f.method.eq('reference')].drop(columns='shared_final_TF').reset_index(drop=True)
    report[f'seed{seed}_reference_rows_identical'] = keep(o).equals(keep(n))
    # Pearson and tied rows: the AP columns (expected_hits_at_final_degree uses RustScenic's final degree).
    base = lambda f: f[f.ranking.isin(['full_pearson', 'uniform'])][['threshold', 'TF', 'method', 'ranking', 'average_precision', 'expected_hits_at_50']].reset_index(drop=True)
    report[f'seed{seed}_pearson_uniform_AP_rows_identical'] = base(o).equals(base(n))
    for f in ('null-control-contrasts.csv',):
        report[f'seed{seed}_{f}_identical'] = pd.read_csv(OLD / f'jobs/holdout-{seed}/evaluation/{f}').equals(
            pd.read_csv(NEW / f'jobs/holdout-{seed}/evaluation/{f}'))
    report[f'seed{seed}_contrast-qc_identical'] = (json.loads((OLD / f'jobs/holdout-{seed}/evaluation/contrast-qc.json').read_text())
                                                 == json.loads((NEW / f'jobs/holdout-{seed}/evaluation/contrast-qc.json').read_text()))


def headline(summary):
    m = pd.read_csv(summary / 'macro-metrics.csv')
    d = pd.read_csv(summary / 'paired-differences.csv')
    p = m[(m.cohort == 'all') & (m.threshold == .25)].set_index(['method', 'ranking'])
    q = d[(d.cohort == 'all') & (d.threshold == .25) & (d.metric == 'average_precision')].set_index('comparison')
    e = d[(d.cohort == 'all') & (d.threshold == .25) & (d.metric == 'expected_hits_at_50')].set_index('comparison')
    out = {f'AP_{a}.{b}': p.loc[(a, b), 'average_precision'] for a, b in p.index}
    out.update({f'expected_hits50_{a}.{b}': p.loc[(a, b), 'expected_hits_at_50'] for a, b in p.index})
    out.update({f'emitted_hits50_{a}.{b}': p.loc[(a, b), 'emitted_hits_at_50'] for a, b in p.index})
    out.update({f'predictions50_{a}.{b}': p.loc[(a, b), 'predictions_at_50'] for a, b in p.index})
    for c, r in q.iterrows():
        out[f'APdiff {c}'] = (r.mean_difference, r.TF_bootstrap_low, r.TF_bootstrap_high)
    for c, r in e.iterrows():
        out[f'hitsdiff {c}'] = (r.mean_difference, r.TF_bootstrap_low, r.TF_bootstrap_high)
    # Every threshold: is final RustScenic AP below full Pearson? and vs reference
    for t in (.25, .5, 1.):
        s = m[(m.cohort == 'all') & (m.threshold == t)].set_index(['method', 'ranking']).average_precision
        out[f'thr{t}_AP rs.final / ref.final / pearson / uniform'] = (s[('rustscenic', 'final_importance')], s[('reference', 'final_importance')],
                                                                    s[('rustscenic', 'full_pearson')], s[('rustscenic', 'uniform')])
        dd = d[(d.cohort == 'all') & (d.threshold == t) & (d.metric == 'average_precision')].set_index('comparison')
        out[f'thr{t}_APdiff_vs_reference'] = tuple(dd.loc['rustscenic.final_importance minus reference.final_importance', ['mean_difference', 'TF_bootstrap_low', 'TF_bootstrap_high']])
    return out


def coverage(source):
    rows = []
    for seed in SEEDS:
        c = pd.read_csv(source / f'jobs/holdout-{seed}/evaluation/coverage.csv')
        c = c[(c.threshold == .25) & c.method.notna()]
        ev = c[c.status.eq('evaluable')]
        for method, g in ev.groupby('method'):
            rows.append(dict(seed=seed, method=method, evaluable_TFs=g.TF.nunique(),
                             raw_TFs=int((g.raw_edges > 0).sum()), final_TFs=int((g.final_edges > 0).sum()),
                             TFs_in_predictors=int(g.TF_in_predictors.sum()), not_in_predictors=int((~g.TF_in_predictors).sum())))
        all_tfs = c.TF.nunique()
        insufficient = pd.read_csv(source / f'jobs/holdout-{seed}/evaluation/coverage.csv')
        insufficient = insufficient[(insufficient.threshold == .25) & insufficient.status.eq('insufficient_cells')].TF.tolist()
        rows.append(dict(seed=seed, method='(targets)', evaluable_TFs=all_tfs, insufficient=','.join(insufficient)))
    return pd.DataFrame(rows)


def nulls(source):
    out = []
    for seed in SEEDS:
        n = pd.read_csv(source / f'jobs/holdout-{seed}/evaluation/null-control-contrasts.csv')
        n = n[(n.threshold == .25) & n.status.eq('evaluable')]
        out += list(n.response_genes / n.eligible_genes)
    return min(out), max(out)


hold = {'old': headline(old_sum), 'new': headline(new_sum)}
cov = {'old': coverage(OLD), 'new': coverage(NEW)}
for k, v in cov.items():
    v.to_csv(OUT / f'coverage-{k}.csv', index=False)
report['null_fraction_range_old'] = nulls(OLD)
report['null_fraction_range_new'] = nulls(NEW)

lines = ['# K562 holdout comparison', '', json.dumps(report, indent=1, default=float), '']
keys = list(hold['old'])
for k in keys:
    o, n = hold['old'][k], hold['new'].get(k)
    lines.append(f'{k}: OLD {o} | NEW {n}')
for k in ('old', 'new'):
    lines += ['', f'coverage {k}', cov[k].to_string()]
(OUT / 'k562-summary.txt').write_text('\n'.join(map(str, lines)) + '\n')
print('\n'.join(map(str, lines)))
