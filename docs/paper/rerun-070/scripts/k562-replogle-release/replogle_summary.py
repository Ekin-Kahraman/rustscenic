"""Summarise the Replogle scorer outputs (old reproduction and 0.7.0) for the values the paper quotes.
The coverage-macro and matched-budget-macro blocks are copied verbatim from recalibration/make_report.py
(lines 36-65), with only the input/output paths changed.  Run with python3 -I -B."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

S = Path(sys.argv[1])
RP = Path('<repository root>/docs/paper/recalibration')


def make_report_blocks(B):
    coverage = pd.read_csv(B / 'summary/coverage-per-TF.csv')
    cov = coverage[coverage.primary_roster & coverage.threshold.eq(.5)]
    cov_rows = []
    for (dataset, method), a in cov.groupby(['dataset', 'method']):
        per_seed = a.groupby('seed').apply(lambda f: pd.Series({
            'roster_TFs': len(f), 'TFs_with_predictions': int(f.edges.gt(0).sum()),
            'rank_evaluable_TFs': int(f.status.eq('evaluable').sum()),
            'rank_evaluable_with_predictions': int((f.status.eq('evaluable') & f.edges.gt(0)).sum()),
            'mean_eligible_edges': f.edges.mean(),
            'motif_and_predictor_available': int((f.in_training_predictors & f.motif_annotation_present).sum())}))
        cov_rows.append(dict(dataset=dataset, method=method, **per_seed.mean().to_dict(),
                             all_roster_emitted_hits50=a.emitted_hits50.mean(),
                             all_roster_predictions50=a.emitted_predictions50.mean(),
                             all_roster_pooled_precision=a.emitted_hits50.sum() / a.emitted_predictions50.sum()
                             if a.emitted_predictions50.sum() else float('nan')))
    cov_summary = pd.DataFrame(cov_rows)
    matched = pd.read_csv(B / 'summary/matched-budget-per-TF.csv')
    matched_rows = []
    for (dataset, threshold), a in matched[matched.primary_roster].groupby(['dataset', 'threshold']):
        a = a.copy()
        a['original_precision'] = a.original_hits / a.budget
        a['experimental_precision'] = a.diverse_hits / a.budget
        means = a.groupby('TF').mean(numeric_only=True)
        matched_rows.append(dict(dataset=dataset, threshold=threshold, TFs=len(means),
                                 original_precision=means.original_precision.mean(),
                                 experimental_precision=means.experimental_precision.mean(),
                                 original_hits=means.original_hits.mean(), experimental_hits=means.diverse_hits.mean()))
    return cov_summary, pd.DataFrame(matched_rows)


lines = []
res = {}
for v in ('old', 'new'):
    B = S / f'replogle/score-{v}'
    cov, mat = make_report_blocks(B)
    cov.to_csv(B / 'summary/coverage-macro.csv', index=False)
    mat.to_csv(B / 'summary/matched-budget-macro.csv', index=False)
    if v == 'old':
        for name, frame in (('coverage-macro.csv', cov), ('matched-budget-macro.csv', mat)):
            pub = pd.read_csv(RP / 'summary' / name)
            num = pub.select_dtypes('number').columns
            ok = pub.shape == frame.shape and np.allclose(pub[num], frame[num], rtol=1e-10, equal_nan=True)
            lines.append(f'old reproduces published {name}: {ok}')
    macro = pd.read_csv(B / 'summary/macro-metrics.csv')
    diffs = pd.read_csv(B / 'summary/paired-differences.csv')
    res[v] = dict(macro=macro, diffs=diffs, cov=cov, mat=mat)

methods = ['original', 'diverse_importance', 'reference', 'full_pearson', 'uniform', 'native_raw', 'reference_raw']
lines.append('\nTable S18 (primary roster, threshold 0.5): AP')
for v in ('old', 'new'):
    m = res[v]['macro']
    t = m[m.roster.eq('primary') & m.threshold.eq(.5)].pivot(index='dataset', columns='method', values='average_precision')[methods]
    lines.append(f'{v}\n' + t.to_string(float_format=lambda x: f'{x:.6f}'))

lines.append('\nPaired differences, primary roster, threshold 0.5')
for v in ('old', 'new'):
    d = res[v]['diffs']
    t = d[d.roster.eq('primary') & d.threshold.eq(.5)][['dataset', 'comparison', 'TFs', 'mean_AP_difference', 'TF_bootstrap_low', 'TF_bootstrap_high']]
    lines.append(f'{v}\n' + t.to_string(index=False, float_format=lambda x: f'{x:+.6f}'))

lines.append('\nPearson above both RustScenic configurations at all thresholds and rosters? (min Pearson minus max(original, diverse))')
for v in ('old', 'new'):
    m = res[v]['macro']
    w = m.pivot_table(index=['dataset', 'roster', 'threshold'], columns='method', values='average_precision')
    gap = w.full_pearson - w[['original', 'diverse_importance']].max(axis=1)
    lines.append(f'{v}: all positive = {bool((gap > 0).all())}; smallest gap {gap.min():.6f} at {gap.idxmin()}')
    # RustScenic vs pySCENIC final ordering per cell
    order = (w[['original', 'diverse_importance']].min(axis=1) > w.reference)
    lines.append(f'{v}: both RustScenic configurations above pySCENIC final in {int(order.sum())} of {len(order)} dataset/roster/threshold cells')
    lines.append(f'{v}: original above pySCENIC in {int((w.original > w.reference).sum())} of {len(w)}; diverse above pySCENIC in {int((w.diverse_importance > w.reference).sum())} of {len(w)}; '
                 f'original above tied in {int((w.original > w.uniform).sum())} of {len(w)}')
    lines.append(w[['original', 'diverse_importance', 'reference', 'full_pearson', 'uniform']].to_string(float_format=lambda x: f'{x:.5f}'))

lines.append('\nCoverage macro (primary, 0.5): mean TFs with predictions per seed')
for v in ('old', 'new'):
    c = res[v]['cov']
    lines.append(f'{v}\n' + c[['dataset', 'method', 'roster_TFs', 'TFs_with_predictions', 'mean_eligible_edges']].to_string(index=False))
lines.append('\nMatched-budget macro precision (primary)')
for v in ('old', 'new'):
    lines.append(f'{v}\n' + res[v]['mat'].to_string(index=False))

text = '\n'.join(lines)
(S / 'replogle/replogle-summary.txt').write_text(text + '\n')
print(text)
