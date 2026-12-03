"""Write the RustScenic 0.7.0 rerun values into docs/paper/tables (1 December 2026).

python3 -I update_tables.py

Starts from the same checksummed evidence and derivations as validation/paper/build.py, so the
earlier rows are rebuilt rather than edited, then replaces or adds the RustScenic rows that the
29 November 2026 rerun measured, from rerun-070/data (hashes checked against data/MANIFEST.json).
Comparator rows (pySCENIC, SCENIC+, arboreto, Pearson and expression baselines) are unchanged
except where noted below. Running it twice gives identical files. Fits and scores nothing new;
the bootstrap repeats build.py's paired donor bootstrap (seed 20261106, 10,000 draws) and is
checked against the comparison scripts' own results.

Tables changed: workflow-runs, workflow-stage-timings, workflow-performance, bmmc-original-utility,
bmmc-signed-diagnostic, kang-corrected-folds, kang-original-endpoints-and-controls,
kang-final-comparison, directional-confirmation-folds, directional-confirmation-comparisons,
rna-reference-recovery and rna-reference-coverage. Not changed: scoring-confirmation-runs and
directional-confirmation-performance (scoring cost of the earlier atlas networks).
"""
from pathlib import Path
import hashlib
import json
import statistics

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
PAPER = HERE.parent
E = PAPER / 'evidence'
DATA = HERE / 'data'
OUT = PAPER / 'tables'
SEED, DRAWS = 20261106, 10000

for manifest, root in ((json.loads((E / 'manifest.json').read_text()), E),
                       (json.loads((DATA / 'MANIFEST.json').read_text()), DATA)):
    for f in manifest['files']:
        blob = (root / f['path']).read_bytes()
        assert len(blob) == f['bytes'] and hashlib.sha256(blob).hexdigest() == f['sha256'], f['path']
ev = lambda name: pd.read_csv(E / name)
dat = lambda name: pd.read_csv(DATA / name, float_precision='round_trip')
load = lambda path: json.loads(path.read_text())
summary = load(DATA / 'kang-summary-070.json')


def write(frame, name, index=False):
    """Write a table, keeping the stored digits of any value that already matches to 1e-12 (relative or absolute).

    Rebuilt earlier rows can differ from the stored ones in the last binary digit because pandas sums
    in a different order; keeping the stored value avoids spurious differences and never hides a real one.
    """
    out = (frame.reset_index() if index else frame).copy()
    path = OUT / name
    if path.exists():
        cur = pd.read_csv(path, float_precision='round_trip')
        m = min(len(cur), len(out))
        shared = [c for c in out.columns if c in cur.columns]
        floats = [c for c in shared if pd.api.types.is_float_dtype(out[c]) and pd.api.types.is_numeric_dtype(cur[c])]
        keys = [c for c in shared if c not in floats]
        text = lambda f: f[keys].iloc[:m].fillna('').astype(str).to_numpy()
        same = (text(out) == text(cur)).all(axis=1) if keys else np.ones(m, bool)
        for c in floats:
            a, b = out[c].iloc[:m].to_numpy(float), cur[c].iloc[:m].to_numpy(float)
            close = same & np.isclose(a, b, rtol=1e-12, atol=1e-12)
            out.loc[out.index[:m][close], c] = b[close]
    out.to_csv(path, index=False)


def bootstrap(delta):
    draws = np.random.default_rng(SEED).integers(0, len(delta), size=(DRAWS, len(delta)))
    return np.quantile(delta[draws].mean(axis=1), [.025, .975])


# ---- workflow benchmark ----
runs = ev('scaling/consolidated-runs.csv')
assert len(runs) == 42 and runs.status.eq('complete').all()
runs['rustscenic_version'] = np.where(runs.method.eq('rustscenic'), '0.5.0', '')
new_runs = dat('workflow-runs-070.csv')
assert len(new_runs) == 12 and new_runs.groupby(['cells', 'seed']).job_id.nunique().eq(1).all()
new_runs['rustscenic_version'] = new_runs.rustscenic_version.astype(str)
write(pd.concat([runs, new_runs[runs.columns]], ignore_index=True), 'workflow-runs.csv')

stages = ev('scaling/stage-timings.csv')
stages['rustscenic_version'] = np.where(stages.method.eq('rustscenic'), '0.5.0', '')
new_stages = dat('workflow-stage-timings-070.csv')
new_stages['rustscenic_version'] = new_stages.rustscenic_version.astype(str)
write(pd.concat([stages, new_stages[stages.columns]], ignore_index=True), 'workflow-stage-timings.csv')

perf = []
for (dataset, cells), group in runs.groupby(['dataset', 'cells'], sort=True):
    a = group[group.method.eq('rustscenic')].set_index('seed').sort_index()
    b = group[group.method.eq('reference')].set_index('seed').sort_index()
    assert a.index.tolist() == b.index.tolist() == [777, 778, 779]
    rt, bt = a.input_to_export_s.median() / 60, b.input_to_export_s.median() / 60
    rm, bm = a.peak_pss_gb.median(), b.peak_pss_gb.median()
    perf.append(dict(dataset=dataset, cells=cells, comparator='pySCENIC' if dataset == 'atlas' else 'SCENIC+',
                     rust_minutes=rt, reference_minutes=bt, speedup=bt / rt, rust_pss_gb=rm, reference_pss_gb=bm,
                     memory_reduction_percent=100 * (1 - rm / bm),
                     paired_median_speedup=(b.input_to_export_s / a.input_to_export_s).median(),
                     paired_median_memory_reduction_percent=100 * (1 - a.peak_pss_gb / b.peak_pss_gb).median(),
                     rustscenic_version='0.5.0', estimate='same-allocation pair',
                     measured_rust_minutes=np.nan, measured_rust_pss_gb=np.nan))
reported = ev('scaling/consolidated-performance.csv')
np.testing.assert_allclose(pd.DataFrame(perf).speedup, reported.speedup, rtol=1e-12)
for cells in (100000, 1306127):
    published = runs[runs.dataset.eq('atlas') & runs.cells.eq(cells)]
    a = published[published.method.eq('rustscenic')].set_index('seed').sort_index()
    b = published[published.method.eq('reference')].set_index('seed').sort_index()
    rerun = new_runs[new_runs.cells.eq(cells)]
    new = rerun[rerun.rustscenic_version.eq('0.7.0')].set_index('seed').sort_index()
    anchor = rerun[rerun.rustscenic_version.eq('0.5.0')].set_index('seed').sort_index()
    assert (new.host == anchor.host).all() and (new.job_id == anchor.job_id).all()
    adj_t = a.input_to_export_s * new.input_to_export_s / anchor.input_to_export_s  # published 0.5.0 x same-node ratio
    adj_m = a.peak_pss_gb * new.peak_pss_gb / anchor.peak_pss_gb
    bt, bm = b.input_to_export_s.median() / 60, b.peak_pss_gb.median()
    perf.append(dict(dataset='atlas', cells=cells, comparator='pySCENIC', rust_minutes=adj_t.median() / 60,
                     reference_minutes=bt, speedup=bt / (adj_t.median() / 60), rust_pss_gb=adj_m.median(),
                     reference_pss_gb=bm, memory_reduction_percent=100 * (1 - adj_m.median() / bm),
                     paired_median_speedup=(b.input_to_export_s / adj_t).median(),
                     paired_median_memory_reduction_percent=100 * (1 - adj_m / b.peak_pss_gb).median(),
                     rustscenic_version='0.7.0', estimate='adjusted by same-node 0.5.0 run',
                     measured_rust_minutes=new.input_to_export_s.median() / 60,
                     measured_rust_pss_gb=new.peak_pss_gb.median()))
perf = pd.DataFrame(perf)
write(perf, 'workflow-performance.csv')

# ---- BMMC held-out donors (all columns from the 0.7.0 HPC assessment) ----
folds = dat('bmmc-utility-folds-070.csv')
primary = folds[folds.group.eq('primary')]
donors = primary.groupby(['n', 'name', 'donor']).macro_f1.mean().reset_index()
original = donors.groupby(['n', 'name']).macro_f1.mean().unstack()
write(original, 'bmmc-original-utility.csv', index=True)
signed_folds = dat('bmmc-signed-folds-070.csv')
signed = (signed_folds.groupby(['training_cells', 'name', 'donor']).macro_f1.mean()
          .groupby(level=[0, 1]).mean().unstack())
diagnostic = []
for n in (5000, 20000):
    for method, union_name, signed_name in (('reference', 'reference_common', 'reference_common'),
                                            ('rustscenic', 'rust_common', 'rustscenic_common')):
        diagnostic.append(dict(training_cells=n, method=method, union_f1=original.loc[n, union_name],
                               signed_f1=signed.loc[n, signed_name]))
write(pd.DataFrame(diagnostic), 'bmmc-signed-diagnostic.csv')

# ---- Kang cohort ----
kang = dat('kang-folds-070.csv')


def arm(name, n, metric='macro_f1'):
    frame = kang[kang.arm.eq(name) & kang.training_cells.eq(n)]
    assert len(frame) == 24, (name, n)
    return frame.groupby('donor')[metric].mean().sort_index()


verification = load(E / 'scoring/returned/biology/seeded/verification.json')
corrected = []
for record in verification['records']:
    for f in record['result']['folds']:
        corrected.append(dict(n=record['training_cells'], seed=record['inference_seed'], mode=record['mode'],
                              donor=f['donor']))
corrected = pd.DataFrame(corrected)
assert len(corrected) == 96
lookup = kang[kang.arm.isin(['rustscenic-union-seeded-common', 'rustscenic-signed-seeded-common'])].assign(
    mode=lambda f: f.arm.str.split('-').str[1]).rename(columns={'training_cells': 'n'})
corrected = corrected.merge(lookup[['n', 'seed', 'mode', 'donor', 'macro_f1']], on=['n', 'seed', 'mode', 'donor'],
                            how='left', validate='one_to_one')
assert corrected.macro_f1.notna().all()
write(corrected, 'kang-corrected-folds.csv')

external = ev('external/returned/biology-folds.csv')
external_means = (external.groupby(['training_cells', 'feature_set', 'donor']).macro_f1.mean()
                  .groupby(level=[0, 1]).mean().unstack())
replaced = ['rustscenic-signed-all', 'rustscenic-signed-common', 'rustscenic-signed-native-common',
            'rustscenic-union-all', 'rustscenic-union-common', 'rustscenic-union-native-common']
for name in replaced:
    for n in (5000, 20000):
        external_means.loc[n, name] = arm(name, n).mean()
for n in (5000, 20000):  # comparator and expression columns: the replay reproduces the HPC values
    for name in ('common-tf-expression', 'reference-signed-common', 'reference-union-common'):
        assert np.isclose(arm(name, n).mean(), external_means.loc[n, name], rtol=0, atol=1e-12), (name, n)
write(external_means, 'kang-original-endpoints-and-controls.csv', index=True)

bio = []
for n in (5000, 20000):
    left, right = arm('rustscenic-signed-seeded-common', n), arm('reference-signed-common', n)
    delta = (left - right).to_numpy()
    low, high = bootstrap(delta)
    expected = summary['S11'][str(n)]
    np.testing.assert_allclose([left.mean(), right.mean(), delta.mean(), low, high],
                               [expected['rust_native_signed'], expected['reference_signed'], expected['difference'],
                                *expected['ci']], rtol=0, atol=1e-12)
    bio.append(dict(training_cells=n, rust_native_signed=left.mean(),
                    rust_reference_signed=external_means.loc[n, 'rustscenic-signed-common'],
                    reference_signed=right.mean(), difference=delta.mean(), ci_low=low, ci_high=high))
write(pd.DataFrame(bio), 'kang-final-comparison.csv')

# Directional folds: RustScenic rows from the 0.7.0 networks; SCENIC+ rows as returned from HPC.
records = load(E / 'directional/returned/biology/verification.json')['records']
directional = []
for record in records:
    for mode, result in record['results'].items():
        for fold in result['folds']:
            m = np.asarray(fold['confusion_matrix'], dtype=float)
            support, predicted = m.sum(1), m.sum(0)
            present = support > 0
            f1 = np.divide(2 * m.diagonal(), support + predicted, out=np.zeros(len(m)),
                           where=support + predicted > 0)[present].mean()
            recall = np.divide(m.diagonal(), support, out=np.zeros(len(m)), where=present)[present].mean()
            directional.append(dict(training_cells=record['training_cells'], seed=record['seed'],
                                    method=record['method'], mode=mode, donor=fold['donor'],
                                    macro_f1=f1, balanced_accuracy=recall))
directional = pd.DataFrame(directional)
assert len(directional) == 192
new_dir = kang[kang.arm.isin(['rustscenic-contrast-dirpkg', 'rustscenic-directional-dirpkg',
                              'reference-contrast-dirpkg', 'reference-directional-dirpkg'])].assign(
    method=lambda f: f.arm.str.split('-').str[0], mode=lambda f: f.arm.str.split('-').str[1])
merged = directional.merge(new_dir[['training_cells', 'seed', 'method', 'mode', 'donor', 'macro_f1',
                                    'balanced_accuracy']], on=['training_cells', 'seed', 'method', 'mode', 'donor'],
                           how='left', suffixes=('', '_070'), validate='one_to_one')
scenic = merged.method.eq('reference')
np.testing.assert_allclose(merged.loc[scenic, ['macro_f1', 'balanced_accuracy']].to_numpy(),
                           merged.loc[scenic, ['macro_f1_070', 'balanced_accuracy_070']].to_numpy(), rtol=0, atol=1e-12)
rust = merged.method.eq('rustscenic')
merged.loc[rust, 'macro_f1'] = merged.loc[rust, 'macro_f1_070']
merged.loc[rust, 'balanced_accuracy'] = merged.loc[rust, 'balanced_accuracy_070']
directional = merged[directional.columns]
write(directional, 'directional-confirmation-folds.csv')
comparisons = []
for n in (5000, 20000):
    means = directional[directional.training_cells.eq(n)].groupby(['method', 'mode', 'donor'])[
        ['macro_f1', 'balanced_accuracy']].mean()
    for comparison, method, mode in (('directional_vs_contrast', 'rustscenic', 'contrast'),
                                     ('directional_vs_scenicplus', 'reference', 'directional')):
        for metric in ('macro_f1', 'balanced_accuracy'):
            left = means.loc[('rustscenic', 'directional'), metric].sort_index()
            right = means.loc[(method, mode), metric].sort_index()
            assert left.index.equals(right.index) and len(left) == 8
            delta = (left - right).to_numpy()
            low, high = bootstrap(delta)
            expected = summary['S13'][str(n)][comparison][metric]
            np.testing.assert_allclose([left.mean(), right.mean(), delta.mean(), low, high],
                                       [expected['left_mean'], expected['right_mean'], expected['difference'],
                                        *expected['paired_donor_bootstrap_ci95']], rtol=0, atol=1e-12)
            comparisons.append(dict(training_cells=n, comparison=comparison, metric=metric,
                                    rust_directional=left.mean(), comparator=right.mean(), difference=delta.mean(),
                                    ci_low=low, ci_high=high))
write(pd.DataFrame(comparisons), 'directional-confirmation-comparisons.csv')

# ---- BEELINE experimental-reference recovery ----
per_seed = dat('rna-reference-recovery-per-seed-070.csv')
published = ev('biology/returned/rna-reference-recovery.csv')
old_ref = published[published.method.eq('reference')].sort_values(['run', 'reference', 'stage']).reset_index(drop=True)
new_ref = per_seed[per_seed.method.eq('reference')].sort_values(['run', 'reference', 'stage']).reset_index(drop=True)
pd.testing.assert_frame_equal(old_ref[published.columns], new_ref[published.columns])
rna = per_seed.groupby(['reference', 'method', 'stage'])[['average_precision', 'reference_prevalence',
    'retained_reference_recall', 'retained_hits_over_uniform']].mean().reset_index()
write(rna, 'rna-reference-recovery.csv')
coverage = dat('rna-reference-coverage-070.csv')
current = pd.read_csv(OUT / 'rna-reference-coverage.csv', float_precision='round_trip')
pd.testing.assert_frame_equal(coverage[coverage.method.eq('reference')].reset_index(drop=True),
                              current[current.method.eq('reference')].reset_index(drop=True))
write(coverage, 'rna-reference-coverage.csv')

# ---- check table: every value printed in the paper's tables from these files ----
p = perf[perf.rustscenic_version.eq('0.7.0')].set_index('cells')
k = pd.DataFrame(bio).set_index('training_cells')
c = pd.DataFrame(comparisons).set_index(['training_cells', 'comparison', 'metric'])
d = pd.DataFrame(diagnostic).set_index(['training_cells', 'method'])
checks = [
    ('S3 0.7.0 1,306,127 adjusted min', p.loc[1306127, 'rust_minutes'], 43.77),
    ('S3 0.7.0 1,306,127 speed-up', p.loc[1306127, 'speedup'], 3.85),
    ('S3 0.7.0 1,306,127 adjusted GB', p.loc[1306127, 'rust_pss_gb'], 4.71),
    ('S3 0.7.0 1,306,127 memory %', p.loc[1306127, 'memory_reduction_percent'], 96.5),
    ('S3 0.7.0 1,306,127 within-pair', p.loc[1306127, 'paired_median_speedup'], 3.85),
    ('S3 0.7.0 1,306,127 measured min', p.loc[1306127, 'measured_rust_minutes'], 47.14),
    ('S3 0.7.0 1,306,127 measured GB', p.loc[1306127, 'measured_rust_pss_gb'], 4.74),
    ('S3 0.7.0 100,000 speed-up', p.loc[100000, 'speedup'], 3.44),
    ('S3 0.7.0 100,000 memory %', p.loc[100000, 'memory_reduction_percent'], 94.6),
    ('S3 0.7.0 100,000 within-pair', p.loc[100000, 'paired_median_speedup'], 3.42),
    ('S3 0.7.0 100,000 measured min', p.loc[100000, 'measured_rust_minutes'], 2.18),
    ('S3 0.7.0 100,000 measured GB', p.loc[100000, 'measured_rust_pss_gb'], 0.614),
    ('S7 RustScenic common 5,000', original.loc[5000, 'rust_common'], 0.373),
    ('S7 RustScenic common 20,000', original.loc[20000, 'rust_common'], 0.480),
    ('S7 RustScenic all 5,000', original.loc[5000, 'rust_native'], 0.624),
    ('S7 RustScenic all 20,000', original.loc[20000, 'rust_native'], 0.637),
    ('S8 RustScenic signed 5,000', d.loc[(5000, 'rustscenic'), 'signed_f1'], 0.410),
    ('S8 RustScenic signed 20,000', d.loc[(20000, 'rustscenic'), 'signed_f1'], 0.513),
    ('S8 SCENIC+ signed 20,000', d.loc[(20000, 'reference'), 'signed_f1'], 0.513),
    ('S11 native 20,000', k.loc[20000, 'rust_native_signed'], 0.678),
    ('S11 difference 20,000', k.loc[20000, 'difference'], -0.033),
    ('S11 ci low 20,000', k.loc[20000, 'ci_low'], -0.051),
    ('S11 ci high 20,000', k.loc[20000, 'ci_high'], -0.016),
    ('S11 native 5,000', k.loc[5000, 'rust_native_signed'], 0.597),
    ('S11 difference 5,000', k.loc[5000, 'difference'], -0.065),
    ('S9 signed-all 20,000', external_means.loc[20000, 'rustscenic-signed-all'], 0.802),
    ('S9 union-all 20,000', external_means.loc[20000, 'rustscenic-union-all'], 0.795),
    ('S9 native signed 20,000', external_means.loc[20000, 'rustscenic-signed-native-common'], 0.681),
    ('S9 native signed 5,000', external_means.loc[5000, 'rustscenic-signed-native-common'], 0.587),
    ('S13 20,000 vs SCENIC+ macro-F1', c.loc[(20000, 'directional_vs_scenicplus', 'macro_f1'), 'rust_directional'], 0.698),
    ('S13 20,000 vs SCENIC+ difference', c.loc[(20000, 'directional_vs_scenicplus', 'macro_f1'), 'difference'], -0.013),
    ('S13 20,000 vs SCENIC+ ci low', c.loc[(20000, 'directional_vs_scenicplus', 'macro_f1'), 'ci_low'], -0.029),
    ('S13 20,000 vs SCENIC+ ci high', c.loc[(20000, 'directional_vs_scenicplus', 'macro_f1'), 'ci_high'], -0.001),
    ('S13 20,000 balanced accuracy', c.loc[(20000, 'directional_vs_scenicplus', 'balanced_accuracy'), 'rust_directional'], 0.769),
    ('S13 5,000 macro-F1', c.loc[(5000, 'directional_vs_scenicplus', 'macro_f1'), 'rust_directional'], 0.640),
]
rows = rna.set_index(['reference', 'method', 'stage'])
for ref, unpruned, pruned, recall in (('hESC-ChIP-seq-network.tsv', .1485, .1482, .53),
                                      ('mDC-ChIP-seq-network.tsv', .0486, .0477, .93),
                                      ('mESC-ChIP-seq-network.tsv', .2962, .2928, .57),
                                      ('mESC-lofgof-network.tsv', .1367, .1173, 1.58)):
    checks += [(f'S16 {ref[:9]} unpruned', rows.loc[(ref, 'rustscenic', 'inference'), 'average_precision'], unpruned),
               (f'S16 {ref[:9]} pruned', rows.loc[(ref, 'rustscenic', 'motif_pruned'), 'average_precision'], pruned),
               (f'S16 {ref[:9]} recall %', 100 * rows.loc[(ref, 'rustscenic', 'motif_pruned'),
                                                          'retained_reference_recall'], recall)]
failed = 0
for label, value, expected in checks:
    decimals = len(str(expected).split('.')[-1])
    ok = round(value, decimals) == round(expected, decimals)
    failed += not ok
    print(f'{"ok  " if ok else "FAIL"} {label:40s} {value:.6f}  expected {expected}')
assert not failed, f'{failed} check(s) failed'
print('all', len(checks), 'printed values reproduced; tables written to', OUT)
