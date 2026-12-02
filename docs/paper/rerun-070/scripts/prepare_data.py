"""Collect the small RustScenic 0.7.0 rerun values that the paper tables and figures use (1 December 2026).

python3 -I prepare_data.py

Reads the verified return of the 29 November 2026 rerun (SEND_BACK.tar.gz, SHA-256 875ea900...,
extracted beside it) and the outputs of the comparison scripts in scripts/ (kept in
compare-070-scripts/ beside the return). Writes only rerun-070/data/ and data/MANIFEST.json.
Every value is copied or regrouped; nothing is refitted or rescored here.
"""
from pathlib import Path
import hashlib
import json
import shutil

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
DATA = HERE / 'data'
RUN = Path.home() / 'Desktop/RustScenic/RustScenic-Rerun-070-Results-20261130'
RET = RUN / 'extracted'
CMP = RUN / 'compare-070-scripts'
TABLES = HERE.parent / 'tables'
EVID = HERE.parent / 'evidence'
SEND_BACK_SHA256 = '875ea90036ae8020d038d907275552e0886b560e46b20be06007e45979b58542'

DATA.mkdir(exist_ok=True)
assert (RUN / 'SEND_BACK.sha256').read_text().split()[0] == SEND_BACK_SHA256


def write(frame, name):
    frame.to_csv(DATA / name, index=False, lineterminator='\n')


# 1. Atlas workflow runs: six 0.7.0 runs and their same-node 0.5.0 anchors.
runs, stages = [], []
for cells in (100000, 1306127):
    for seed in (777, 778, 779):
        job = f'w-atlas-n{cells}-seed{seed}'
        assert json.loads((RET / 'state' / job / 'input-variant.json').read_text())['variant'] == 'laptop-rebuild-20261119'
        for arm, version in (('rustscenic', '0.7.0'), ('rustscenic-anchor-050', '0.5.0')):
            folder = RET / 'workflow/results' / f'atlas-n{cells}-seed{seed}' / arm
            engine = json.loads((folder / 'engine.json').read_text())
            monitor = json.loads((folder / 'monitor.json').read_text())
            state = json.loads((RET / 'state' / job / f'{arm}.json').read_text())
            assert engine['status'] == monitor['status'] == state['status'] == 'complete'
            assert engine['versions']['rustscenic'] == version and engine['threads'] == 16
            assert engine['host'] == state['host'] and str(engine['job_id']) == state['lsf_job']
            memory = pd.read_csv(folder / 'memory.csv')
            assert len(memory) == monitor['memory_samples']
            runs.append(dict(cells=cells, dataset='atlas', seed=seed, method='rustscenic', status='complete',
                             host=engine['host'], cpu='', job_id=str(engine['job_id']),
                             input_to_export_s=engine['input_to_export_s'], process_wall_s=monitor['process_wall_s'],
                             peak_pss_gb=monitor['peak_tree_pss_mb'] / 1000, sample_count=monitor['memory_samples'],
                             median_sample_gap_s=memory.elapsed_s.diff().median(), timeout_s=monitor['timeout_seconds'],
                             memory_limit_gb=128.0, gene_regulons=engine['gene_regulons'], genes=engine['genes'],
                             threads=engine['threads'], source='rerun-070-20261129', rustscenic_version=version,
                             arm=arm, started_utc=state['started_utc']))
            for stage, seconds in engine['stages'].items():
                stages.append(dict(dataset='atlas', cells=cells, seed=seed, method='rustscenic', host=engine['host'],
                                   job_id=str(engine['job_id']), stage=stage, seconds=seconds,
                                   rustscenic_version=version))
write(pd.DataFrame(runs), 'workflow-runs-070.csv')
write(pd.DataFrame(stages), 'workflow-stage-timings-070.csv')
for name in ('workflow_fidelity.out', 'workflow_fidelity_100k.out'):
    shutil.copyfile(CMP / 'atlas' / name, DATA / name)

# 2. BMMC held-out donors: folds recomputed from the 0.7.0 HPC assessment.json confusion matrices
#    (summarise_assessment.py), and the post hoc signed diagnostic (signed_bmmc.py, scikit-learn 1.3.2).
shutil.copyfile(CMP / 'bmmc-holdout/out/new-folds.csv', DATA / 'bmmc-utility-folds-070.csv')
rows = []
for path in sorted((CMP / 'bmmc-holdout/out/signed-new-sk132').glob('diagnostic-*.json')):
    record = json.loads(path.read_text())
    for name, result in record['results'].items():
        for fold in result['folds']:
            assert fold['converged'] and fold['status'] == 'complete'
            rows.append(dict(training_cells=record['cells'], seed=record['seed'], name=name, donor=fold['donor'],
                             macro_f1=fold['macro_f1'], balanced_accuracy=fold['balanced_accuracy']))
write(pd.DataFrame(rows).sort_values(['training_cells', 'seed', 'name', 'donor']), 'bmmc-signed-folds-070.csv')

# 3. Kang cohort: every fold of the local replay (kang_transfer.py and kang_native_unseeded.py).
#    RustScenic arms come from the 0.7.0 networks; SCENIC+ arms from the replay of the unchanged
#    SCENIC+ networks with identical common-TF rosters (kang-old), as summarise_kang.py --ref-from used them.
rows = []
for n in (5000, 20000):
    for seed in (777, 778, 779):
        new = json.loads((CMP / f'bmmc-holdout/out/kang-new/{n}-{seed}.json').read_text())
        old = json.loads((CMP / f'bmmc-holdout/out/kang-old/{n}-{seed}.json').read_text())
        assert new['common_tfs'] == old['common_tfs']
        arms = [(k, v, 'rustscenic 0.7.0') for k, v in new['results'].items()]
        arms += [(k, v, 'SCENIC+') for k, v in old['results'].items() if k.startswith('reference-')]
        for key, result, source in arms:
            for fold in result['folds']:
                assert fold['converged'] and fold['status'] == 'complete'
                rows.append(dict(training_cells=n, seed=seed, arm=key, networks=source, donor=fold['donor'],
                                 macro_f1=fold['macro_f1'], balanced_accuracy=fold['balanced_accuracy']))
native = json.loads((CMP / 'bmmc-holdout/out/native-new/native-unseeded.json').read_text())
for key, record in native.items():
    n, seed, mode = key.split('-')
    for fold in record['folds']:
        assert fold['converged'] and fold['status'] == 'complete'
        rows.append(dict(training_cells=int(n), seed=int(seed), arm=f'rustscenic-{mode}-native-common',
                         networks='rustscenic 0.7.0', donor=fold['donor'],
                         macro_f1=fold['macro_f1'], balanced_accuracy=fold['balanced_accuracy']))
write(pd.DataFrame(rows).sort_values(['training_cells', 'seed', 'arm', 'donor']), 'kang-folds-070.csv')
shutil.copyfile(CMP / 'bmmc-holdout/out/kang-new/kang-summary.json', DATA / 'kang-summary-070.json')

# 4. BEELINE reference recovery: per-seed rows in the layout of evidence/biology/returned/rna-reference-recovery.csv.
#    RustScenic rows from the 0.7.0 b-rna runs (recovery_tables.py); pySCENIC rows unchanged from the evidence.
published = pd.read_csv(EVID / 'biology/returned/rna-reference-recovery.csv')
new = pd.read_csv(CMP / 'beeline-holdout/out/rna-reference-recovery-per-run-070.csv')
new = new[new.method.eq('rustscenic')]
assert len(new) == 24 and set(new.columns) == set(published.columns)
merged = pd.concat([published[published.method.eq('reference')], new[published.columns]])
write(merged.sort_values(['reference', 'method', 'stage', 'run']), 'rna-reference-recovery-per-seed-070.csv')
shutil.copyfile(CMP / 'beeline-holdout/out/rna-reference-coverage-070.csv', DATA / 'rna-reference-coverage-070.csv')
shutil.copyfile(CMP / 'beeline-holdout/out/bootstrap-070/ap-differences.csv', DATA / 'rna-reference-pearson-intervals-070.csv')

# 5. Stopping-rule tables (beeline_score.py and beeline_regulons.py on the 0.7.0 e-beeline networks;
#    arboreto networks unchanged), in the folder layout that stopping-rule/make_figure.py reads.
target = DATA / 'stopping-rule'
if target.exists():
    shutil.rmtree(target)
for folder, name in (('beeline-dev', 'beeline-dev'), ('beeline-dev-dose', 'beeline-dev-dose'),
                     ('beeline-confirmation-all-intervals', 'beeline-confirmation'),
                     ('beeline-dev-regulons', 'beeline-dev-regulons'),
                     ('beeline-confirmation-regulons', 'beeline-confirmation-regulons'), ('bmmc', 'bmmc')):
    source = CMP / 'beeline-dev/new' / folder
    for path in sorted(source.rglob('*.csv')):
        out = target / name / path.relative_to(source)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, out)
for name in ('pooled-ap-differences.csv', 'derived.txt'):
    shutil.copyfile(CMP / 'beeline-dev/new' / name, target / name)
for path in sorted((CMP / 'beeline-dev/bmmc-new/results').glob('*.csv')):  # bmmc_stability.py, development BMMC
    shutil.copyfile(path, target / 'bmmc' / path.name)

# 5b. Summaries quoted in the text: release panel width, Norman et al. K562, Replogle et al. and the erythroid and
#     GATA1 PRO-seq replays (copied as returned or as written by the comparison scripts).
for source, name in ((RET / 'release/jobs/atlas-rna/panel-width-comparison.json', 'release-panel-width-comparison-070.json'),
                     (RET / 'k562/holdout-summary/macro-metrics.csv', 'k562-holdout-macro-metrics-070.csv'),
                     (RET / 'k562/holdout-summary/paired-differences.csv', 'k562-holdout-paired-differences-070.csv'),
                     (CMP / 'k562-replogle-release/replogle/score-new/summary/macro-metrics.csv', 'replogle-macro-metrics-070.csv'),
                     (CMP / 'k562-replogle-release/replogle/score-new/summary/paired-differences.csv', 'replogle-paired-differences-070.csv'),
                     (CMP / 'k562-replogle-release/replogle/diag-new/fix/diagnosis/label-diagnosis-summary.csv', 'replogle-label-diagnosis-summary-070.csv'),
                     (CMP / 'k562-replogle-release/replogle/diag-new/fix/evaluate-fits-precise.csv', 'replogle-evaluate-fits-070.csv'),
                     (CMP / 'k562-replogle-release/replogle/replogle-summary.txt', 'replogle-coverage-and-budget-070.txt'),
                     (CMP / 'bmmc-holdout/out/ery-new/bio/SUMMARY.json', 'erythroid-replay-summary-070.json'),
                     (CMP / 'bmmc-holdout/out/ery-new/bio/rna-summary.csv', 'erythroid-rna-summary-070.csv'),
                     (CMP / 'bmmc-holdout/out/ery-new/bio/gata1-proseq.csv', 'gata1-proseq-070.csv')):
    shutil.copyfile(source, DATA / name)

# 6. Manifest of every data file.
files = []
for path in sorted(DATA.rglob('*')):
    if path.is_file() and path.name != 'MANIFEST.json':
        blob = path.read_bytes()
        files.append(dict(path=str(path.relative_to(DATA)), bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest()))
(DATA / 'MANIFEST.json').write_text(json.dumps(dict(send_back_sha256=SEND_BACK_SHA256, files=files), indent=1) + '\n')
print(f'{len(files)} files in {DATA}')
