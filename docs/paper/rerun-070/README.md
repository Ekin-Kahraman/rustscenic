# RustScenic 0.7.0 rerun (29 November 2026)

This folder holds the evidence behind the RustScenic 0.7.0 values in the paper: the small derived values that the
tables and figures use, the scripts that computed and collected them, and the redrawn main-text Figure 2. The larger
returned outputs (networks, activity samples, logs; 732 MB compressed) are kept outside the repository and are
available from the corresponding authors.

## What ran

The rerun refitted RustScenic's side of the benchmarks and biological evaluations with the published RustScenic 0.7.0
and its released defaults: exact binning (`max_bins=65535`) and the current stopping rule
(`early_stop_mode="arboreto"`), or the original rule (`"paired_oob"`) in the arms that test it. pySCENIC 0.12.1,
arboreto, SCENIC+ 1.0a2 and the Pearson baselines were not run again; their earlier outputs were reused on the same
hashed inputs.

- **Package:** the core rerun build of 29 November 2026 (`rustscenic-rerun-070`, second build). A collaborator (L.H.)
  executed it on Minerva on 29 November 2026 with `RERUN_SKIP_MISSING=1`.
- **Return:** `SEND_BACK.tar.gz`, 732,251,900 bytes, SHA-256
  `875ea90036ae8020d038d907275552e0886b560e46b20be06007e45979b58542`, received 30 November 2026 and checked against
  its `SEND_BACK.sha256`.
- **Jobs:** 30 of the 49 planned jobs completed every arm:
  - the six atlas workflow jobs (100,000 and 1,306,127 cells, seeds 777, 778 and 779);
  - six held-out BMMC jobs and three BEELINE reference jobs (hESC, mDC, mESC);
  - the release atlas RNA job (3,000- and 6,000-gene panels);
  - three Norman et al. K562 jobs;
  - eight Replogle et al. jobs (K562 and RPE1, three seeds each, plus one original-rule fit each);
  - the BEELINE stopping-rule job, the development BMMC job and the case-study job.
- **Not run (19 jobs):** their inputs had been deleted from Minerva scratch:
  - the 15 paired workflow jobs (BMMC and HDMA);
  - the three GRN-only jobs;
  - the paired release job.

  The paper keeps the earlier values for those analyses.
- **Environment:** two pip environments were rebuilt on the login node:
  - standalone CPython 3.11.8 with 74 hash-pinned PyPI wheels at the versions of the earlier environment (for example,
    NumPy 1.23.5, pandas 1.5.3 and scikit-learn 1.3.2);
  - the two environments differ only in RustScenic: 0.7.0 (native library SHA-256 `6a723e71…`) or 0.5.0
    (`a7fc736e…`, identical to the library behind the earlier benchmark).
- **Timing anchors:** each atlas workflow job ran the 0.7.0 workflow and a 0.5.0 run on the same node, in the two
  matching environments, one after the other (order alternating by seed). The ratio of the two isolates the version change from
  node speed.
  - Five of the six jobs ran on `lh` hosts, which in the earlier runs were Intel Xeon Platinum 8358 rather than
    8568Y+. The rerun did not record CPU models, so the `cpu` column is empty for its rows.
  - `memory_limit_gb` is the jobs' total memory request (16 slots of 8 GB).
- **Atlas input:** the laptop rebuild of the atlas RNA matrix (`rna.h5`, SHA-256 `8b49aa44…`; variant
  `laptop-rebuild-20261119`). It has the same cells, genes, normalisation and cell order as the 29 October file used by
  the earlier runs. Fits on the two files are not bit-identical (inferred to differ in the last bits; see the rerun
  package README).

## Files

### `data/` (hashes in `data/MANIFEST.json`)

| File | Content | Made by |
| --- | --- | --- |
| `workflow-runs-070.csv` | Twelve atlas runs: six 0.7.0 runs and their six same-node 0.5.0 runs, in the layout of `tables/workflow-runs.csv` plus `arm` and `started_utc` | `scripts/prepare_data.py` from each run's `engine.json`, `monitor.json`, `memory.csv` and job state |
| `workflow-stage-timings-070.csv` | Stage times of the same twelve runs | as above |
| `workflow_fidelity.out`, `workflow_fidelity_100k.out` | Fidelity of the workflow networks at 1,306,127 and 100,000 cells (protocol metric: top 50 targets per TF, mean per-TF Jaccard index, nine between-tool seed pairs over three pySCENIC seed pairs), for the earlier 0.5.0 networks and the 0.7.0 networks, both against the earlier pySCENIC networks | `scripts/atlas/workflow_fidelity_n.py` |
| `bmmc-utility-folds-070.csv` | Every fold of the held-out BMMC assessment with the 0.7.0 networks, recomputed from the confusion matrices of the returned `assessment.json` (both methods; SCENIC+ re-scored on HPC on byte-identical inputs) | `scripts/bmmc-holdout/summarise_assessment.py` |
| `bmmc-signed-folds-070.csv` | Folds of the post hoc signed BMMC diagnostic (scikit-learn 1.3.2) | `scripts/bmmc-holdout/signed_bmmc.py` |
| `kang-folds-070.csv` | Every Kang cohort fold. RustScenic arms use the 0.7.0 networks (shared scorer, corrected native scorer, uncorrected native scorer and the directional package); SCENIC+ arms come from the local replay of the unchanged SCENIC+ networks with identical common-TF rosters (the directional SCENIC+ folds equal those returned from HPC) | `scripts/bmmc-holdout/kang_transfer.py` and `kang_native_unseeded.py` |
| `kang-summary-070.json` | Kang means, paired differences and donor-bootstrap intervals | `scripts/bmmc-holdout/summarise_kang.py` |
| `rna-reference-recovery-per-seed-070.csv` | BEELINE reference recovery per seed: RustScenic rows from the 0.7.0 `b-rna` runs, pySCENIC rows unchanged | `scripts/beeline-holdout/recovery_tables.py` |
| `rna-reference-coverage-070.csv` | Stage tracing per seed (Supplementary Table S17 layout) | `validation/paper/audit_rna_coverage.py`, unchanged, then `scripts/beeline-holdout/stage_tracing.py` |
| `rna-reference-pearson-intervals-070.csv` | TF-bootstrap intervals of RustScenic minus absolute Pearson on the four development references | `beeline_score.py`, unchanged (`docs/paper/stopping-rule/`) |
| `release-panel-width-comparison-070.json` | Release atlas RNA run, 3,000- and 6,000-gene panels (seed 777): GRN-inference time and inference-stage and whole-process peak memory | copied from the return (`release/jobs/atlas-rna/`) |
| `k562-holdout-macro-metrics-070.csv`, `k562-holdout-paired-differences-070.csv` | Norman et al. K562 frozen evaluation with the 0.7.0 networks: equal-TF macro AP and paired TF-bootstrap differences | copied from the return (`k562/holdout-summary/`); reproduced locally by `scripts/k562-replogle-release/` |
| `replogle-macro-metrics-070.csv`, `replogle-paired-differences-070.csv` | Calibrated Replogle et al. analysis with the 0.7.0 network sets (Supplementary Table S18) | unchanged `recalibration/score_saved_networks.py` |
| `replogle-coverage-and-budget-070.txt` | Regulator coverage and matched-budget precision, before and after | coverage and matched-budget blocks of `recalibration/make_report.py` |
| `replogle-label-diagnosis-summary-070.csv`, `replogle-evaluate-fits-070.csv` | Specific-responder diagnostic and the unpruned-importance AP of the current- and original-rule fits | unchanged `diagnose_labels.py` and `evaluate_fits.py` |
| `erythroid-replay-summary-070.json`, `erythroid-rna-summary-070.csv`, `gata1-proseq-070.csv` | Erythroid CRISPR screen and GATA1 PRO-seq replays on the 0.7.0 BMMC networks | `scripts/bmmc-holdout/erythroid_replay.py` |
| `stopping-rule/` | BEELINE stopping-rule scoring of the 0.7.0 `e-beeline` networks (development, fixed budgets and confirmation, with all intervals), regulon tables, pooled intervals, development BMMC tables and `derived.txt` (the paper's ranges and counts) | `scripts/beeline-dev/run_scoring.sh` (unchanged `beeline_score.py` and `beeline_regulons.py`), `bmmc_stability.py`, `evaluate_bmmc.py`, `pooled_recovery_paths.py`, `derive.py` |

### `scripts/`

The comparison scripts were run on 30 November 2026 from the laptop, so they hold absolute laptop paths. Each was first
run on the earlier outputs and reproduced the published value before it was applied to the 0.7.0 outputs. The
comparison report is `COMPARISON-070-vs-published.md`, kept beside the return.

- `atlas/`: timing comparison and workflow fidelity.
- `bmmc-holdout/`: BMMC assessment, signed diagnostic, case study, Kang transfer, and the erythroid and PRO-seq
  replays.
- `beeline-holdout/`: BEELINE reference rescoring and stage tracing.
- `beeline-dev/`: stopping-rule scoring, derived counts and the unchanged figure script.
- `k562-replogle-release/`: Norman et al. K562, Replogle et al. and release-width summaries.
- `prepare_data.py`: collects `data/` from the return and the comparison outputs (summaries quoted in the text were
  added on 1 December 2026; rerunning it reproduces every hash in `data/MANIFEST.json`).
- `update_tables.py`: rebuilds `docs/paper/tables` from the evidence and `data/`.
- `make_figure2.py`: redraws main-text Figure 2 into `figures/`.

### `figures/`

`stopping-rule.{pdf,png,svg}`: main-text Figure 2 with the 0.7.0 RustScenic values (arboreto unchanged), drawn by an
unchanged copy of `docs/paper/stopping-rule/make_figure.py`. The original-build figure stays in
`docs/paper/stopping-rule/results/figures/`.

## Reproduce

```bash
python3 -I scripts/prepare_data.py   # needs the extracted return beside SEND_BACK.tar.gz
python3 -I scripts/update_tables.py  # rebuilds docs/paper/tables; prints a check of every printed value
python3 -I ../preprint/figures_fix.py  # main-text Figures 1, 4 and 5
python3 -I scripts/make_figure2.py  # main-text Figure 2
python3 -I ../preprint/make_tables_xlsx.py  # Supplementary_Tables.xlsx
```

`update_tables.py` is idempotent. It starts from the same checksummed evidence and derivations as
`validation/paper/build.py`. Any earlier value that it rebuilds to within 1e-12 keeps its stored digits.

## What the tables now hold

- **Supplementary Table S3** (`workflow-performance.csv`):
  - The seven same-allocation comparisons, with version 0.5.0.
  - Two atlas rows for 0.7.0. In each, `rust_minutes` and `rust_pss_gb` are each seed's earlier 0.5.0 value multiplied
    by that seed's same-node 0.7.0/0.5.0 ratio (median of three seeds). `measured_rust_minutes` and
    `measured_rust_pss_gb` are the measured 0.7.0 medians.
- **Supplementary Tables S4 and S5:** the 42 earlier runs plus the twelve rerun runs, with a `rustscenic_version`
  column.
- **Supplementary Tables S7 and S8:** all columns come from the 0.7.0 HPC assessment. Its SCENIC+ values differ from
  the earlier ones by at most 0.00005 (classifier refits on identical inputs). The signed column comes from the local
  diagnostic.
- **Supplementary Tables S9 to S11:** the RustScenic columns use the 0.7.0 networks. The SCENIC+, common-TF
  expression and expression PCA columns are unchanged.
- **Supplementary Tables S13 and S14:** RustScenic folds and comparisons use the 0.7.0 networks. The SCENIC+ folds are
  unchanged.
- **Supplementary Tables S16 and S17:** RustScenic rows use the 0.7.0 networks. pySCENIC rows are unchanged.
- **Unchanged tables:**
  - Supplementary Table S12 (scoring cost of the earlier atlas networks);
  - Supplementary Table S15 (directional scoring cost of the earlier atlas networks);
  - the paired rows of Supplementary Tables S3 to S5.
