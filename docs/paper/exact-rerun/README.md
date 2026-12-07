# Exact-binning rerun (December 2026)

Evidence for the compact manuscript, after the co-author review of 5 December 2026. Every main-text speed, memory,
fidelity and tree-budget value comes from this rerun of RustScenic 0.7.0 (exact binning), run on the Minerva cluster
on 6 and 7 December 2026, together with laptop analyses of existing outputs.

- `package/`: the HPC package as sent (code only; the pinned Python build, uv and wheels are not copied here).
  `START-HERE.txt` explains the run; `expected-inputs.json` lists every input with its SHA-256;
  `prepare/fullpanel.py` built the full-panel matrix from the public 10x source.
- `data/`: summaries of the returned outputs (`RUN-STATUS.json`: 20 of 20 jobs complete) and of the laptop analyses:
  same-node runs, ratios and medians; fidelity with TF-bootstrap intervals; regulon and activity agreement; tree
  budgets; regulon response to perturbation (Replogle et al. and Norman et al. K562); BMMC lineage AUROC with
  correlation regulons; correlation against GRNBoost2 regulons; the pySCENIC 0.12.1 container package list.
- `scripts/`: the scripts that made every file in `data/` and the four new figures (`make_figures.py`, which writes
  `../figures/04-*` to `07-*`). The correlation scripts import `recipe.py` and `rankings.py` from
  `../stopping-rule-minerva/package`, unchanged; the BMMC, BEELINE and perturbation inputs are those of the earlier
  packages (Supplementary Notes 9, 13 and 14).
- The new supplementary tables S19 to S24 are `../tables/same-node-runs.csv`, `fidelity-by-k.csv`,
  `regulon-agreement.csv`, `tree-budgets.csv`, `regulon-response.csv` and `lineage-correlation.csv`.

The returned archive (SEND_BACK.tar.gz, 440,687,215 bytes, SHA-256
`53daa9fbe8860603e7ae3c8e075b491cb8a587838ababeb3b72873e0ee2e3de2`) holds complete networks and logs; it will be
deposited on Zenodo with the other large outputs.
