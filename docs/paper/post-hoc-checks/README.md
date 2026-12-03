# Post hoc checks added after internal review (22 November 2026)

These checks were added after every result in the manuscript was known, in response
to an internal review of the draft. They are descriptive. Each reads only saved
networks and was written separately from the analysis code that produced the
reported results. They are reported in the Supplementary Notes that they support (each headed
"post hoc check"; Supplementary Table S1) and cited in the main text.

| Script | Input | Output | Reported as |
| --- | --- | --- | --- |
| `grn_only_fidelity.py` | the 26 October GRN-only runs (RustScenic 0.5.0 and arboreto 0.1.6, 1,306,127 cells, 2,095 genes, 256 TFs, seeds 777 to 779) | `grn_only_fidelity.out` | fidelity 0.878 of the benchmarked engine at atlas scale |
| `rules_concordance.py` | the returned 20,000-cell test archive (`jobs/`), BMMC and atlas subset, both tools, both rules, three seeds | `rules_concordance.out` | tree-count correlations; regulon concordance between rules; lineage AUROC by rule |
| `stop_at_25.py` | the returned 20,000-cell test archive (`jobs/`), every current-rule run (28 November 2026) | `stop_at_25.out` | per-run share of genes stopping at 25 trees (30% to 44% atlas and BMMC, 19% HDMA) and the share doing so in every run of a dataset (0.7% to 3.8%) |
| `cap_at_500.py` | the same archive, every original-rule run (1 December 2026) | `cap_at_500.out` | share of genes that reached 500 trees under the original rule, the ceiling of `rustscenic.pipeline.run`: RustScenic 11% to 16% at 20,000 cells and about a third (34%) at 100,000; arboreto 10% to 15% at 20,000 cells. The runs used the 255-bin build (version 0.6.1), whose tree counts matched arboreto's (Supplementary Note 8) |
| `memory_log_hashes.py` | the same archive and its `AUDIT.json` (28 November 2026) | `memory_log_hashes.out` | the nine memory logs whose hashes failed each match with their final line removed: the monitor appended a last sample after hashing |
| `gene_nonzeros.py` | the 10x source file of the 1.3-million-cell atlas and the gene lists of the 3,000- and 6,000-gene release panels (23 November 2026) | `gene_nonzeros.out` | non-zero values in the two panels (157 million and 1.86 billion); genes with duplicate symbols are summed, so values are upper bounds within 0.001% |

The bone-marrow exact-bin fidelity values (0.966 and 0.985) that Figure 3 shows are
saved separately in
[`../stopping-rule-minerva/diagnosis/fidelity-bmmc-exact.txt`](../stopping-rule-minerva/diagnosis/fidelity-bmmc-exact.txt),
and the original-rule check of the published 0.7.0 wheel is in
[`../stopping-rule-minerva/diagnosis/published-wheel-check/`](../stopping-rule-minerva/diagnosis/published-wheel-check/README.md).

## Commands

```bash
python3 -I grn_only_fidelity.py <GRN-only results>/runs > grn_only_fidelity.out
python3 -I rules_concordance.py <returned 20,000-cell archive>/jobs > rules_concordance.out
python3 -I stop_at_25.py <returned 20,000-cell archive>/jobs > stop_at_25.out
python3 -I cap_at_500.py <returned 20,000-cell archive>/jobs > cap_at_500.out
python3 -I memory_log_hashes.py <returned 20,000-cell archive> <returned 20,000-cell archive>/../AUDIT.json > memory_log_hashes.out
python3 -I gene_nonzeros.py <mouse-1m.h5> <wide gene-panel.txt> <standard panel.json> gene_nonzeros.out
```

The fidelity metric matches the protocol's: the per-TF Jaccard index of the 50
highest positive-importance targets (self-edges removed, importances cast to
float32, ties broken by target name), averaged over the nine between-tool seed
pairs and divided by the mean over the three within-reference seed pairs.

Tree-count correlations are Spearman correlations: between seeds of the same arm,
and, for seed 777, between a target's fitted tree count and its largest absolute
Pearson correlation with any TF in the Pearson arm. Regulon consensus is presence in
all three seeds; identity overlap is the Jaccard index of regulon names, and target
overlap the mean Jaccard index of target sets over regulons present in both networks.
Lineage AUROCs are the returned `lineage.csv` values, paired by regulator and seed
where both rules produced the regulon.
