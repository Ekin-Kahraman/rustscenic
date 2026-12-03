# Dependency checks and SCENIC+ tree counts (23 November 2026)

Post hoc and descriptive, added in response to co-author review. They support main-text Table 1, the Methods
section "Software dependencies and SCENIC+ tree counts" and the statement that SCENIC+'s TF-to-gene step stops
at a median of 25 to 30 trees per gene.

## Fresh dependency resolution

Resolved with uv 0.11.7 on 23 November 2026, counting every package in the resolved set other than the tool itself.

| Tool | Command | Result |
| --- | --- | --- |
| RustScenic 0.7.0 | `echo 'rustscenic==0.7.0' > rs.in && uv pip compile rs.in --python-version 3.10 --no-header` | 15 other packages ([resolved-rustscenic-0.7.0-py3.10.txt](resolved-rustscenic-0.7.0-py3.10.txt)) |
| pySCENIC 0.12.1 | `echo 'pyscenic==0.12.1' > py.in && uv pip compile py.in --python-version 3.10 --no-header` | 71 other packages, including scikit-learn 1.7.2 ([resolved-pyscenic-0.12.1-py3.10.txt](resolved-pyscenic-0.12.1-py3.10.txt)) |
| SCENIC+ (commit 840dab8) | `echo 'scenicplus @ git+https://github.com/aertslab/scenicplus@840dab8' > sp.in && uv pip compile sp.in --python-version 3.11 --no-header` | Not resolvable ([scenicplus-resolution.log](scenicplus-resolution.log)) |

Declared dependencies: RustScenic 0.7.0, 5 (`pyproject.toml`); pySCENIC 0.12.1, 27 (PyPI metadata, lower bounds
only); SCENIC+ at 840dab8, 226 entries in `requirements.txt` (compiled with Python 3.11), 222 pinned with `==` and
4 GitHub dependencies without a fixed commit (pycistarget, pycisTopic, pySCENIC at `master`, LoomXpy at `main`).
The default branch of pycistarget (commit ed48066, 23 October 2026) requires `pyranges>=0.1.2,<0.2`, whereas
SCENIC+ pins `pyranges==0.0.111`.

In a fresh uv environment for Python 3.10 with `pyscenic==0.12.1`, `pyscenic grn` failed at start-up because
setuptools 84.2.1 no longer provides `pkg_resources`, which ctxcore imports
([pyscenic-cli-fresh-uv.log](pyscenic-cli-fresh-uv.log)); arboreto's `infer_partial_network` ran in the same
environment.

The official `aertslab/pyscenic:0.12.1` image's build record on Docker Hub gives a creation time of
2022-11-21T13:00:50Z (config digest `sha256:4d379089082776c7a0273a83e4603fa0e7b2260081a882a11fd8505c8ee17c41`),
before the first scikit-learn 1.3.0 upload to PyPI (2023-06-30T07:54:40Z).

## Tree counts inside SCENIC+'s TF-to-gene function

[scenicplus_trees.py](scenicplus_trees.py) executes SCENIC+'s `calculate_TFs_to_genes_relationships` from
`src/scenicplus/TF_to_gene.py` at commit 840dab8, unmodified, with SCENIC+'s pinned arboreto 0.1.6,
scikit-learn 1.3.2, NumPy 1.26.4, pandas 1.5.0, SciPy 1.12.0, joblib 1.3.2 and numba 0.59.0. Two imports are
replaced: the `SCENICPLUS` class, used only in type hints, and `scenicplus.utils`, whose three helpers used here
(`_create_idx_pairs`, `masked_rho`, `masked_rho4pairs`) are executed from SCENIC+'s own `utils.py`. arboreto's
`infer_partial_network` is wrapped to record each target's fitted tree count; its arguments and returned links are
otherwise unchanged. The joblib threading backend is used so that the record is shared; each target's fit is
independent and seeded, so the backend does not change the result. SCENIC+'s source files are not redistributed
here; fetch them at the pinned commit and check them against [scenicplus-source-sha256.txt](scenicplus-source-sha256.txt):

```bash
curl -sO https://raw.githubusercontent.com/aertslab/scenicplus/840dab8/requirements.txt  # saved as sp-requirements.txt
curl -s https://raw.githubusercontent.com/aertslab/scenicplus/840dab8/src/scenicplus/TF_to_gene.py -o sp_TF_to_gene.py
curl -s https://raw.githubusercontent.com/aertslab/scenicplus/840dab8/src/scenicplus/utils.py -o sp_utils.py
OMP_NUM_THREADS=1 python -I scenicplus_trees.py <BEELINE development inputs> hESC 777 4
```

Inputs are the BEELINE development panels used by the stopping-rule experiments (hESC 758 cells, 910 genes,
410 TFs; mDC 383, 821, 321; mESC 421, 1,120, 620).

| Dataset | SCENIC+ function: mean / median / max trees | arboreto direct, same seed (stopping-rule `reference_cross`, seed 777) |
| --- | --- | --- |
| hESC | 33.920 / 29 / 169 | 33.924 / 29 / 169 |
| mDC | 29.647 / 28 / 61 | 29.650 / 28 / 61 |
| mESC | 34.507 / 29 / 162 | 34.503 / 29 / 162 |

The arboreto means come from [cost-per-run.csv](../stopping-rule/results/beeline-dev/cost-per-run.csv), where tree
counts are recovered from summed importances, hence the differences in the third decimal. Per-target counts:
`scenicplus-trees-<dataset>-777.csv`; summaries: [scenicplus-trees.jsonl](scenicplus-trees.jsonl).
