"""Lineage case with a coexpression baseline (Kuan, comments C10 and C16): BMMC RNA, 11,724 genes, 1,069 TFs.

The correlation network (importance = |Pearson rho| on the training cells, every TF x gene) goes through exactly the
regulon recipe of the RustScenic 0.7.0 case-study fit (standard SCENIC module families, 'diverse_importance' in
recipe.py; native cisTarget pruning, NES 3, at least 5 genes; human v10 projection with its original rank universe).
The held-out-donor evaluation is stopping-rule/evaluate_bmmc.py, unchanged.
Usage: bmmc_correlation.py <bmmc-full inputs> <human annotations .tbl> <out folder>
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse

RERUN = Path(__file__).resolve().parents[2] / 'stopping-rule-minerva/package'  # recipe.py and rankings.py, unchanged
sys.path.insert(0, str(RERUN))
from recipe import refine  # noqa: E402
from rankings import load_projection, native_annotations  # noqa: E402


def main():
    inputs, annotations, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    panel = json.loads((inputs / 'panel.json').read_text())
    genes, tfs = panel['genes'], panel['tfs']
    x = sparse.load_npz(inputs / 'training.npz').tocsc().astype(np.float64)
    started = time.perf_counter()
    n = x.shape[0]
    mean = np.asarray(x.mean(axis=0)).ravel()
    sd = np.sqrt(np.maximum(np.asarray(x.multiply(x).mean(axis=0)).ravel() - mean ** 2, 0))
    index = {g: i for i, g in enumerate(genes)}
    cols = [index[t] for t in tfs if t in index]
    rho = ((x[:, cols].T @ x).toarray() / n - np.outer(mean[cols], mean)) / np.outer(sd[cols], sd)
    rho = np.nan_to_num(np.clip(rho, -1, 1))
    net = pd.DataFrame({'TF': np.repeat([genes[c] for c in cols], len(genes)), 'target': np.tile(np.array(genes), len(cols)),
                        'rho': rho.ravel()})
    net['importance'] = net.rho.abs()
    net = net[(net.TF != net.target) & (net.importance > 0)].reset_index(drop=True)
    network_s = time.perf_counter() - started
    rankings, universe = load_projection(inputs / 'motifs.feather')
    annot = native_annotations(annotations)
    started = time.perf_counter()
    regulons, _, info, _ = refine(net, rankings, annot, universe, 'diverse_importance')
    regulon_s = time.perf_counter() - started
    (out / 'correlation-diverse_importance.json').write_text(json.dumps(regulons) + '\n')
    (out / 'timing.json').write_text(json.dumps({'cells': n, 'genes': len(genes), 'TFs': len(cols), 'network_s': network_s,
                                                 'regulon_s': regulon_s, 'regulons': len(regulons)}, indent=1) + '\n')
    print(f'{n} cells; network {network_s:.1f} s; regulons {regulon_s:.1f} s; {len(regulons)} regulons', flush=True)


if __name__ == '__main__':
    main()
