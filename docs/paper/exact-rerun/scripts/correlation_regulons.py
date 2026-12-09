"""Correlation in place of GRNBoost2 (Kuan, comment C10), any RNA input: importance = |Pearson rho| on the training cells
for every TF x gene; then the named recipe.py variant ('original': top-50 modules; 'diverse_importance': the standard
SCENIC module families), native cisTarget pruning with the original rank universe.
Usage: correlation_regulons.py <training.npz> <panel.json> <motifs.feather> <annotations.tbl> <variant> <out.json>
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
from rankings import native_annotations  # noqa: E402
import pyarrow.feather as feather  # noqa: E402


def main():
    training, panel, motifs, annotations, variant, out = sys.argv[1:7]
    panel = json.loads(Path(panel).read_text())
    genes, tfs = panel['genes'], panel['tfs']
    x = sparse.load_npz(training).tocsc().astype(np.float64)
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
    motifs = Path(motifs)
    meta = json.loads(motifs.with_suffix('.json').read_text())
    rankings = feather.read_feather(motifs).set_index('motifs')
    universe = int(meta.get('original_rank_universe', meta.get('rank_universe_size')))
    started = time.perf_counter()
    regulons, _, _, _ = refine(net, rankings, native_annotations(annotations), universe, variant)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(regulons) + '\n')
    out.with_suffix('.timing.json').write_text(json.dumps({'cells': n, 'genes': len(genes), 'TFs': len(cols), 'variant': variant,
        'network_s': network_s, 'regulon_s': time.perf_counter() - started, 'regulons': len(regulons)}, indent=1) + '\n')
    print(f'{n} cells, {len(genes)} genes, {len(cols)} TFs: {len(regulons)} regulons; network {network_s:.1f} s', flush=True)


if __name__ == '__main__':
    main()
