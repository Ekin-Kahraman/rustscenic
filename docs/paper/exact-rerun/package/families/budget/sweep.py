"""One GRN setting on the atlas panel, then RustScenic's regulons, for the tree-budget comparison.

Settings: 'current' (arboreto's stopping rule as in scikit-learn 1.3 and later: RustScenic's default), 'original'
(the pre-1.3 paired out-of-bag rule, early_stop_mode='paired_oob') and 'trees<N>' (exactly N trees per target, no early
stopping). Everything else is RustScenic 0.7.0's default GRNBoost2 recipe with exact binning and a 5,000-tree ceiling.
Regulons use the public staged functions with the same recipe as the earlier benchmark (top 50 targets per TF, rho 0.03,
at least 10 candidate genes, motif NES 3, at least 5 genes), on the bundled projection of the public mouse database.
"""
import argparse
import json
import os
import socket
import time
from pathlib import Path

import numpy as np
import pandas as pd
import anndata as ad

from common import read_json, write_json
from data_io import load_matrix
from rankings import load_projection, native_annotations

RECIPE = dict(learning_rate=0.01, max_features=0.1, subsample=0.9, max_depth=3)


def settings(name):
    if name == 'current':
        return dict(n_estimators=5000, early_stop_window=25, early_stop_mode='arboreto')
    if name == 'original':
        return dict(n_estimators=5000, early_stop_window=25, early_stop_mode='paired_oob')
    if name.startswith('trees'):
        return dict(n_estimators=int(name[5:]), early_stop_window=0, early_stop_mode='arboreto')
    raise ValueError(name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--motifs', type=Path, required=True, help='folder with mouse-gene.feather/.json and annotations')
    p.add_argument('--cells', type=int, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--setting', required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    import rustscenic
    import rustscenic.grn
    import rustscenic.cistarget
    a.out.mkdir(parents=True, exist_ok=True)
    write_json(a.out / 'phase.json', {'phase': 'load'})
    x, genes, cells = load_matrix(a.inputs / 'rna.h5', a.cells)
    rna = ad.AnnData(x, obs=pd.DataFrame(index=cells), var=pd.DataFrame(index=genes))
    tfs = (a.inputs / 'tfs.txt').read_text().split()
    chosen = {**RECIPE, **settings(a.setting)}
    write_json(a.out / 'phase.json', {'phase': 'grn_inference'})
    started = time.perf_counter()
    grn = rustscenic.grn.infer(rna, tf_names=tfs, seed=a.seed, **chosen)
    grn_s = time.perf_counter() - started
    fit = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in grn.attrs.get('grn_fit', {}).items()
           if isinstance(v, (int, float, str, bool, np.generic))}
    write_json(a.out / 'phase.json', {'phase': 'regulons'})
    started = time.perf_counter()
    grn = rustscenic.grn.add_correlation(grn, rna, rho_threshold=.03)
    candidates = rustscenic.grn.build_regulons(grn, top_targets_per_tf=50, min_targets=10, include_repressors=True)
    rankings, universe = load_projection(a.motifs / 'mouse-gene.feather')
    annotation = native_annotations(a.motifs / 'mouse-gene-annotations.tbl')
    enriched = rustscenic.cistarget.enrich(rankings, candidates, top_frac=.05, auc_threshold=0., nes_threshold=3.,
                                          rank_universe_size=universe)
    regulons = rustscenic.cistarget.prune_regulons(enriched, candidates, annotation, rankings=rankings, top_frac=.05,
                                                   auc_threshold=0., nes_threshold=3., min_genes=5, rank_universe_size=universe)
    regulons = {str(k): sorted(map(str, v)) for k, v in dict(regulons).items()}
    regulon_s = time.perf_counter() - started
    write_json(a.out / 'phase.json', {'phase': 'output'})
    grn.attrs.clear()
    grn.to_parquet(a.out / 'network.parquet')
    write_json(a.out / 'regulons.json', regulons)
    write_json(a.out / 'result.json', {'status': 'complete', 'setting': a.setting, 'grn_settings': chosen, 'cells': len(cells),
                                      'genes': len(genes), 'tfs': len(tfs), 'seed': a.seed, 'grn_s': grn_s,
                                      'regulon_s': regulon_s, 'fit': fit, 'edges': int(len(grn)), 'regulons': len(regulons),
                                      'host': socket.gethostname(), 'job_id': os.environ.get('LSB_JOBID', ''),
                                      'rustscenic': rustscenic.__version__, 'input_manifest': read_json(a.inputs / 'input.json')})
    print(json.dumps({'setting': a.setting, 'cells': len(cells), 'grn_s': grn_s, 'regulons': len(regulons)}), flush=True)


if __name__ == '__main__':
    main()
