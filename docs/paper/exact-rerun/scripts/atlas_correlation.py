"""Correlation in place of GRNBoost2 (Kuan, comment C10), atlas panel: the same regulon recipe and AUCell as
regulon_agreement.py, with TF-target importance = |Pearson rho| over all cells (all 256 TFs x 3,000 genes, no seed).
Compares the correlation regulons with pySCENIC's (3 seeds) and RustScenic's, and times the correlation network.
Usage: atlas_correlation.py <rna.h5> <cells> <motif folder> <pySCENIC pattern> <RustScenic pattern> <agreement folder> <out folder>
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import anndata as ad
import rustscenic.aucell

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from regulon_agreement import regulons, compare, load_matrix, load_projection, native_annotations, SEEDS  # noqa: E402


def pearson_network(x, genes, tfs):
    x = x.tocsc().astype(np.float64)
    n = x.shape[0]
    mean = np.asarray(x.mean(axis=0)).ravel()
    sq = np.asarray(x.multiply(x).mean(axis=0)).ravel()
    sd = np.sqrt(np.maximum(sq - mean ** 2, 0))
    index = {g: i for i, g in enumerate(genes)}
    cols = [index[t] for t in tfs if t in index]
    cross = (x[:, cols].T @ x).toarray() / n
    rho = (cross - np.outer(mean[cols], mean)) / np.outer(sd[cols], sd)
    rho = np.nan_to_num(np.clip(rho, -1, 1))
    tf_names = np.repeat([genes[c] for c in cols], len(genes))
    targets = np.tile(np.array(genes), len(cols))
    frame = pd.DataFrame({'TF': tf_names, 'target': targets, 'importance': np.abs(rho).ravel()})
    return frame[(frame.TF != frame.target) & (frame.importance > 0)].reset_index(drop=True)


def main():
    h5, cells, motifs, ppat, rpat, agreement, out = sys.argv[1:8]
    out, agreement = Path(out), Path(agreement)
    out.mkdir(parents=True, exist_ok=True)
    x, genes, names = load_matrix(Path(h5), int(cells))
    rna = ad.AnnData(x, obs=pd.DataFrame(index=names), var=pd.DataFrame(index=genes))
    tfs = (Path(h5).parent / 'tfs.txt').read_text().split()
    started = time.perf_counter()
    net = pearson_network(x, genes, tfs)
    network_s = time.perf_counter() - started
    rankings, universe = load_projection(Path(motifs) / 'mouse-gene.feather')
    annotation = native_annotations(Path(motifs) / 'mouse-gene-annotations.tbl')
    started = time.perf_counter()
    corr = regulons(net, rna, rankings, universe, annotation)
    regulon_s = time.perf_counter() - started
    (out / 'correlation-regulons.json').write_text(json.dumps(corr) + '\n')
    sample = np.sort(np.random.default_rng(20261206).choice(rna.n_obs, size=min(10000, rna.n_obs), replace=False))
    sub = rna[sample].copy()
    act = lambda r: {c: v.to_numpy() for c, v in rustscenic.aucell.score(sub, r, top_frac=.05).items()}
    ca = act(corr)
    rows = []
    for tool in ('pyscenic', 'rustscenic'):
        vals = []
        for s in SEEDS:
            r = json.loads((agreement / f'{tool}-{s}-regulons.json').read_text())
            vals.append(compare(corr, r, ca, act(r)))
        rows.append({'comparison': f'correlation vs {tool}', 'regulon_name_jaccard': np.mean([v[0] for v in vals]),
                     'target_jaccard_shared': np.mean([v[1] for v in vals]), 'activity_correlation_median': np.mean([v[2] for v in vals]),
                     'shared_regulons': np.mean([v[3] for v in vals])})
    table = pd.DataFrame(rows)
    table.to_csv(out / 'correlation-vs-grnboost2.csv', index=False)
    (out / 'timing.json').write_text(json.dumps({'cells': int(cells), 'correlation_network_s': network_s,
                                                 'regulon_s': regulon_s, 'regulons': len(corr)}, indent=1) + '\n')
    print(f'correlation network {network_s:.1f} s, regulons {regulon_s:.1f} s, {len(corr)} regulons')
    print(table.to_string(index=False, float_format=lambda v: f'{v:.3f}'))


if __name__ == '__main__':
    main()
