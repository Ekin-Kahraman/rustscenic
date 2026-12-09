"""Agreement at the level users consume (Kuan, comment C21): regulons after cisTarget, and per-cell AUCell activity.

Both tools' networks go through one recipe (RustScenic 0.7.0 staged functions: rho 0.03, top 50 targets per TF and
direction, at least 10 candidate genes, motif NES 3, at least 5 genes; the 3,000-gene projection of the public mouse
database with its original rank universe), so only the network differs. Regulon agreement: Jaccard of regulon names,
and mean Jaccard of targets over shared regulons. Activity agreement: per-regulon Pearson correlation across a fixed
sample of 10,000 cells, median over shared regulons. Each is reported within pySCENIC (3 seed pairs), within RustScenic
(3 pairs) and between tools (9 pairs).
Usage: regulon_agreement.py <rna.h5> <cells> <motif folder> <pySCENIC pattern> <RustScenic pattern> <label> <out folder>
"""
import json
import sys
from itertools import combinations, product
from pathlib import Path
import numpy as np
import pandas as pd
import anndata as ad
import rustscenic.grn
import rustscenic.cistarget
import rustscenic.aucell

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'package/families/budget'))
from data_io import load_matrix  # noqa: E402
from rankings import load_projection, native_annotations  # noqa: E402

SEEDS = (777, 778, 779)


def network(path):
    n = pd.read_parquet(path)
    cols = {c.lower(): c for c in n.columns}
    n = n.rename(columns={cols['tf']: 'TF', cols['target']: 'target', cols['importance']: 'importance'})[['TF', 'target', 'importance']]
    return n.astype({'TF': str, 'target': str, 'importance': np.float64})


def regulons(net, rna, rankings, universe, annotation):
    net = rustscenic.grn.add_correlation(net, rna, rho_threshold=.03)
    candidates = rustscenic.grn.build_regulons(net, top_targets_per_tf=50, min_targets=10, include_repressors=True)
    enriched = rustscenic.cistarget.enrich(rankings, candidates, top_frac=.05, auc_threshold=0., nes_threshold=3.,
                                          rank_universe_size=universe)
    kept = rustscenic.cistarget.prune_regulons(enriched, candidates, annotation, rankings=rankings, top_frac=.05,
                                               auc_threshold=0., nes_threshold=3., min_genes=5, rank_universe_size=universe)
    return {str(k): sorted(map(str, v)) for k, v in dict(kept).items()}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else np.nan


def compare(ra, rb, aa, ab):
    shared = sorted(set(ra) & set(rb))
    names = jaccard(set(ra), set(rb))
    targets = float(np.mean([jaccard(set(ra[k]), set(rb[k])) for k in shared])) if shared else np.nan
    cors = [np.corrcoef(aa[k], ab[k])[0, 1] for k in shared if aa[k].std() > 0 and ab[k].std() > 0]
    return names, targets, float(np.median(cors)) if cors else np.nan, len(shared)


def main():
    h5, cells, motifs, ppat, rpat, label, out = sys.argv[1:8]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    x, genes, names = load_matrix(Path(h5), int(cells))
    rna = ad.AnnData(x, obs=pd.DataFrame(index=names), var=pd.DataFrame(index=genes))
    rankings, universe = load_projection(Path(motifs) / 'mouse-gene.feather')
    annotation = native_annotations(Path(motifs) / 'mouse-gene-annotations.tbl')
    sample = np.sort(np.random.default_rng(20261206).choice(rna.n_obs, size=min(10000, rna.n_obs), replace=False))
    sub = rna[sample].copy()
    regs, acts = {}, {}
    for tool, pattern in (('pyscenic', ppat), ('rustscenic', rpat)):
        for s in SEEDS:
            cache = out / f'{tool}-{s}-regulons.json'
            regs[(tool, s)] = json.loads(cache.read_text()) if cache.exists() else regulons(network(pattern.format(seed=s)), rna, rankings, universe, annotation)
            cache.write_text(json.dumps(regs[(tool, s)]) + '\n')
            auc = rustscenic.aucell.score(sub, regs[(tool, s)], top_frac=.05)
            acts[(tool, s)] = {c: auc[c].to_numpy() for c in auc.columns}
            print(tool, s, len(regs[(tool, s)]), 'regulons', flush=True)
    rows = []
    for comparison, pairs in (('within pySCENIC', [(('pyscenic', a), ('pyscenic', b)) for a, b in combinations(SEEDS, 2)]),
                              ('within RustScenic', [(('rustscenic', a), ('rustscenic', b)) for a, b in combinations(SEEDS, 2)]),
                              ('RustScenic vs pySCENIC', [(('rustscenic', a), ('pyscenic', b)) for a, b in product(SEEDS, SEEDS)])):
        vals = [compare(regs[p], regs[q], acts[p], acts[q]) for p, q in pairs]
        rows.append({'networks': label, 'comparison': comparison, 'regulon_name_jaccard': np.mean([v[0] for v in vals]),
                     'target_jaccard_shared': np.mean([v[1] for v in vals]), 'activity_correlation_median': np.mean([v[2] for v in vals]),
                     'shared_regulons': np.mean([v[3] for v in vals])})
    table = pd.DataFrame(rows)
    table.to_csv(out / 'regulon-agreement.csv', index=False)
    counts = pd.DataFrame([{'tool': t, 'seed': s, 'regulons': len(r)} for (t, s), r in regs.items()])
    counts.to_csv(out / 'regulon-counts.csv', index=False)
    print(table.to_string(index=False, float_format=lambda v: f'{v:.3f}'))


if __name__ == '__main__':
    main()
