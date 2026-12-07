"""Does the perturbed TF's own regulon respond? (Kuan, Slack point 3; decoupleR-style benchmark.)

For each perturbed TF with enough cells: a pseudobulk contrast per capture batch (log2(1 + 1e6 x pooled counts / pooled
total), perturbed minus held-out controls of the same batch; batches need >= 2 perturbed cells and >= 10 controls),
averaged over batches weighted by perturbed cells. Each network's activating regulons (the TF itself removed, at least
5 genes on the contrast's gene axis) are scored on each contrast with a univariate linear model (t statistic of the
slope of the contrast on regulon membership, as decoupleR's ulm). Expected direction: down for CRISPRi (sign -1), up
for CRISPRa (+1). For each perturbation whose TF has a regulon, the TF is ranked among all regulons of that network.
Reported per network: coverage, AUROC (perturbed TF against all other TFs, pooled), median rank percentile, share
ranked in the top 10, and the same for size-matched random gene sets (20 draws). Bootstrap over perturbations.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import roc_auc_score


def contrasts(counts, totals, groups, genes, control, min_cells, min_batch_cells=2, min_controls=10):
    """counts: groups x genes summed raw counts; totals: each group's summed source-gene total; groups: batch, target, cells."""
    batch = groups['batch'].astype(str).to_numpy()
    target = groups['target'].astype(str).to_numpy()
    ncell = groups['cells'].to_numpy()
    out = {}
    for t in sorted(set(target) - {control}):
        idx = np.flatnonzero(target == t)
        if ncell[idx].sum() < min_cells:
            continue
        parts, weights = [], []
        for b in np.unique(batch[idx]):
            ti = idx[batch[idx] == b]
            ci = np.flatnonzero((target == control) & (batch == b))
            if ncell[ti].sum() < min_batch_cells or ncell[ci].sum() < min_controls:
                continue
            a, c = counts[ti].sum(axis=0), counts[ci].sum(axis=0)
            parts.append(np.log2(1 + 1e6 * a / totals[ti].sum()) - np.log2(1 + 1e6 * c / totals[ci].sum()))
            weights.append(ncell[ti].sum())
        if parts:
            out[t] = np.average(np.vstack(parts), axis=0, weights=weights)
    return pd.DataFrame(out, index=genes).T  # perturbations x genes


def ulm(contrast, sets, genes):
    """t statistic of the slope of y on a 0/1 membership vector, for every set at once (contrast: P x G)."""
    lookup = {g: i for i, g in enumerate(genes)}
    names, rows = [], []
    for name, members in sets.items():
        idx = [lookup[g] for g in members if g in lookup]
        if len(idx) >= 5:
            m = np.zeros(len(genes))
            m[idx] = 1
            names.append(name)
            rows.append(m)
    if not rows:
        return pd.DataFrame(index=contrast.index)
    M = np.vstack(rows)  # S x G
    y = contrast.to_numpy()  # P x G
    n = y.shape[1]
    mc = M - M.mean(axis=1, keepdims=True)
    yc = y - y.mean(axis=1, keepdims=True)
    sxx = (mc ** 2).sum(axis=1)  # S
    sxy = yc @ mc.T  # P x S
    slope = sxy / sxx
    syy = (yc ** 2).sum(axis=1, keepdims=True)
    rss = np.maximum(syy - slope * sxy, 0)
    se = np.sqrt(rss / (n - 2) / sxx)
    return pd.DataFrame(slope / se, index=contrast.index, columns=names)


def activators(regulons, drop_self=True):
    out = {}
    for name, genes in regulons.items():
        if name.endswith('_activator'):
            tf = name[:-len('_activator')]
            out[tf] = [g for g in genes if g != tf] if drop_self else list(genes)
    return out


def evaluate(scores, sign, perturbed):
    rows = []
    tfs = list(scores.columns)
    for p in perturbed:
        if p not in scores.index or p not in tfs:
            continue
        s = sign * scores.loc[p].to_numpy()
        rank = 1 + int((s > s[tfs.index(p)]).sum()) + 0.5 * int((s == s[tfs.index(p)]).sum() - 1)
        rows.append({'perturbation': p, 'rank': rank, 'n': len(tfs), 'percentile': (rank - 1) / max(1, len(tfs) - 1),
                     'top10': rank <= 10, 'scores': s, 'positive': np.array([t == p for t in tfs])})
    return rows


def summarise(rows, rng, boot=2000):
    if not rows:
        return {'covered': 0}
    def auroc(rs):
        y = np.concatenate([r['positive'] for r in rs])
        s = np.concatenate([r['scores'] for r in rs])
        return roc_auc_score(y, s)
    point = auroc(rows)
    draws = [auroc([rows[i] for i in rng.integers(0, len(rows), len(rows))]) for _ in range(boot)]
    low, high = (np.percentile(draws, 2.5), np.percentile(draws, 97.5)) if draws else (np.nan, np.nan)
    return {'covered': len(rows), 'auroc': point, 'auroc_low': low, 'auroc_high': high,
            'median_percentile': float(np.median([r['percentile'] for r in rows])),
            'top10_share': float(np.mean([r['top10'] for r in rows]))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--counts', type=Path, required=True, help='evaluation-counts.npz: counts, totals, genes (grouped)')
    p.add_argument('--groups', type=Path, required=True, help='evaluation-groups.tsv aligned with the counts rows')
    p.add_argument('--panel', type=Path, required=True)
    p.add_argument('--gene-axis', default='genes', help="panel key of the genes to score on (the training panel)")
    p.add_argument('--control', default='control')
    p.add_argument('--sign', type=float, required=True)
    p.add_argument('--min-cells', type=int, default=20)
    p.add_argument('--label', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('networks', nargs='+', help='method=path.json[,path.json...] (seeds)')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    panel = json.loads(a.panel.read_text())
    with np.load(a.counts) as z:
        counts, totals, all_genes = z['counts'].astype(np.float64), z['totals'], [str(g) for g in z['genes']]
    groups = pd.read_csv(a.groups, sep='\t').rename(columns={'gemgroup': 'batch'})
    if len(groups) != counts.shape[0]:
        raise ValueError('groups and counts rows differ')
    keep = [i for i, g in enumerate(all_genes) if g in set(panel[a.gene_axis])]
    genes = [all_genes[i] for i in keep]
    tf_targets = set(panel.get('target_tfs', panel.get('tfs', [])))
    con = contrasts(counts[:, keep], totals, groups, genes, a.control, a.min_cells)
    perturbed = [t for t in con.index if t in tf_targets]
    con.to_parquet(a.out / 'contrasts.parquet')
    rng = np.random.default_rng(20261206)
    gene_axis = list(con.columns)
    rows = []
    for spec in a.networks:
        method, paths = spec.split('=', 1)
        for seed, path in enumerate(paths.split(',')):
            act = activators(json.loads(Path(path).read_text()))
            scores = ulm(con, act, gene_axis)
            ev = evaluate(scores, a.sign, perturbed)
            rows.append({'dataset': a.label, 'method': method, 'network': Path(path).parent.name + '/' + Path(path).name,
                         'eligible_perturbed_TFs': len(perturbed), 'regulons': scores.shape[1],
                         **summarise(ev, np.random.default_rng(20261206))})
            sizes = {tf: len([g for g in m if g in set(gene_axis)]) for tf, m in act.items()}
            rand = []
            for d in range(20):
                sets = {tf: list(rng.choice(gene_axis, size=max(5, k), replace=False)) for tf, k in sizes.items()}
                r = summarise(evaluate(ulm(con, sets, gene_axis), a.sign, perturbed), rng, boot=0)
                rand.append(r.get('auroc', np.nan))
            rows[-1]['random_auroc_mean'] = float(np.nanmean(rand))
            print(rows[-1]['method'], rows[-1]['network'], {k: rows[-1].get(k) for k in ('covered', 'auroc', 'median_percentile', 'top10_share', 'random_auroc_mean')}, flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(a.out / 'regulon-response.csv', index=False)
    print(table.groupby('method')[['eligible_perturbed_TFs', 'covered', 'auroc', 'median_percentile', 'top10_share', 'random_auroc_mean']].mean().to_string(float_format=lambda v: f'{v:.3f}'))


if __name__ == '__main__':
    main()
