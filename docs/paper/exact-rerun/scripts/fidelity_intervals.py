"""Fidelity ratio with TF-bootstrap intervals and its dependence on k (Kuan, comment C21).

Fidelity at k = mean over the 9 RustScenic-pySCENIC seed pairs of the per-TF Jaccard overlap of top-k targets,
divided by the same mean over the 3 pySCENIC seed pairs (the metric of the paper at k = 50). Per-TF values are averaged
over seed pairs first; the interval resamples TFs with replacement (2,000 draws, percentile 95%).
Usage: fidelity_intervals.py <pySCENIC network pattern> <RustScenic network pattern> <label> [out.csv]
patterns contain {seed}.
"""
import sys
from itertools import combinations, product
import numpy as np
import pandas as pd

import os
SEEDS = tuple(int(s) for s in os.environ.get("FIDELITY_SEEDS", "777,778,779").split(","))
KS = (10, 50, 100, 500)


def ranked(path):
    n = pd.read_parquet(path)
    cols = {c.lower(): c for c in n.columns}
    n = n.rename(columns={cols['tf']: 'TF', cols['target']: 'target', cols['importance']: 'importance'})[['TF', 'target', 'importance']]
    n = n.astype({'TF': str, 'target': str})
    n['importance'] = n.importance.astype(np.float32)
    n = n[(n.importance > 0) & (n.TF != n.target)]
    n = n.sort_values(['TF', 'importance', 'target'], ascending=[True, False, True], kind='stable')
    return {tf: list(g.target) for tf, g in n.groupby('TF', sort=False)}


def per_tf(a, b, tfs, k):
    out = np.empty(len(tfs))
    for i, tf in enumerate(tfs):
        x, y = set(a.get(tf, [])[:k]), set(b.get(tf, [])[:k])
        out[i] = len(x & y) / len(x | y) if x | y else np.nan
    return out


def main():
    ppat, rpat, label = sys.argv[1:4]
    P = {s: ranked(ppat.format(seed=s)) for s in SEEDS}
    R = {s: ranked(rpat.format(seed=s)) for s in SEEDS}
    tfs = sorted(set().union(*P.values(), *R.values()))
    rng = np.random.default_rng(20261206)
    draws = rng.integers(0, len(tfs), size=(2000, len(tfs)))
    rows = []
    for k in KS:
        within_p = np.nanmean([per_tf(P[a], P[b], tfs, k) for a, b in combinations(SEEDS, 2)], axis=0)
        within_r = np.nanmean([per_tf(R[a], R[b], tfs, k) for a, b in combinations(SEEDS, 2)], axis=0)
        between = np.nanmean([per_tf(R[a], P[b], tfs, k) for a, b in product(SEEDS, SEEDS)], axis=0)
        ratio = np.nanmean(between) / np.nanmean(within_p)
        boot = np.nanmean(between[draws], axis=1) / np.nanmean(within_p[draws], axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append({'networks': label, 'k': k, 'TFs': len(tfs), 'within_pyscenic': np.nanmean(within_p),
                     'within_rustscenic': np.nanmean(within_r), 'between': np.nanmean(between),
                     'fidelity': ratio, 'ci_low': lo, 'ci_high': hi})
    table = pd.DataFrame(rows)
    print(table.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    if len(sys.argv) > 4:
        table.to_csv(sys.argv[4], index=False)


if __name__ == '__main__':
    main()
