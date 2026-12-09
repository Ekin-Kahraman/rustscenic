"""Tree budgets against the current and original stopping rules (Kuan, comment C36): cost and reproducibility."""
import json, sys
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
SEEDS = (777, 778, 779)
SETTINGS = ('current', 'trees25', 'trees50', 'trees100', 'trees250', 'trees500', 'trees1000', 'original')


def top50(path):
    n = pd.read_parquet(path, columns=['TF', 'target', 'importance'])
    n = n[(n.importance > 0) & (n.TF != n.target)].sort_values(['TF', 'importance', 'target'], ascending=[True, False, True], kind='stable')
    return {tf: set(g.target.head(50)) for tf, g in n.groupby('TF', sort=False)}


def jac(a, b):
    return len(a & b) / len(a | b) if a | b else np.nan


rows = []
for cells in (20000, 100000):
    for setting in SETTINGS:
        res = {s: json.loads((ROOT / f'budget/n{cells}-seed{s}/{setting}/result.json').read_text()) for s in SEEDS}
        mon = {s: json.loads((ROOT / f'budget/n{cells}-seed{s}/{setting}/monitor.json').read_text()) for s in SEEDS}
        nets = {s: top50(ROOT / f'budget/n{cells}-seed{s}/{setting}/network.parquet') for s in SEEDS}
        regs = {s: json.loads((ROOT / f'budget/n{cells}-seed{s}/{setting}/regulons.json').read_text()) for s in SEEDS}
        tfs = sorted(set().union(*nets.values()))
        overlap = np.mean([np.nanmean([jac(nets[a].get(t, set()), nets[b].get(t, set())) for t in tfs]) for a, b in combinations(SEEDS, 2)])
        names = np.mean([jac(set(regs[a]), set(regs[b])) for a, b in combinations(SEEDS, 2)])
        targets = np.mean([np.mean([jac(set(regs[a][k]), set(regs[b][k])) for k in set(regs[a]) & set(regs[b])]) for a, b in combinations(SEEDS, 2)])
        in_all = len(set(regs[777]) & set(regs[778]) & set(regs[779]))
        rows.append({'cells': cells, 'setting': setting,
                     'trees_mean': np.mean([r['fit'].get('fitted_trees_mean', np.nan) for r in res.values()]),
                     'trees_median': np.mean([r['fit'].get('fitted_trees_median', np.nan) for r in res.values()]),
                     'grn_min': np.median([r['grn_s'] for r in res.values()]) / 60,
                     'peak_pss_gb': np.median([(m['peak_tree_pss_mb'] or np.nan) / 1000 for m in mon.values()]),
                     'top50_seed_overlap': overlap, 'regulons_mean': np.mean([len(r) for r in regs.values()]),
                     'regulons_in_all_3_seeds': in_all, 'regulon_name_jaccard': names, 'regulon_target_jaccard': targets})
t = pd.DataFrame(rows)
cur = t[t.setting == 'current'].set_index('cells')
t['cost_vs_current'] = t.apply(lambda r: r.grn_min / cur.loc[r.cells, 'grn_min'], axis=1)
t['overlap_vs_current'] = t.apply(lambda r: r.top50_seed_overlap / cur.loc[r.cells, 'top50_seed_overlap'], axis=1)
t.to_csv(OUT / 'budget-summary.csv', index=False)
pd.set_option('display.width', 250)
print(t.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
