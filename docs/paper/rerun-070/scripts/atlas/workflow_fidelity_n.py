"""Protocol fidelity metric (as grn_only_fidelity.py) on the 1,306,127-cell workflow networks: pySCENIC vs RustScenic 0.5.0 (255 bins) and 0.7.0 (exact bins)."""
import sys
from itertools import combinations, product
from pathlib import Path
import numpy as np, pandas as pd
OLD, NEW = Path(sys.argv[1]), Path(sys.argv[2]); CELLS = sys.argv[3]; SEEDS = (777, 778, 779)
def tops(p):
    n = pd.read_parquet(p)
    cols = {c.lower(): c for c in n.columns}
    n = n.rename(columns={cols['tf']: 'TF', cols['target']: 'target', cols['importance']: 'importance'})[['TF', 'target', 'importance']].astype({'TF': str, 'target': str})
    n['importance'] = n.importance.astype(np.float32)
    n = n[(n.importance > 0) & (n.TF != n.target)]
    n = n.sort_values(['TF', 'importance', 'target'], ascending=[True, False, True], kind='stable').groupby('TF', sort=False).head(50)
    return {k: frozenset(v) for k, v in n.groupby('TF').target}
def jac(a, b):
    ks = set(a) | set(b)
    return float(np.mean([len(a.get(k, frozenset()) & b.get(k, frozenset())) / max(1, len(a.get(k, frozenset()) | b.get(k, frozenset()))) for k in ks]))
P = {s: tops(OLD / f'atlas-n{CELLS}-seed{s}/reference/grn.parquet') for s in SEEDS}
wa = np.mean([jac(P[a], P[b]) for a, b in combinations(SEEDS, 2)])
for label, root in (('0.5.0, 255 bins (returned 6 Nov)', OLD), ('0.7.0, exact bins (rerun 29 Nov)', NEW)):
    N = {s: tops(root / f'atlas-n{CELLS}-seed{s}/rustscenic/grn.parquet') for s in SEEDS}
    wn = np.mean([jac(N[a], N[b]) for a, b in combinations(SEEDS, 2)])
    bt = np.mean([jac(N[a], P[b]) for a, b in product(SEEDS, SEEDS)])
    print(f'{label}: within_pySCENIC={wa:.4f} within_RustScenic={wn:.4f} between={bt:.4f} fidelity={bt/wa:.4f} TFs={len(N[777])}/{len(P[777])}')
