"""Derive the paper's BEELINE numbers from beeline_score.py / beeline_regulons.py output folders.

Usage: derive.py DEV DOSE CONF_ALL DEV_REGULONS CONF_REGULONS
Each argument is a folder written by the unchanged 12 November scripts. Prints one block per paper value.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

dev, dose, conf, dev_reg, conf_reg = map(Path, sys.argv[1:6])
CONF = ['hHep', 'mHSC-E', 'mHSC-GM', 'mHSC-L']
DEV = ['hESC', 'mDC', 'mESC']


def kind(label):
    low = label.lower()
    if 'string' in low:
        return 'STRING'
    return 'non-specific ChIP-seq' if 'non' in low else 'cell-type ChIP-seq'


def pivot(folder, name, value, index='dataset', columns='arm'):
    return pd.read_csv(folder / name).pivot(index=index, columns=columns, values=value)


out = {}
# Table 3 and Figure 2 A, B, D (confirmation) and development equivalents
for label, folder, names in (('confirmation', conf, CONF), ('development', dev, DEV)):
    trees = pivot(folder, 'cost.csv', 'trees_mean').loc[names]
    stab = pivot(folder, 'stability.csv', 'top50_jaccard').loc[names]
    fid = pd.read_csv(folder / 'fidelity.csv').pivot(index='dataset', columns='pair', values='ratio').loc[names]
    print(f'== {label}: RustScenic current -> original; fidelity current / original')
    for d in names:
        print(f"  {d}: trees {trees.loc[d, 'native_cross']:.1f} -> {trees.loc[d, 'native_same']:.1f}; "
              f"overlap {stab.loc[d, 'native_cross']:.3f} -> {stab.loc[d, 'native_same']:.3f}; "
              f"fidelity {fid.loc[d, 'native_cross vs reference_cross']:.3f} / {fid.loc[d, 'native_same vs reference_same']:.3f}; "
              f"arboreto trees {trees.loc[d, 'reference_cross']:.1f} -> {trees.loc[d, 'reference_same']:.1f}")
    tr = pd.concat([trees.native_same / trees.native_cross, trees.reference_same / trees.reference_cross], axis=1, keys=['RustScenic', 'arboreto'])
    sr = pd.concat([stab.native_same / stab.native_cross, stab.reference_same / stab.reference_cross], axis=1, keys=['RustScenic', 'arboreto'])
    print('  tree ratio\n' + tr.round(3).to_string())
    print(f'  tree ratio range both tools: {tr.min().min():.2f} to {tr.max().max():.2f}')
    print('  stability ratio\n' + sr.round(3).to_string())
    print(f"  mean stability ratio RustScenic {sr.RustScenic.mean():.3f}; arboreto {sr.arboreto.mean():.3f}; arboreto range {sr.arboreto.min():.2f} to {sr.arboreto.max():.2f}")
    print(f'  fidelity range both rules: {fid.min().min():.3f} to {fid.max().max():.3f}')
    both = pd.concat([trees[['native_cross', 'reference_cross']], trees[['native_same', 'reference_same']]], axis=1)
    print(f"  trees current both tools {trees[['native_cross', 'reference_cross']].min().min():.1f} to {trees[['native_cross', 'reference_cross']].max().max():.1f}; "
          f"original {trees[['native_same', 'reference_same']].min().min():.1f} to {trees[['native_same', 'reference_same']].max().max():.1f}")

# Recovery: primary and secondary references
rec = pd.concat([pd.read_csv(dev / 'recovery.csv'), pd.read_csv(conf / 'recovery.csv')])
rec['kind'] = rec.reference.map(kind)
diff = pd.concat([pd.read_csv(dev / 'ap-differences.csv'), pd.read_csv(conf / 'ap-differences.csv')])
diff['kind'] = diff.reference.map(kind)
key = ['dataset', 'reference']
ap = rec.pivot_table(index=key, columns='arm', values='AP')
apr = rec.pivot_table(index=key, columns='arm', values='AP_over_prevalence')
kinds = rec.drop_duplicates(key).set_index(key).kind


def d(comp, dataset, reference):
    row = diff[(diff.comparison == comp) & (diff.dataset == dataset) & (diff.reference == reference)]
    return row.iloc[0] if len(row) else None


print('== confirmation primary (cell-type ChIP-seq) RustScenic original minus current')
prim = [(ds, r) for ds, r in ap.index if ds in CONF and kinds[(ds, r)] == 'cell-type ChIP-seq']
vals = {}
for ds, r in prim:
    x = d('native_same minus native_cross', ds, r)
    vals[ds] = x.AP_difference
    print(f'  {ds} {r}: {x.AP_difference:+.4f} ({x.low:+.4f} to {x.high:+.4f})')
print(f"  mHSC mean {np.mean([vals[k] for k in ('mHSC-E', 'mHSC-GM', 'mHSC-L')]):+.4f}")
sub = apr.loc[prim]
print(f'  AP/prevalence on primary refs, all arms incl. Pearson: {sub.min().min():.3f} to {sub.max().max():.3f}')
sub2 = apr.loc[prim, ['native_cross', 'native_same', 'reference_cross', 'reference_same']]
print(f'  AP/prevalence on primary refs, GRN arms only: {sub2.min().min():.3f} to {sub2.max().max():.3f}')

print('== confirmation secondary references')
sec = [(ds, r) for ds, r in ap.index if ds in CONF and kinds[(ds, r)] != 'cell-type ChIP-seq']
for tool, a, b in (('RustScenic', 'native_same', 'native_cross'), ('arboreto', 'reference_same', 'reference_cross')):
    rows = [d(f'{a} minus {b}', ds, r) for ds, r in sec]
    pos = sum(x.AP_difference > 0 for x in rows)
    excl = sum(x.low > 0 for x in rows)
    print(f'  {tool}: original > current in {pos} of {len(rows)}; interval excludes zero (above) in {excl} of {len(rows)}')
    for (ds, r), x in zip(sec, rows):
        print(f'    {ds} {r}: {x.AP_difference:+.4f} ({x.low:+.4f} to {x.high:+.4f})')
for rule, arm in (('current', 'native_cross'), ('original', 'native_same')):
    rows = [d(f'{arm} minus pearson', ds, r) for ds, r in sec]
    below = sum(x.AP_difference < 0 for x in rows)
    above = sum(x.AP_difference > 0 for x in rows)
    entirely_below = [(ds, r) for (ds, r), x in zip(sec, rows) if x.high < 0]
    print(f'  RustScenic {rule} vs Pearson: below {below}, above {above} of {len(rows)}; interval entirely below zero: {entirely_below}')

print('== all 16 BEELINE references: Pearson matched or beat both GRN tools')
for rule, (a, b) in (('current', ('native_cross', 'reference_cross')), ('original', ('native_same', 'reference_same'))):
    beat = ap.pearson >= ap[[a, b]].max(axis=1)
    print(f'  {rule}: Pearson >= both on {int(beat.sum())} of {len(beat)}; exceptions {list(ap.index[~beat])}')
    if rule == 'current':
        for ds, r in ap.index[~beat]:
            x = d('native_cross minus pearson', ds, r)
            print(f'    exception {ds} {r}: RustScenic-Pearson {x.AP_difference:+.4f} ({x.low:+.4f} to {x.high:+.4f}); '
                  f'arboreto {ap.loc[(ds, r), b]:.4f} vs Pearson {ap.loc[(ds, r), "pearson"]:.4f}')

print('== development: RustScenic minus Pearson')
for rule, arm in (('current', 'native_cross'), ('original', 'native_same')):
    for ds, r in [i for i in ap.index if i[0] in DEV]:
        x = d(f'{arm} minus pearson', ds, r)
        print(f'  {rule} {ds} {r}: {x.AP_difference:+.4f} ({x.low:+.4f} to {x.high:+.4f})')

print('== fixed budgets (development)')
c = pivot(dose, 'cost.csv', 'seconds').loc[DEV]
s = pivot(dose, 'stability.csv', 'top50_jaccard').loc[DEV]
r = pd.read_csv(dose / 'recovery.csv').pivot_table(index=['dataset', 'reference'], columns='arm', values='AP')
print('  seconds\n' + c.round(2).to_string())
print('  overlap\n' + s.round(4).to_string())
print(f"  overlap 250/500 range {s[['native_trees250', 'native_trees500']].min().min():.3f} to {s[['native_trees250', 'native_trees500']].max().max():.3f}; "
      f"original {s.native_same.min():.3f} to {s.native_same.max():.3f}")
print(f"  cost ratio 250/original {(c.native_trees250 / c.native_same).min():.2f} to {(c.native_trees250 / c.native_same).max():.2f}; "
      f"500/original {(c.native_trees500 / c.native_same).min():.2f} to {(c.native_trees500 / c.native_same).max():.2f}")
lower = (r[['native_trees250', 'native_trees500']].max(axis=1) < r.native_same)
print(f'  fixed budget (both 250 and 500) below original rule on {int(lower.sum())} of {len(lower)} references: {list(r.index[lower])}')
print('  AP\n' + r.round(4).to_string())

print('== regulon stability (RustScenic within-seed, current -> original)')
for label, folder, names in (('development', dev_reg, DEV), ('confirmation', conf_reg, CONF)):
    st = pd.read_csv(folder / 'regulon-stability.csv')
    for col in ('regulon_identity_jaccard', 'target_jaccard_shared'):
        w = st.pivot(index='dataset', columns='comparison', values=col).loc[names]
        nc, ns = w['within native_cross'], w['within native_same']
        print(f'  {label} {col}: current {nc.min():.3f} to {nc.max():.3f}; original {ns.min():.3f} to {ns.max():.3f}; rose in {int((ns > nc).sum())} of {len(nc)}')
        print('    ' + '; '.join(f'{k} {nc[k]:.3f} -> {ns[k]:.3f}' for k in names))
        if 'within reference_cross' in w:
            rc, rs = w['within reference_cross'], w['within reference_same']
            print('    arboreto: ' + '; '.join(f'{k} {rc[k]:.3f} -> {rs[k]:.3f}' for k in names))
    cnt = pd.read_csv(folder / 'regulon-counts.csv').pivot(index='dataset', columns='arm', values='regulons').loc[names]
    print('  regulon counts\n' + cnt.round(2).to_string())
