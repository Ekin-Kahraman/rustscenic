"""Stage-tracing percentages (main text line 220; Supplement Note 13) and the matched-budget statement
(Supplement line 699-700) from the coverage tables written by audit_rna_coverage.py.

Published sentence ranges are min/max over both methods of the three-seed mean per reference.
"""
import sys
import pandas as pd

pub = pd.read_csv(sys.argv[1])
new = pd.read_csv(sys.argv[2])
out = sys.argv[3]
rows = []
for label, t in (('published', pub), ('0.7.0', new)):
    t = t.copy()
    t['positive_pct'] = 100 * t.positive_inference_links / t.eligible_links
    t['retained_pct'] = 100 * t.retained_links / t.eligible_links
    t['panel_pct'] = 100 * t.eligible_links / t.source_nonself_links
    g = t.groupby(['reference', 'method']).agg(panel_pct=('panel_pct', 'mean'), positive_pct=('positive_pct', 'mean'),
                                               retained_pct=('retained_pct', 'mean'),
                                               positive_links_mean=('positive_inference_links', 'mean'),
                                               retained_links_mean=('retained_links', 'mean'),
                                               over_uniform_mean=('retained_hits_over_uniform', 'mean'),
                                               over_matched_original_mean=('retained_hits_over_matched_original', 'mean')).reset_index()
    g.insert(0, 'version', label)
    rows.append(g)
    print(f'== {label}')
    print(g.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    for col in ('panel_pct', 'positive_pct', 'retained_pct'):
        print(f'{col}: all methods {g[col].min():.4f} to {g[col].max():.4f}; '
              f'RustScenic {g[g.method.eq("rustscenic")][col].min():.4f} to {g[g.method.eq("rustscenic")][col].max():.4f}; '
              f'pySCENIC {g[g.method.eq("reference")][col].min():.4f} to {g[g.method.eq("reference")][col].max():.4f}')
    raised = g.assign(raised=g.over_matched_original_mean > 1)[['reference', 'method', 'raised', 'over_matched_original_mean']]
    print(raised.to_string(index=False))
pd.concat(rows).to_csv(out, index=False)
