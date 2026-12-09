"""Same-node comparison: whole workflow and GRN stage, time and peak PSS, per job (both tools on one node)."""
import csv, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1])  # extracted/
rows = []
for family, pattern in (('samenode', 'samenode/n*-seed*'), ('fullpanel', 'fullpanel/n*-seed*')):
    for case in sorted(ROOT.glob(pattern)):
        cells, seed = case.name.split('-seed')
        for tool in ('rustscenic', 'pyscenic'):
            d = case / tool
            r = json.loads((d / 'result.json').read_text())
            m = json.loads((d / 'monitor.json').read_text())
            mem = pd.read_csv(d / 'memory.csv')
            mem['pss_gb'] = mem.pss_mb / 1000
            grn_phase = 'pipeline_grn_4' if tool == 'rustscenic' else 'grn'
            grn_s = (r['pipeline_elapsed'] or {}).get('grn') if tool == 'rustscenic' else r['stages_s'].get('grn')
            by_phase = mem.groupby('phase').pss_gb.max().to_dict()
            rows.append({'family': family, 'cells': int(cells[1:]), 'seed': int(seed), 'tool': tool, 'host': r['host'],
                         'workflow_min': m['process_wall_s'] / 60, 'analysis_min': r['analysis_s'] / 60,
                         'peak_pss_gb': (m['peak_tree_pss_mb'] or np.nan) / 1000, 'grn_min': grn_s / 60,
                         'grn_peak_pss_gb': by_phase.get(grn_phase, np.nan),
                         'aucell_peak_pss_gb': by_phase.get('pipeline_aucell_8' if tool == 'rustscenic' else 'aucell', np.nan),
                         'trees_median': r['fit'].get('fitted_trees_median'), 'trees_max': r['fit'].get('fitted_trees_max'),
                         'regulons': r['regulons'], 'genes': r['genes'], 'tfs': r['tfs'],
                         'pss_incomplete': m.get('pss_incomplete_samples')})
t = pd.DataFrame(rows)
t.to_csv(Path(sys.argv[2]) / 'samenode-runs.csv', index=False)
pd.set_option('display.width', 250)
print(t.drop(columns=['family']).to_string(index=False, float_format=lambda v: f'{v:.2f}'))
w = t.pivot_table(index=['family', 'cells', 'seed'], columns='tool', values=['workflow_min', 'peak_pss_gb', 'grn_min', 'grn_peak_pss_gb'])
ratio = pd.DataFrame({'speed_workflow': w['workflow_min']['pyscenic'] / w['workflow_min']['rustscenic'],
                      'memory_saving_workflow': 1 - w['peak_pss_gb']['rustscenic'] / w['peak_pss_gb']['pyscenic'],
                      'speed_grn': w['grn_min']['pyscenic'] / w['grn_min']['rustscenic'],
                      'memory_saving_grn': 1 - w['grn_peak_pss_gb']['rustscenic'] / w['grn_peak_pss_gb']['pyscenic']})
ratio.to_csv(Path(sys.argv[2]) / 'samenode-ratios.csv')
print(ratio.to_string(float_format=lambda v: f'{v:.3f}'))
med = t.groupby(['family', 'cells', 'tool'])[['workflow_min', 'peak_pss_gb', 'grn_min', 'grn_peak_pss_gb', 'aucell_peak_pss_gb', 'regulons']].median()
med.to_csv(Path(sys.argv[2]) / 'samenode-medians.csv')
print(med.to_string(float_format=lambda v: f'{v:.2f}'))
print(ratio.groupby(level=[0, 1]).median().to_string(float_format=lambda v: f'{v:.3f}'))
