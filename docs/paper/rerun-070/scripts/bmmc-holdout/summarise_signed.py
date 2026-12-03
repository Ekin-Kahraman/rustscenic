"""Seed-within-donor then donor mean of the signed BMMC diagnostic JSONs."""
import json, sys
from pathlib import Path
import pandas as pd
rows = []
for p in sorted(Path(sys.argv[1]).glob('diagnostic-*.json')):
    d = json.loads(p.read_text())
    for name, r in d['results'].items():
        for f in r['folds']:
            rows.append(dict(n=d['cells'], seed=d['seed'], name=name, donor=f['donor'],
                             macro_f1=f['macro_f1'], balanced_accuracy=f['balanced_accuracy']))
f = pd.DataFrame(rows)
s = f.groupby(['n', 'name', 'donor'])[['macro_f1', 'balanced_accuracy']].mean().groupby(['n', 'name']).mean()
print(s.round(6).to_string())
s.to_csv(Path(sys.argv[1]) / 'signed-summary.csv')
