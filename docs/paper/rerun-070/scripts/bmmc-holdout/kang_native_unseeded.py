"""Pre-correction native scorer (no seed: ties broken by gene order), as at the first Kang evaluation.

Uses the 7 Nov scoring confirmation's score_block(..., 'native') with the installed
rustscenic 0.6.1, whose unseeded path is the earlier behaviour. --check compares the
scores with the 0.5.0-engine scores returned on 7 Nov before trusting the engine.
"""
import argparse, importlib.util, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
RS = Path('<local working copy>')
CONF = RS / 'RustScenic-Confirmation-20261107/rustscenic-confirmation'
SCOR = RS / 'RustScenic-Scoring-Confirmation-20261107/rustscenic-scoring-confirmation'
sys.path.insert(0, str(CONF))
spec = importlib.util.spec_from_file_location('scor_scoring', SCOR / 'scoring.py')
scor = importlib.util.module_from_spec(spec); spec.loader.exec_module(scor)
from matrix_io import strings, csr_slice
from polarity import signed_contrast
from utility import evaluate

ap = argparse.ArgumentParser()
ap.add_argument('--results', type=Path, required=True)
ap.add_argument('--out', type=Path, required=True)
ap.add_argument('--check', action='store_true')
a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
with h5py.File(CONF / 'external/rna.h5') as h:
    genes = strings(h['features'][:]); cells = strings(h['cells'][:]); x = csr_slice(h, 0, len(cells))
meta = pd.read_csv(CONF / 'external/cell-metadata.tsv', sep='\t', dtype={'donor': str}).set_index('cell').loc[cells]
summary = {}
for n in (5000, 20000):
    for seed in (777, 778, 779):
        pair = a.results / f'bmmc-train{n}-seed{seed}'
        common = json.loads((pair / 'assessment.json').read_text())['results']['rust_common']['signature_names']
        edges = pd.read_parquet(pair / 'rustscenic/eregulon-edges.parquet')
        for mode in ('union', 'signed'):
            sets = scor.signatures(edges, 'rustscenic', mode)
            frame = pd.concat([scor.score_block(x[i:i+2048], genes, cells[i:i+2048], sets, 'native', 4) for i in range(0, len(cells), 2048)])
            if mode == 'signed':
                frame = signed_contrast(frame)
            rec = {}
            if a.check:
                old = pd.read_parquet(RS / f'RustScenic-Confirmation-Results-Audit-20261107/returned/biology/{n}-{seed}/rustscenic-{mode}-native.parquet')
                rec['max_abs_vs_050_engine'] = float(np.abs(frame[old.columns].to_numpy() - old.to_numpy()).max())
            r = evaluate(frame[common], meta, f'rustscenic-{mode}-native-common')
            rec['folds'] = r['folds']
            summary[f'{n}-{seed}-{mode}'] = rec
            print(n, seed, mode, rec.get('max_abs_vs_050_engine'), round(float(np.mean([f['macro_f1'] for f in r['folds']])), 5), flush=True)
(a.out / 'native-unseeded.json').write_text(json.dumps(summary) + '\n')
for n in (5000, 20000):
    for mode in ('union', 'signed'):
        vals = {}
        for seed in (777, 778, 779):
            for f in summary[f'{n}-{seed}-{mode}']['folds']:
                vals.setdefault(f['donor'], []).append(f['macro_f1'])
        print('mean', n, mode, float(np.mean([np.mean(v) for v in vals.values()])))
