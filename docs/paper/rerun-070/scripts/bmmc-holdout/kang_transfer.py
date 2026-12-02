"""Kang et al. transfer of frozen BMMC networks, using the packages' own code.

Run with RustScenic-Minerva-Final-20261111/qa-reference-env (pyscenic 0.12.1,
scikit-learn 1.3.2, rustscenic 0.6.1). Functions are imported unchanged from:
  * 7 Nov confirmation: scoring.signatures, scoring.score_block ('shared' pySCENIC scorer)
  * 7 Nov scoring confirmation: scoring.score_block ('seeded' native scorer, Note 11)
  * 8 Nov directional confirmation: scoring.score_block (seeded native, float32)
  * utility.evaluate, polarity.signed_contrast (identical in all packages)
The loop bodies follow biology.run (7 Nov), worker.biology (7 Nov scoring) and
worker.biology (8 Nov directional). Controls already network-independent
(PCA50, permutations, random sets) are not rerun. No network is refitted.
"""
import argparse, importlib.util, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import h5py

RS = Path('<local working copy>')
CONF = RS / 'RustScenic-Confirmation-20261107/rustscenic-confirmation'
SCOR = RS / 'RustScenic-Scoring-Confirmation-20261107/rustscenic-scoring-confirmation'
DIRP = RS / 'RustScenic-Directional-Confirmation-20261108/rustscenic-directional-confirmation'
sys.path.insert(0, str(CONF))  # common, matrix_io, polarity, utility, process_guard (shared helpers)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


conf_scoring = load('conf_scoring', CONF / 'scoring.py')
scor_scoring = load('scor_scoring', SCOR / 'scoring.py')
dir_scoring = load('dir_scoring', DIRP / 'scoring.py')
from matrix_io import strings, csr_slice
from polarity import signed_contrast, signed_gene_sets
from utility import evaluate


def blocks(fn, x, genes, cells, sets, *extra):
    return pd.concat([fn(x[i:i+2048], genes, cells[i:i+2048], sets, *extra) for i in range(0, len(cells), 2048)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', type=Path, required=True)  # bmmc-train*/{rustscenic,reference}/eregulon-edges.parquet + assessment.json
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--methods', nargs='+', default=['rustscenic', 'reference'])
    ap.add_argument('--runs', nargs='+', default=['5000-777', '5000-778', '5000-779', '20000-777', '20000-778', '20000-779'])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    inputs = CONF / 'external'
    with h5py.File(inputs / 'rna.h5') as h:
        genes = strings(h['features'][:]); cells = strings(h['cells'][:]); x = csr_slice(h, 0, len(cells))
    meta = pd.read_csv(inputs / 'cell-metadata.tsv', sep='\t', dtype={'donor': str}).set_index('cell').loc[cells]
    for run in a.runs:
        n, seed = map(int, run.split('-'))
        target = a.out / f'{n}-{seed}.json'
        if target.exists():
            continue
        pair = a.results / f'bmmc-train{n}-seed{seed}'
        common = json.loads((pair / 'assessment.json').read_text())['results']['rust_common']['signature_names']
        results, coverage = {}, {}
        for method in a.methods:
            edges = pd.read_parquet(pair / method / 'eregulon-edges.parquet')
            # 7 Nov confirmation: shared pySCENIC scorer, union and signed, common and all
            for mode in ['union', 'signed']:
                sets = conf_scoring.signatures(edges, method, mode)
                frame = blocks(conf_scoring.score_block, x, genes, cells, sets, 'shared', 1)
                if mode == 'signed':
                    frame = signed_contrast(frame)
                if not set(common) <= set(frame):
                    raise ValueError('Original common TF roster changed')
                frame.to_parquet(a.out / f'{n}-{seed}-{method}-{mode}-shared.parquet')
                coverage[f'{method}-{mode}'] = conf_scoring.coverage(sets, genes)
                for subset, columns in [('common', common), ('all', frame.columns.tolist())]:
                    name = f'{method}-{mode}-{subset}'
                    results[name] = evaluate(frame[columns], meta, name)
            # 8 Nov scoring confirmation: corrected (seeded) native scorer, RustScenic networks only
            if method == 'rustscenic':
                for mode in ['union', 'signed']:
                    sets = scor_scoring.signatures(edges, 'rustscenic', mode)
                    frame = blocks(scor_scoring.score_block, x, genes, cells, sets, 'seeded', 4)
                    if mode == 'signed':
                        frame = signed_contrast(frame)
                    frame.to_parquet(a.out / f'{n}-{seed}-rustscenic-{mode}-seeded.parquet')
                    results[f'rustscenic-{mode}-seeded-common'] = evaluate(frame[common], meta, mode)
            # 8 Nov directional confirmation: seeded native, float32, two columns per common TF
            names = [tf + s for tf in common for s in ('_activator', '_repressor')]
            sets = dir_scoring.signatures(edges, method, 'directional')
            sets = {k: sets[k] for k in names if k in sets}
            scored = pd.concat([dir_scoring.score_block(x[i:i+2048], genes, cells[i:i+2048], sets)
                                for i in range(0, len(cells), 2048)])
            scored = scored.reindex(columns=names, fill_value=0.).astype(np.float32)
            scored.to_parquet(a.out / f'{n}-{seed}-{method}-directional.parquet')
            contrast = signed_contrast(scored)[common]
            for mode, frame in (('contrast', contrast), ('directional', scored)):
                results[f'{method}-{mode}-dirpkg'] = evaluate(frame, meta, method + '_' + mode)
        expr = pd.DataFrame(x.toarray(), index=cells, columns=genes)
        present = [g for g in common if g in expr]
        if present:
            results['common-tf-expression'] = evaluate(expr[present], meta, 'common-tf-expression')
        target.write_text(json.dumps({'training_cells': n, 'seed': seed, 'common_tfs': common,
                                      'results': results, 'coverage': coverage}, indent=1) + '\n')
        print(n, seed, {k: round(float(np.mean([f['macro_f1'] for f in v['folds']])), 4) for k, v in results.items()}, flush=True)


if __name__ == '__main__':
    main()
