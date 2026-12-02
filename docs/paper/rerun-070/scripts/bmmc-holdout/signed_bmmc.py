"""Copy of RustScenic-Biological-Fidelity-20261107/assess_correction.py with only paths changed.

RESULTS (returned results folder) and the output folder are arguments; the
'all'-signature arm can be skipped with --common-only (Table S8 uses only the
common roster). Everything else, including the imported diagnose/utility/polarity
functions, is unchanged.
"""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, '<local working copy>/RustScenic-Biological-Fidelity-20261107')
import numpy as np
import pandas as pd
from diagnose import (PACKAGE, rank_contributions, score, signed_gene_sets, signed_contrast)
from utility import evaluate, marker_checks, write_json
sys.path.insert(0, str(PACKAGE / 'baseline'))
from biology import EXPECTED

ap = argparse.ArgumentParser()
ap.add_argument('--results', type=Path, required=True)
ap.add_argument('--out', type=Path, required=True)
ap.add_argument('--common-only', action='store_true')
args = ap.parse_args()
RESULTS, ROOT = args.results, args.out
ROOT.mkdir(parents=True, exist_ok=True)

contributions, genes, cells, cutoff = rank_contributions()
meta = pd.read_csv(PACKAGE/'holdout-inputs/cell-metadata.tsv', sep='\t', dtype={'donor':str}).set_index('cell')
info = json.loads((PACKAGE/'holdout-inputs/input.json').read_text())
kwargs = {'test_donors':info['test_donors'], 'train_donors':info['train_donors']}
for n in [5000, 20000]:
    take = list(range(n)) + list(range(20000, 30000))
    for seed in [777,778,779]:
        output = ROOT/f'diagnostic-{n}-{seed}.json'
        if output.exists():
            continue
        pair = RESULTS/f'bmmc-train{n}-seed{seed}'
        old = json.loads((pair/'assessment.json').read_text())
        common = old['results']['rust_common']['signature_names']
        results, markers, profiles = {}, {}, {}
        for method in ['rustscenic','reference']:
            sets = signed_gene_sets(pd.read_parquet(pair/method/'eregulon-edges.parquet'), method)
            original = json.loads((pair/method/'regulons.json').read_text())
            for tf, targets in original.items():
                assert set(targets) == set(sets.get(tf+'_activator',[])) | set(sets.get(tf+'_repressor',[]))
            start = time.perf_counter()
            signed_scores = score(contributions, genes, cells, cutoff, sets)
            frame = signed_contrast(signed_scores).iloc[take]
            profiles[method] = {'rescore_and_contrast_seconds': time.perf_counter()-start,
                               'signed_signatures':len(sets), 'TFs':len(frame.columns)}
            frame.to_parquet(ROOT/f'signed-contrast-{n}-{seed}-{method}.parquet')
            subsets = [('common',common)] if args.common_only else [('common',common), ('all',frame.columns.tolist())]
            for subset, columns in subsets:
                name = method+'_'+subset
                results[name] = evaluate(frame[columns], meta, name, **kwargs)
                mean = np.mean([f['macro_f1'] for f in results[name]['folds']])
                print(n,seed,name,round(mean,6),flush=True)
            markers[method] = marker_checks(frame.loc[meta.loc[frame.index,'split'].eq('test')], meta, EXPECTED)
        write_json(output, {'scope':'Post hoc diagnostic on previously inspected test donors; independent confirmation required',
                           'cells':n,'seed':seed,'common_tfs':common, 'results':results,
                           'marker_checks':markers,'profiles':profiles})
size_rows = []
for output in sorted(ROOT.glob('diagnostic-*.json')):
    result = json.loads(output.read_text())
    n, seed = result['cells'], result['seed']
    for method in ['rustscenic','reference']:
        sets = signed_gene_sets(pd.read_parquet(RESULTS/f'bmmc-train{n}-seed{seed}'/method/'eregulon-edges.parquet'), method)
        for tf in result['common_tfs']:
            pos, neg = set(sets.get(tf+'_activator',[])), set(sets.get(tf+'_repressor',[]))
            size_rows.append({'cells':n,'seed':seed,'method':method,'TF':tf,
                              'positive':len(pos),'negative':len(neg),'overlap':len(pos&neg),
                              'negative_fraction':len(neg)/len(pos|neg)})
pd.DataFrame(size_rows).to_csv(ROOT/'signed-target-composition.csv', index=False)
