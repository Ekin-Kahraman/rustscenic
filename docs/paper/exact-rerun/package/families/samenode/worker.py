"""One tool in one fresh process, from the same saved matrix to exported outputs.

rustscenic: the public entry point, rustscenic.pipeline.run, with its defaults (0.7.0: exact binning, current stopping
            rule), the TF list, the public cisTarget database file and its motif annotations, and one setting: a
            5,000-tree ceiling as in arboreto (pipeline.run's default ceiling is 500).
pyscenic:   pySCENIC 0.12.1 and arboreto 0.1.6 through their own functions, with the settings of the earlier benchmark
            (top-50 modules, rho 0.03, at least 10 genes, rank threshold 1,500, AUC 0.05, NES 3), the public cisTarget
            database read through ctxcore's FeatherRankingDatabase, and pySCENIC's AUCell on its dense expression table.

Each stage writes phase.json, so monitoring.py records which stage every memory sample belongs to.
"""
import argparse
import importlib.metadata
import io
import json
import os
import re
import socket
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import anndata as ad

from common import digest, read_json, write_json
from data_io import load_matrix

HERE = Path(__file__).resolve().parent


def installed(pkg):
    try:
        return importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        return None


class Phases:
    """Stage times, and the current stage in phase.json for the memory monitor."""

    def __init__(self, out):
        self.out, self.stages, self.current, self.started = out, {}, None, None

    def enter(self, name):
        now = time.perf_counter()
        if self.current is not None:
            self.stages[self.current] = self.stages.get(self.current, 0.0) + now - self.started
        self.current, self.started = name, now
        write_json(self.out / 'phase.json', {'phase': name})
        print('STAGE', name, flush=True)

    def run(self, name, fn):
        self.enter(name)
        result = fn()
        self.enter('between_stages')
        return result

    def close(self):
        self.enter('output')


class StageEcho(io.TextIOBase):
    """Passes pipeline.run's log through and turns its '[k/8] stage' lines into phases."""
    PATTERN = re.compile(r'^\[(\d)/8\]\s+([A-Za-z]+)')
    NAMES = {'1': 'load', '2': 'preproc', '3': 'topics', '4': 'grn', '5': 'regulons', '6': 'cistarget',
             '7': 'enhancer', '8': 'aucell'}

    def __init__(self, stream, phases):
        self.stream, self.phases, self.buffer = stream, phases, ''

    def write(self, text):
        self.stream.write(text)
        self.buffer += text
        while '\n' in self.buffer:
            line, self.buffer = self.buffer.split('\n', 1)
            match = self.PATTERN.match(line.strip())
            if match:
                self.phases.enter('pipeline_' + self.NAMES.get(match[1], match[2].lower()) + '_' + match[1])
        return len(text)

    def flush(self):
        self.stream.flush()


def rustscenic_arm(rna, tfs, db, annotations, seed, out, phases):
    import rustscenic
    import rustscenic.pipeline
    echo = StageEcho(sys.stdout, phases)
    previous, sys.stdout = sys.stdout, echo
    try:
        # Only the tree ceiling is set: pipeline.run's default is 500, arboreto's (and pySCENIC's) is 5,000.
        result = rustscenic.pipeline.run(rna, out / 'pipeline', tfs=tfs, motif_rankings=str(db),
                                         motif_annotations=str(annotations), grn_n_estimators=5000, seed=seed,
                                         verbose=True)
    finally:
        sys.stdout = previous
    phases.enter('between_stages')
    folder = out / 'pipeline'
    grn = pd.read_parquet(folder / 'grn.parquet')
    regulons = json.loads((folder / 'regulons.json').read_text())
    manifest = read_json(folder / 'manifest.json') if (folder / 'manifest.json').exists() else {}
    fit = {}
    for key in ('grn_fit', 'grn'):
        if isinstance(manifest.get(key), dict):
            fit = manifest[key]
            break
    activity = pd.read_parquet(folder / 'aucell.parquet') if (folder / 'aucell.parquet').exists() else None
    return {'grn': grn, 'regulons': regulons, 'activity': activity, 'fit': fit,
            'pipeline_elapsed': getattr(result, 'elapsed', None), 'pipeline_memory': getattr(result, 'memory', None),
            'rustscenic_version': rustscenic.__version__}


def canonical_name(name):
    name = str(name)
    if name.endswith('(+)'):
        return name[:-3] + '_activator'
    if name.endswith('(-)'):
        return name[:-3] + '_repressor'
    return name


GRN_SETTINGS = {'n_estimators': 5000, 'learning_rate': 0.01, 'max_features': 0.1, 'subsample': 0.9, 'max_depth': 3,
                'early_stop_window': 25}  # arboreto's GRNBoost2 defaults (SGBM_KWARGS, early stop window 25)


def pyscenic_arm(rna, tfs, db, annotations, seed, threads, phases):
    from grn_reference import infer_multiprocessing
    from pyscenic.utils import modules_from_adjacencies
    from pyscenic.prune import prune2df
    from pyscenic.transform import df2regulons
    from pyscenic.aucell import aucell
    from ctxcore.genesig import GeneSignature
    from ctxcore.rnkdb import FeatherRankingDatabase
    from process_guard import guard_aucell_workers
    links, _, fit, conversion_s, execution_s = phases.run('grn', lambda: infer_multiprocessing(
        rna.X, rna.var_names.tolist(), tfs, GRN_SETTINGS, seed, threads))
    fit.update(conversion_s=conversion_s, execution_s=execution_s)
    expr = phases.run('dense_expression', rna.to_df)
    modules = phases.run('modules', lambda: list(modules_from_adjacencies(links, expr, thresholds=(), top_n_targets=(50,),
        top_n_regulators=(), min_genes=10, keep_only_activating=False, rho_dichotomize=True, rho_threshold=.03,
        rho_mask_dropouts=False)))
    database = FeatherRankingDatabase(str(db), name='mm10-v10-genes')
    enriched = phases.run('cistarget', lambda: prune2df([database], modules, str(annotations), rank_threshold=1500,
        auc_threshold=.05, nes_threshold=3., weighted_recovery=False, client_or_address='custom_multiprocessing',
        num_workers=threads, filter_for_annotation=True))
    refs = df2regulons(enriched) if not enriched.empty else []
    regulons = {canonical_name(r.name): sorted(r.genes) for r in refs if len(r.genes) >= 5}
    guard_aucell_workers()
    signatures = [GeneSignature(name, genes) for name, genes in regulons.items()]
    activity = phases.run('aucell', lambda: aucell(expr, signatures, auc_threshold=.05, noweights=True, normalize=False,
                                                   seed=seed, num_workers=threads)) if signatures else None
    return {'grn': links, 'regulons': regulons, 'activity': activity, 'fit': fit, 'n_modules': len(modules)}


def save_activity(out, frame, cells):
    if frame is None or frame.empty:
        write_json(out / 'activity-summary.json', [])
        return
    frame = frame.reindex(index=cells)
    values = frame.to_numpy(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite activity')
    sample = np.sort(np.random.default_rng(20261028).choice(len(frame), size=min(10000, len(frame)), replace=False))
    pd.DataFrame(values[sample], index=frame.index[sample], columns=[str(c) for c in frame.columns]).to_parquet(
        out / 'sampled-activity.parquet')
    write_json(out / 'activity-summary.json', [{'signature': str(c), 'mean': float(values[:, j].mean()),
                                                'std': float(values[:, j].std()), 'nonzero_cells': int(np.count_nonzero(values[:, j]))}
                                               for j, c in enumerate(frame.columns)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tool', choices=['rustscenic', 'pyscenic'], required=True)
    p.add_argument('--inputs', type=Path, required=True, help='folder with rna.h5, tfs.txt and input.json')
    p.add_argument('--cells', type=int, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--db', type=Path, required=True, help='public cisTarget gene ranking database (.feather)')
    p.add_argument('--annotations', type=Path, required=True)
    p.add_argument('--threads', type=int, default=16)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    phases = Phases(a.out)
    began = time.perf_counter()
    x, genes, cells = phases.run('rna_load', lambda: load_matrix(a.inputs / 'rna.h5', a.cells))
    rna = ad.AnnData(x, obs=pd.DataFrame(index=cells), var=pd.DataFrame(index=genes))
    tfs = (a.inputs / 'tfs.txt').read_text().split()
    if a.tool == 'rustscenic':
        result = rustscenic_arm(rna, tfs, a.db, a.annotations, a.seed, a.out, phases)
    else:
        result = pyscenic_arm(rna, tfs, a.db, a.annotations, a.seed, a.threads, phases)
    analysis_s = time.perf_counter() - began
    phases.close()
    grn = result['grn']
    if grn.empty or not np.isfinite(grn['importance']).all():
        raise ValueError('Empty or nonfinite network')
    grn.attrs.clear()
    grn.to_parquet(a.out / 'network.parquet')
    write_json(a.out / 'regulons.json', {str(k): sorted(map(str, v)) for k, v in result['regulons'].items()})
    save_activity(a.out, result['activity'], cells)
    record = {'status': 'complete', 'tool': a.tool, 'cells': len(cells), 'genes': len(genes), 'tfs': len(tfs),
              'seed': a.seed, 'threads': a.threads, 'host': socket.gethostname(), 'job_id': os.environ.get('LSB_JOBID', ''),
              'analysis_s': analysis_s, 'stages_s': phases.stages, 'fit': result['fit'], 'regulons': len(result['regulons']),
              'edges': int(len(grn)), 'n_modules': result.get('n_modules'),
              'pipeline_elapsed': result.get('pipeline_elapsed'), 'pipeline_memory_gb': result.get('pipeline_memory'),
              'input_manifest': read_json(a.inputs / 'input.json'), 'database_sha256': digest(a.db),
              'versions': {k: installed(k) for k in ('rustscenic', 'pyscenic', 'arboreto', 'ctxcore', 'scikit-learn', 'numpy',
                                                     'pandas', 'scipy', 'anndata', 'dask', 'distributed')}}
    write_json(a.out / 'result.json', json.loads(json.dumps(record, default=lambda v: v.item() if hasattr(v, 'item') else str(v))))
    print(json.dumps({k: record[k] for k in ('tool', 'cells', 'analysis_s', 'regulons', 'edges')}), flush=True)


if __name__ == '__main__':
    main()
