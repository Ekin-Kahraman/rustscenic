"""Full-panel input (run once on the laptop; the result is shipped in the inputs ZIP).

Cells: the first 100,000 cells of the atlas order used throughout the paper (all 1,306,127 cells of the public 10x
E18 mouse brain source, permuted with numpy default_rng(20261028), as in prepare_atlas.py).
Genes: the gene filter of the SCENIC protocol (Aibar et al. 2017; Van de Sande et al. 2020): at least 3 UMIs x 1% of
cells in total, detected in at least 1% of cells, and present in the cisTarget database, after summing duplicate
symbols. No variance ranking.
TFs: every gene of RustScenic's bundled mouse TF list (allTFs_mm, the SCENIC list) that passes the filter.
Values: library size 10,000 over all source genes, then log1p, exactly as the 3,000-gene atlas panel.
"""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from scipy import sparse


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def strings(values):
    return [v.decode() if isinstance(v, bytes) else str(v) for v in values]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--tfs', type=Path, required=True, help='allTFs_mm.txt from the rustscenic 0.7.0 package data')
    p.add_argument('--db', type=Path, required=True, help='public mm10 v10 gene ranking database (.feather)')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--cells', type=int, default=100000)
    p.add_argument('--block', type=int, default=65536)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with h5py.File(a.source) as f:
        g = f['mm10']
        n_genes, n_cells = map(int, g['shape'][:])
        names = strings(g['gene_names'][:])
        barcodes = strings(g['barcodes'][:])
        order = np.random.default_rng(20261028).permutation(n_cells)
        chosen = order[:a.cells]
        position = np.full(n_cells, -1, dtype=np.int64)
        position[chosen] = np.arange(a.cells)
        indptr = g['indptr'][:]
        pieces, where = [], []
        for start in range(0, n_cells, a.block):
            stop = min(start + a.block, n_cells)
            wanted = np.flatnonzero(position[start:stop] >= 0)
            if not len(wanted):
                continue
            lo, hi = int(indptr[start]), int(indptr[stop])
            block = sparse.csc_matrix((g['data'][lo:hi], g['indices'][lo:hi], indptr[start:stop + 1] - lo),
                                      shape=(n_genes, stop - start))
            pieces.append(block[:, wanted])
            where.append(position[start:stop][wanted])
            print('read source cells', stop, '/', n_cells, flush=True)
    counts = sparse.hstack(pieces, format='csc')
    columns = np.concatenate(where)
    counts = counts[:, np.argsort(columns)]  # columns now in the frozen order
    cells = [barcodes[i] for i in chosen]
    totals = np.asarray(counts.sum(axis=0)).ravel()
    # sum duplicate symbols, first-appearance order
    unique, index, inverse = [], {}, np.empty(n_genes, dtype=np.int64)
    for i, name in enumerate(names):
        if name not in index:
            index[name] = len(unique)
            unique.append(name)
        inverse[i] = index[name]
    collapse = sparse.csr_matrix((np.ones(n_genes), (inverse, np.arange(n_genes))), shape=(len(unique), n_genes))
    counts = (collapse @ counts).tocsr()  # genes x cells
    counts.eliminate_zeros()
    detected = np.diff(counts.indptr)  # stored entries per gene = cells with at least one UMI
    umis = np.asarray(counts.sum(axis=1)).ravel()
    min_cells, min_umis = 0.01 * a.cells, 3 * 0.01 * a.cells
    import pyarrow as pa
    db_genes = set(pa.ipc.open_file(pa.memory_map(str(a.db), 'r')).schema.names) - {'motifs'}
    in_db = np.array([name in db_genes for name in unique])
    keep = np.flatnonzero((detected >= min_cells) & (umis >= min_umis) & in_db)
    passing_without_db = int(((detected >= min_cells) & (umis >= min_umis)).sum())
    genes = [unique[i] for i in keep]
    tf_list = [t for t in a.tfs.read_text().split() if t]
    tfs = [t for t in tf_list if t in set(genes)]
    x = counts[keep].T.tocsr().astype(np.float32)
    factors = np.divide(10000., totals, out=np.zeros(len(totals)), where=totals > 0).astype(np.float32)
    x = sparse.diags(factors).dot(x).tocsr()
    np.log1p(x.data, out=x.data)
    with h5py.File(a.out / 'rna.h5', 'w') as f:
        f.attrs['shape'] = x.shape
        f.create_dataset('data', data=x.data, compression='gzip', compression_opts=1)
        f.create_dataset('indices', data=x.indices, compression='gzip', compression_opts=1)
        f.create_dataset('indptr', data=x.indptr)
        f.create_dataset('features', data=np.array(genes, dtype=h5py.string_dtype()))
        f.create_dataset('cells', data=np.array(cells, dtype=h5py.string_dtype()))
    (a.out / 'tfs.txt').write_text('\n'.join(tfs) + '\n')
    density = x.nnz / (x.shape[0] * x.shape[1])
    manifest = {'dataset': '10x E18 mouse brain 1M neurons, full-panel subset', 'cells': a.cells, 'genes': len(genes),
                'tfs': len(tfs), 'tf_list': 'rustscenic 0.7.0 data/allTFs_mm.txt', 'tf_list_size': len(tf_list),
                'tf_list_sha256': digest(a.tfs), 'cell_order_seed': 20261028, 'cells_rule': 'first cells of the paper atlas order',
                'gene_rule': 'SCENIC protocol filter: total UMIs >= 3 x 1% of cells, detected in >= 1% of cells, in the cisTarget database',
                'genes_passing_before_database_filter': passing_without_db, 'database_sha256': digest(a.db),
                'min_cells': min_cells, 'min_umis': min_umis, 'nonzeros': int(x.nnz), 'density': density,
                'normalisation': 'library size 10,000 over all source genes, log1p', 'source_sha256': digest(a.source),
                'files': {n: digest(a.out / n) for n in ('rna.h5', 'tfs.txt')}}
    (a.out / 'input.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({k: manifest[k] for k in ('cells', 'genes', 'tfs', 'nonzeros', 'density')}), flush=True)


if __name__ == '__main__':
    main()
