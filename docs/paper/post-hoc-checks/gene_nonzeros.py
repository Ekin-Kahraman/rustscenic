import sys, h5py, numpy as np, json
src, wide_panel, std_panel, out = sys.argv[1:5]
f = h5py.File(src, 'r'); g = f['mm10']
names = np.array([x.decode() for x in g['gene_names'][:]])
n = g['indices'].shape[0]; counts = np.zeros(len(names), dtype=np.int64)
step = 100_000_000
for s in range(0, n, step):
    counts += np.bincount(g['indices'][s:min(n, s+step)], minlength=len(names))
wide = [l for l in open(wide_panel).read().split('\n') if l]
std = json.load(open(std_panel))['genes']
bygene = {}
for nm, c in zip(names, counts): bygene[nm] = bygene.get(nm, 0) + int(c)
res = {'total_nnz': int(n), 'wide_genes': len(wide), 'std_genes': len(std),
       'wide_nnz_upper': sum(bygene.get(x, 0) for x in wide), 'std_nnz_upper': sum(bygene.get(x, 0) for x in std),
       'extra_nnz_upper': sum(bygene.get(x, 0) for x in wide if x not in set(std))}
json.dump(res, open(out, 'w'), indent=1); print(res)
