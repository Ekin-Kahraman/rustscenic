"""Count trees per target inside SCENIC+'s own TF-to-gene function (commit 840dab8), with SCENIC+'s pinned
arboreto 0.1.6 and scikit-learn 1.3.2. SCENIC+'s TF_to_gene.py is executed unmodified; only two imports
unrelated to the computation are stubbed (the SCENICPLUS class, used for type hints, and scenicplus.utils,
whose two helpers used here are executed from SCENIC+'s own source). arboreto's infer_partial_network is
wrapped so that each call also records the fitted tree count; arguments and outputs are otherwise unchanged.
usage: python -I scenicplus_trees.py <inputs dir> <dataset> <seed> <n_cpu>"""
import ast, json, sys, time, types
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
import sklearn, arboreto.core as core

here = Path(__file__).resolve().parent
inputs, ds, seed, ncpu = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
info = json.loads((inputs / ds / 'input.json').read_text())
x = sparse.load_npz(inputs / ds / 'matrix.npz').toarray()
df = pd.DataFrame(x, columns=info['genes'])

# stubs for imports not used by calculate_TFs_to_genes_relationships
pkg = types.ModuleType('scenicplus'); pkg.__path__ = []
cls = types.ModuleType('scenicplus.scenicplus_class'); cls.SCENICPLUS = object
utils = types.ModuleType('scenicplus.utils')
src = (here / 'sp_utils.py').read_text()
tree = ast.parse(src)
wanted = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('_create_idx_pairs', 'masked_rho4pairs', 'masked_rho')]
helper = ast.Module(body=ast.parse('import numpy as np\nimport pandas as pd\nfrom numba import njit, float64, int64, prange').body + wanted, type_ignores=[])
exec(compile(helper, 'scenicplus/utils.py', 'exec'), utils.__dict__)
sys.modules.update({'scenicplus': pkg, 'scenicplus.scenicplus_class': cls, 'scenicplus.utils': utils})

trees = {}
real = core.infer_partial_network
def recording(*args, **kw):
    kw = dict(kw); kw['include_meta'] = True
    links, meta = real(*args, **kw)
    trees[kw['target_gene_name']] = int(meta['n_estimators'].iloc[0])
    return links
mod = types.ModuleType('scenicplus.TF_to_gene')
code = (here / 'sp_TF_to_gene.py').read_text()
exec(compile(code, 'scenicplus/TF_to_gene.py', 'exec'), mod.__dict__)
mod.infer_partial_network = recording  # the name the function looks up at call time

start = time.perf_counter()
# joblib workers re-import modules, so run in-process (n_jobs=1 backend 'sequential') unless ncpu>1 with threads
import joblib
with joblib.parallel_backend('threading', n_jobs=ncpu):
    adj = mod.calculate_TFs_to_genes_relationships(df, info['tfs'], here / 'tmp-sp', method='GBM', n_cpu=ncpu, seed=seed)
seconds = time.perf_counter() - start
t = pd.Series(trees)
out = dict(dataset=ds, seed=seed, cells=x.shape[0], genes=x.shape[1], tfs=len(info['tfs']), scikit_learn=sklearn.__version__,
           targets=len(t), trees_mean=float(t.mean()), trees_median=float(t.median()), at_25=float((t == 25).mean()),
           trees_max=int(t.max()), edges=len(adj), seconds=seconds)
print(json.dumps(out))
t.to_csv(here / f'scenicplus-trees-{ds}-{seed}.csv', header=['n_estimators'])
