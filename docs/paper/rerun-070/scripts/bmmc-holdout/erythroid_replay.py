"""Erythroid CRISPR screen (GSE274113) and GATA1 PRO-seq (GSE274110) replay on chosen BMMC networks.

Uses freeze.build and benchmark.run from RustScenic-Minerva-Final-20261111 unchanged.
proseq.run is copied with only its two hard-coded input paths made arguments.
Run with the package's qa-reference-env.
"""
import argparse, json, os, sys
from pathlib import Path
PKG = Path('<local working copy>/RustScenic-Minerva-Final-20261111/rustscenic-minerva-final')
sys.path.insert(0, str(PKG))
import numpy as np
import pandas as pd
import freeze, benchmark
from benchmark import build_rankings, score_rank

HOLDOUT = Path('<local working copy>/RustScenic-Paper-Validation-20261106/rustscenic-paper-validation/holdout-inputs')


def proseq_run(inputs, out):  # copy of proseq.run; ROOT paths replaced by PKG/inputs arguments
    contrast = "24h_GATA1vs24h_AAVS1"
    columns = ["Symbol", f"padj_{contrast}", f"log2FoldChange_{contrast}"]
    table = pd.read_csv(PKG / "resources/GSE274110-GATA1-PROseq.tsv.gz", sep="\t", usecols=columns)
    table = table.dropna(subset=["Symbol"]).drop_duplicates("Symbol", keep=False).dropna()
    table = table[table.Symbol.ne("GATA1")].set_index("Symbol")
    responders = (table.iloc[:, 0] <= .05) & (table.iloc[:, 1].abs() >= .25)
    with np.load(inputs / "networks.npz") as loaded:
        data = {name: loaded[name] for name in loaded.files}
    tf = data["tfs"].tolist().index("GATA1")
    eligible = np.isin(data["genes"], table.index)
    response = responders.loc[data["genes"][eligible]].to_numpy()
    if not 0 < response.sum() < len(response):
        raise ValueError("No evaluable GATA1 PRO-seq comparison")
    ranked, _ = build_rankings(data)
    runs = json.loads((inputs / "networks-provenance.json").read_text())["runs"]
    rows = []
    for index, record in enumerate(runs):
        for variant, scores in ranked.items():
            rows.append({
                "method": record["method"], "seed": record["seed"], "ranking": variant,
                "eligible_genes": len(response), "responsive_genes": int(response.sum()),
                "screen_responsive_genes": int(responders.sum()),
                **score_rank(response, scores[index, tf, eligible], int(data["final"][index, tf, eligible].sum())),
            })
    pd.DataFrame(rows).to_csv(out / "gata1-proseq.csv", index=False)


ap = argparse.ArgumentParser()
ap.add_argument('--results', type=Path, required=True)
ap.add_argument('--out', type=Path, required=True)
a = ap.parse_args()
inputs = a.out / 'inputs'
freeze.build(HOLDOUT, a.results, inputs)
if not (inputs / 'screen').exists():
    os.symlink(PKG / 'inputs/screen', inputs / 'screen')
# check the rebuilt arrays against the frozen ones that were sent (identical expected for the 6 Nov networks)
with np.load(inputs / 'networks.npz') as new, np.load(PKG / 'inputs/networks.npz') as sent:
    diff = {k: (bool(np.array_equal(new[k], sent[k]))) for k in sent.files}
print('arrays equal to the sent 6 Nov networks.npz:', diff, flush=True)
(a.out / 'array-equality-vs-sent.json').write_text(json.dumps(diff, indent=1) + '\n')
bio = a.out / 'bio'
benchmark.run(inputs, bio)
proseq_run(inputs, bio)
