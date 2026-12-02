"""Trace reference-link coverage through the frozen RNA benchmark outputs."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path

import pandas as pd


def read_verified(path, expected_hash):
    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != expected_hash:
        raise ValueError(f"Checksum mismatch for {path}")
    return contents


def positive_edges(path, expected_hash):
    frame = pd.read_parquet(
        BytesIO(read_verified(path, expected_hash)), columns=["TF", "target", "importance"]
    )
    return set(frame.loc[frame.importance.gt(0), ["TF", "target"]].itertuples(
        index=False, name=None
    ))


def audit(inputs, results):
    package_hashes = {}
    for line in (inputs.parent / "SHA256SUMS").read_text().splitlines():
        digest, path = line.split(maxsplit=1)
        package_hashes[path] = digest
    rows = []
    for dataset in ("hESC", "mDC", "mESC"):
        source = inputs / dataset
        manifest_path = source / "input.json"
        manifest = json.loads(manifest_path.read_text())
        genes, tfs = set(manifest["genes"]), set(manifest["tfs"])
        reference_links = {}
        for ref in manifest["references"]:
            path = source / ref["file"]
            contents = read_verified(path, package_hashes[str(path.relative_to(inputs.parent))])
            table = pd.read_csv(BytesIO(contents), sep="\t")
            reference_links[ref["file"]] = {
                (tf, target)
                for tf, target in table[["TF", "target"]].itertuples(index=False, name=None)
                if tf in tfs and target in genes and tf != target
            }
        for seed in (777, 778, 779):
            for method in ("rustscenic", "reference"):
                run = results / f"rna-{dataset}-seed{seed}" / method
                receipt = json.loads((run / "complete.json").read_text())
                if (receipt["status"], receipt["method"], receipt["seed"]) != (
                    "complete", method, seed
                ):
                    raise ValueError(f"Unexpected run receipt for {run}")
                read_verified(manifest_path, receipt["source"]["input"])
                original = positive_edges(run / "grn.parquet", receipt["outputs"]["grn.parquet"])
                retained = positive_edges(
                    run / "pruned-network.parquet", receipt["outputs"]["pruned-network.parquet"]
                )
                scores = json.loads(read_verified(
                    run / "reference-recovery.json",
                    receipt["outputs"]["reference-recovery.json"],
                ))
                final = {r["reference"]: r for r in scores if r["stage"] == "motif_pruned"}
                for ref in manifest["references"]:
                    eligible = reference_links[ref["file"]]
                    inferred_hits = eligible & original
                    final_hits = eligible & retained
                    recorded = final[ref["file"]]
                    if (len(eligible) != ref["eligible_links"]
                            or len(eligible) != recorded["eligible_reference_links"]
                            or len(final_hits) != recorded["retained_reference_hits"]
                            or not final_hits <= inferred_hits):
                        raise ValueError(f"Inconsistent coverage for {run / ref['file']}")
                    rows.append({
                        "dataset": dataset,
                        "reference": ref["file"],
                        "method": method,
                        "seed": seed,
                        "source_nonself_links": ref["source_nonself_links"],
                        "eligible_links": len(eligible),
                        "positive_inference_links": len(inferred_hits),
                        "retained_links": len(final_hits),
                        "retained_hits_over_uniform": recorded["retained_hits_over_uniform"],
                        "retained_hits_over_matched_original":
                            recorded["retained_hits_over_matched_original"],
                    })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="Frozen rna-inputs directory")
    parser.add_argument("results", type=Path, help="HPC return's results directory")
    parser.add_argument("output", type=Path, help="Destination CSV")
    args = parser.parse_args()
    audit(args.inputs, args.results).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
