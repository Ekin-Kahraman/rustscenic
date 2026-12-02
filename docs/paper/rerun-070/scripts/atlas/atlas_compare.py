import json, csv, glob, statistics as st, sys, os
R, T = sys.argv[1], sys.argv[2]
old = [r for r in csv.DictReader(open(T)) if r["dataset"] == "atlas"]
def oldv(cells, seed, method, k): return float(next(r[k] for r in old if r["cells"] == str(cells) and r["seed"] == str(seed) and r["method"] == method))
rows = []
for cells in (100000, 1306127):
    print(f"\n== {cells:,} cells")
    per = []
    for seed in (777, 778, 779):
        d = f"{R}/workflow/results/atlas-n{cells}-seed{seed}"
        v = {}
        for arm in ("rustscenic", "rustscenic-anchor-050"):
            e = json.load(open(f"{d}/{arm}/engine.json")); m = json.load(open(f"{d}/{arm}/monitor.json"))
            v[arm] = (e["input_to_export_s"] / 60, m["peak_tree_pss_mb"] / 1000, e.get("host"), e.get("cpu") or e.get("cpu_model"))
        n, a = v["rustscenic"], v["rustscenic-anchor-050"]
        o_rs, o_ref = oldv(cells, seed, "rustscenic", "input_to_export_s") / 60, oldv(cells, seed, "reference", "input_to_export_s") / 60
        o_rs_m, o_ref_m = oldv(cells, seed, "rustscenic", "peak_pss_gb"), oldv(cells, seed, "reference", "peak_pss_gb")
        r_t, r_m = n[0] / a[0], n[1] / a[1]
        per.append(dict(seed=seed, new_t=n[0], new_m=n[1], anc_t=a[0], anc_m=a[1], r_t=r_t, r_m=r_m, o_rs=o_rs, o_ref=o_ref, o_rs_m=o_rs_m, o_ref_m=o_ref_m, host=n[2]))
        print(f"seed {seed}: 0.7.0 {n[0]:6.2f} min {n[1]:5.3f} GB | anchor 0.5.0 {a[0]:6.2f} min {a[1]:5.3f} GB | 0.7.0/0.5.0 time {r_t:.4f} mem {r_m:.4f} | host {n[2]} | published 0.5.0 {o_rs:6.2f} min {o_rs_m:5.3f} GB, pySCENIC {o_ref:7.2f} min {o_ref_m:7.3f} GB")
    med = lambda k: st.median(p[k] for p in per)
    ref_t, ref_m = med("o_ref"), med("o_ref_m")
    print(f"medians: 0.7.0 {med('new_t'):.2f} min {med('new_m'):.3f} GB; anchor {med('anc_t'):.2f} min {med('anc_m'):.3f} GB; published 0.5.0 {med('o_rs'):.2f} min {med('o_rs_m'):.3f} GB; pySCENIC {ref_t:.2f} min {ref_m:.3f} GB")
    print(f"0.7.0 vs anchor: time ratio median {med('r_t'):.4f} (range {min(p['r_t'] for p in per):.4f}-{max(p['r_t'] for p in per):.4f}); memory ratio median {med('r_m'):.4f}")
    print(f"A direct ratio of medians: {ref_t/med('new_t'):.2f}x faster, {100*(1-med('new_m')/ref_m):.1f}% less memory")
    adj_t = [p["o_rs"] * p["r_t"] for p in per]; adj_m = [p["o_rs_m"] * p["r_m"] for p in per]
    print(f"B anchor-adjusted (published 0.5.0 x same-job 0.7.0/0.5.0): median {st.median(adj_t):.2f} min {st.median(adj_m):.3f} GB -> {ref_t/st.median(adj_t):.2f}x, {100*(1-st.median(adj_m)/ref_m):.1f}% less; within-pair median ratio {st.median(p['o_ref']/(p['o_rs']*p['r_t']) for p in per):.2f}x")
