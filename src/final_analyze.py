import pandas as pd, numpy as np
from scipy import stats
D = pd.read_csv("out/final_metrics.csv"); T95 = lambda n: stats.t.ppf(0.95, n - 1)
def paired(g, meth, col):
    u = g[g.method == "uniform"].sort_values("seed")[col].values; c = g[g.method == meth].sort_values("seed")[col].values; ok = ~(np.isnan(u) | np.isnan(c)); return u[ok], c[ok]
rows = []
for (grp, ds, p), g in D.groupby(["group", "dataset", "p"]):
    for meth in ("adk", "cp"):
        r = dict(group=grp, dataset=ds, p=p, method=meth)
        for col, key in (("u1", "u1"), ("allpairs", "allp"), ("strong", "strong")):
            u, c = paired(g, meth, col)
            if len(u) < 3 or np.allclose(u, c): r[key + "_ch"], r[key + "_p"] = 0.0, 1.0
            else: r[key + "_ch"] = 100 * (u.mean() - c.mean()) / max(abs(u.mean()), 1e-12); r[key + "_p"] = stats.ttest_rel(u, c)[1]
        u, c = paired(g, meth, "u2"); d = c - u; r["u2_diff"] = d.mean(); r["u2_p"] = 1.0 if np.allclose(u, c) else stats.ttest_rel(u, c)[1]
        for col, mar, sign in (("attr_inf", 0.03, +1), ("mia", 0.02, +1), ("link", 0.03, -1)):
            u, c = paired(g, meth, col); d = c - u; mean = d.mean(); se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0; t = T95(len(d))
            r[col + "_ni"] = (mean + t * se <= mar) if sign > 0 else (mean - t * se >= -mar)
        u, c = paired(g, meth, "cm3"); r["cm3_ni"] = np.nan if len(u) < 3 else ((c - u) / abs(u.mean())).mean() - T95(len(u)) * ((c - u) / abs(u.mean())).std(ddof=1) / np.sqrt(len(u)) >= -0.10
        rows.append(r)
R = pd.DataFrame(rows); R["u1_better"] = (R.u1_p < 0.01) & (R.u1_ch > 0); R["u1_worse"] = (R.u1_p < 0.01) & (R.u1_ch < 0); R["u2_better"] = (R.u2_p < 0.01) & (R.u2_diff > 0); R["u2_worse"] = (R.u2_p < 0.01) & (R.u2_diff < 0)
R["priv_ni"] = R.attr_inf_ni & R.mia_ni & R.link_ni; R["success"] = R.u1_better & R.priv_ni; R["allp_worse"] = (R.allp_p < 0.01) & (R.allp_ch < 0); R["allp_better"] = (R.allp_p < 0.01) & (R.allp_ch > 0)
R.to_csv("out/final_metrics_summary.csv", index=False)
def show(sub, label):
    print(f"\n=== {label} ===")
    print(f"{'method':7} {'settings':>8} | {'U1 better':>9} {'U1 worse':>9} | {'U2 better':>9} {'U2 worse':>9} | {'privacy non-inf':>15} | {'SUCCESS (U1 + privacy)':>22} | {'CM3 non-inf':>11} | {'all-pairs better/worse':>22} | median U1 change")
    for meth in ("adk", "cp"):
        q = sub[sub.method == meth]; n = len(q)
        print(f"{meth:7} {n:8d} | {int(q.u1_better.sum()):9d} {int(q.u1_worse.sum()):9d} | {int(q.u2_better.sum()):9d} {int(q.u2_worse.sum()):9d} | {int(q.priv_ni.sum()):15d} | {int(q.success.sum()):22d} | {int(q.cm3_ni.fillna(False).sum()):11d} | {int(q.allp_better.sum()):10d}/{int(q.allp_worse.sum()):<10d} | {q.u1_ch.median():+.1f}%")
for grp, lab in (("dev", "DEVELOPMENT datasets (9; exploratory)"), ("heldout_real", "HELD-OUT real tables (5)"), ("heldout_sim_cont", "HELD-OUT new simulated tables, continuous (10)"), ("heldout_sim_tied", "HELD-OUT new simulated tables, with tied columns (10)")): show(R[R.group == grp], lab)
show(R[R.group.str.startswith("heldout")], "ALL HELD-OUT (confirmatory): 5 real + 20 simulated tables x 3 block shares")
