import pandas as pd, numpy as np, sys
from scipy import stats
f = sys.argv[1]; D = pd.read_csv(f); T95 = lambda n: stats.t.ppf(0.95, n - 1); rows = []; methods = [m for m in D.method.unique() if m != "uniform"]
for (grp, ds, p), g in D.groupby(["group", "dataset", "p"]):
    gu = g[g.method == "uniform"].sort_values("seed")
    for meth in methods:
        gm = g[g.method == meth].sort_values("seed"); r = dict(group=grp, dataset=ds, p=p, method=meth); u, c = gu.u1.values, gm.u1.values; same = np.allclose(u, c)
        r["u1_ch"] = 0.0 if same else 100 * (u.mean() - c.mean()) / abs(u.mean()); r["u1_p"] = 1.0 if same else stats.ttest_rel(u, c)[1]
        if gu.u2.notna().all(): d2 = gm.u2.values - gu.u2.values; r["u2_diff"] = d2.mean(); r["u2_p"] = 1.0 if np.allclose(d2, 0) else stats.ttest_rel(gu.u2.values, gm.u2.values)[1]
        for col, mar, sign in (("attr_inf", 0.03, +1), ("mia", 0.02, +1), ("link", 0.03, -1)):
            d = gm[col].values - gu[col].values; mean = d.mean(); se = d.std(ddof=1) / np.sqrt(len(d)); t = T95(len(d)); r[col + "_ni"] = (mean + t * se <= mar) if sign > 0 else (mean - t * se >= -mar); r[col + "_diff"] = mean
        u, c = gu.cm3.values, gm.cm3.values; ok = ~(np.isnan(u) | np.isnan(c)); u, c = u[ok], c[ok]
        r["cm3_ni"] = np.nan if len(u) < 3 else (((c - u) / abs(u.mean())).mean() - T95(len(u)) * ((c - u) / abs(u.mean())).std(ddof=1) / np.sqrt(len(u)) >= -0.10); r["dH"] = gm.dH.mean(); r["kmin_ratio"] = (gm.kmin / gm.kb).mean(); rows.append(r)
R = pd.DataFrame(rows); R["u1_better"] = (R.u1_p < 0.01) & (R.u1_ch > 0); R["u1_worse"] = (R.u1_p < 0.01) & (R.u1_ch < 0); R["priv_ni"] = R.attr_inf_ni & R.mia_ni & R.link_ni; R["success"] = R.u1_better & R.priv_ni
if "u2_p" in R: R["u2_better"] = (R.u2_p < 0.01) & (R.u2_diff > 0); R["u2_worse"] = (R.u2_p < 0.01) & (R.u2_diff < 0)
R.to_csv(f.replace(".csv", "_summary.csv"), index=False)
print(f"{'group':14} {'method':8} {'n':>3} | {'utility better/worse':>20} {'median':>8} | {'privacy NI(all 3)':>17} | {'SUCCESS':>7} | {'CM3 NI':>7} | {'mean dH':>8} {'kmin/kb':>8}" + (" | downstream better/worse" if "u2_better" in R else ""))
for grp in sorted(R.group.unique()) + ["ALL"]:
    for meth in methods:
        q = R[(R.method == meth) & ((R.group == grp) | (grp == "ALL"))]
        print(f"{grp:14} {meth:8} {len(q):3d} | {int(q.u1_better.sum()):9d}/{int(q.u1_worse.sum()):<10d} {q.u1_ch.median():+7.1f}% | {int(q.priv_ni.sum()):17d} | {int(q.success.sum()):7d} | {int(q.cm3_ni.fillna(False).sum()):3d}/{int(q.cm3_ni.notna().sum()):<3d} | {q.dH.mean():+8.3f} {q.kmin_ratio.mean():8.2f}" + (f" | {int(q.u2_better.sum())}/{int(q.u2_worse.sum())}" if "u2_better" in R else ""))
