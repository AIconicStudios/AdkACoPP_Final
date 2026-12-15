import pandas as pd, numpy as np
from scipy import stats
D = pd.read_csv("out/final_metrics_random.csv"); T95 = lambda n: stats.t.ppf(0.95, n - 1); rows = []
for (grp, ds, p), g in D.groupby(["group", "dataset", "p"]):
    gu = g[g.method == "uniform"].sort_values("seed")
    for meth in ("adk", "cp"):
        gm = g[g.method == meth].sort_values("seed"); r = dict(group=grp, dataset=ds, p=p, method=meth)
        u, c = gu.u1.values, gm.u1.values; same = np.allclose(u, c); r["u1_ch"] = 0.0 if same else 100 * (u.mean() - c.mean()) / abs(u.mean()); r["u1_p"] = 1.0 if same else stats.ttest_rel(u, c)[1]
        for col, mar, sign in (("attr_inf", 0.03, +1), ("mia", 0.02, +1), ("link", 0.03, -1)):
            d = gm[col].values - gu[col].values; mean = d.mean(); se = d.std(ddof=1) / np.sqrt(len(d)); t = T95(len(d))
            r[col + "_ni"] = (mean + t * se <= mar) if sign > 0 else (mean - t * se >= -mar); r[col + "_better"] = (mean + t * se < 0) if sign > 0 else (mean - t * se > 0); r[col + "_diff"] = mean
        rows.append(r)
R = pd.DataFrame(rows); R["u1_better"] = (R.u1_p < 0.01) & (R.u1_ch > 0); R["u1_worse"] = (R.u1_p < 0.01) & (R.u1_ch < 0); R["priv_ni"] = R.attr_inf_ni & R.mia_ni & R.link_ni; R["success"] = R.u1_better & R.priv_ni
R["cond"] = R.group.map({"dev": "dev", "heldout_real": "real", "heldout_sim_cont": "sim", "heldout_sim_tied": "sim"}); R.to_csv("out/final_metrics_random_summary.csv", index=False)
print("RANDOM ROLES (2 draws per table); Ad-k and CP-Perm vs uniform at equal mean entropy; settings = tables x draws x 3 block shares\n")
print(f"{'group':20} {'method':6} {'n':>4} | {'utility better/worse':>20} | {'attr-inf NI':>11} {'MIA NI':>7} {'linkage NI':>10} | {'all 3 NI':>8} | {'success':>7} | {'privacy clearly better (>=2 of 3)':>34}")
for lab, mask in (("development", R.group == "dev"), ("held-out real", R.group == "heldout_real"), ("held-out simulated", R.group.str.startswith("heldout_sim")), ("ALL held-out", R.group.str.startswith("heldout"))):
    for meth in ("adk", "cp"):
        q = R[mask & (R.method == meth)]; pb = int(((q.attr_inf_better.astype(int) + q.mia_better.astype(int) + q.link_better.astype(int)) >= 2).sum())
        print(f"{lab:20} {meth:6} {len(q):4d} | {int(q.u1_better.sum()):9d}/{int(q.u1_worse.sum()):<10d} | {int(q.attr_inf_ni.sum()):11d} {int(q.mia_ni.sum()):7d} {int(q.link_ni.sum()):10d} | {int(q.priv_ni.sum()):8d} | {int(q.success.sum()):7d} | {pb:34d}")
q = R[(R.group.str.startswith("heldout")) & (R.method == "adk")]
print("\nAd-k, held-out, where utility is significantly better (the condition H1 targets): privacy non-inferior on all 3 in", int((q.u1_better & q.priv_ni).sum()), "of", int(q.u1_better.sum()), "settings")
for col in ("attr_inf", "mia", "link"): print(f"   mean paired difference vs uniform, {col}: {q[col + '_diff'].mean():+.3f}")
