import pandas as pd, numpy as np
from scipy import stats
D = pd.read_csv("out/dose_metrics.csv"); M = pd.read_csv("out/dose_meta.csv")
print("measured share of dependence-free columns by target share:", M.groupby("share").measured_share.mean().round(2).to_dict(), "\n")
rows = []
for (grp, ds, p), g in D.groupby(["group", "dataset", "p"]):
    gu = g[g.method == "uniform"].sort_values("seed")
    for meth in ("adk", "cp"):
        gm = g[g.method == meth].sort_values("seed"); r = dict(group=grp, dataset=ds, p=p, method=meth)
        for col, key in (("u1", "u1"), ("strong", "strong"), ("allpairs", "allp")):
            u, c = gu[col].values, gm[col].values; ok = ~(np.isnan(u) | np.isnan(c)); u, c = u[ok], c[ok]; same = len(u) < 3 or np.allclose(u, c)
            r[key + "_ch"] = 0.0 if same else 100 * (u.mean() - c.mean()) / abs(u.mean()); r[key + "_p"] = 1.0 if same else stats.ttest_rel(u, c)[1]
        rows.append(r)
R = pd.DataFrame(rows)
for key in ("u1", "strong", "allp"): R[key + "_b"] = (R[key + "_p"] < 0.01) & (R[key + "_ch"] > 0); R[key + "_w"] = (R[key + "_p"] < 0.01) & (R[key + "_ch"] < 0)
print("Ad-k vs uniform at equal mean entropy, by share of independent columns (8 tables x 3 block shares = 24 settings per row)")
print(f"{'share':>6} | PRIMARY weighted error better/worse, median | strong-pair better/worse, median | all-pairs better/worse, median")
for grp in ["dose0", "dose10", "dose20", "dose30", "dose50"]:
    q = R[(R.group == grp) & (R.method == "adk")]
    print(f"{grp[4:]+'%':>6} | {int(q.u1_b.sum()):2d}/{int(q.u1_w.sum()):<2d} {q.u1_ch.median():+7.1f}%                        | {int(q.strong_b.sum()):2d}/{int(q.strong_w.sum()):<2d} {q.strong_ch.median():+7.1f}%                | {int(q.allp_b.sum()):2d}/{int(q.allp_w.sum()):<2d} {q.allp_ch.median():+7.1f}%")
print("\nCP-Perm, primary weighted error:")
for grp in ["dose0", "dose10", "dose20", "dose30", "dose50"]:
    q = R[(R.group == grp) & (R.method == "cp")]; print(f"  {grp[4:]+'%':>5}: better {int(q.u1_b.sum())}, worse {int(q.u1_w.sum())}, median {q.u1_ch.median():+.1f}%")
q = R[R.method == "adk"].copy(); q["share"] = q.group.str.replace("dose", "").astype(int) / 100; rho, p = stats.spearmanr(q.share, q.u1_ch); print(f"\nSpearman(share, Ad-k utility change) over all 120 settings: rho = {rho:+.2f}, p = {p:.1e}")
R.to_csv("out/dose_summary.csv", index=False)
