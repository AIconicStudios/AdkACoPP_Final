import pandas as pd, numpy as np, json
from scipy import stats
M = pd.read_csv("out/dose_meta.csv"); meas = M.groupby("share").measured_share.mean().to_dict()
def u1_stats(D, methods):
    out = {}
    for (grp, ds, p), g in D.groupby(["group", "dataset", "p"]):
        gu = g[g.method == "uniform"].sort_values("seed")
        for m in methods:
            gm = g[g.method == m].sort_values("seed"); u, c = gu.u1.values, gm.u1.values; same = np.allclose(u, c)
            ch = 0.0 if same else 100 * (u.mean() - c.mean()) / abs(u.mean()); pv = 1.0 if same else stats.ttest_rel(u, c)[1]; out.setdefault((m, grp), []).append((ch, pv))
    return out
A = pd.read_csv("out/dose2_adk.csv"); C = pd.read_csv("out/dose2_cp.csv"); R1 = pd.read_csv("out/dose_metrics.csv")
sA = u1_stats(A, ["adk", "F0"]); sC = u1_stats(C, ["cp", "CPF70"]); s1 = u1_stats(R1, ["adk", "cp"])
lv = []
for share in (0, 10, 20, 30, 50):
    g = f"dose{share}"; row = dict(target=share, measured=float(meas[share / 100]))
    for key, S, m in (("tert", sA, "adk"), ("fin", sA, "F0"), ("cpo", sC, "cp"), ("cpd", sC, "CPF70")):
        v = np.array(S[(m, g)]); ch, p = v[:, 0], v[:, 1]; row[key] = dict(b=int(((p < .01) & (ch > 0)).sum()), w=int(((p < .01) & (ch < 0)).sum()), med=float(np.median(ch)), n=len(ch))
    lv.append(row)
rho = {}
for key, S, m in (("tert", sA, "adk"), ("fin", sA, "F0"), ("cpo", sC, "cp"), ("cpd", sC, "CPF70")):
    x = []; y = []
    for share in (0, 10, 20, 30, 50):
        for ch, p in S[(m, f"dose{share}")]: x.append(share / 100); y.append(ch)
    r, p = stats.spearmanr(x, y); rho[key] = dict(rho=float(r), p=float(p))
json.dump(dict(levels=lv, rho=rho), open("out/dose_final.json", "w"), indent=1)
for r in lv: print(r["target"], f"measured {r['measured']:.2f}", {k: (r[k]['b'], r[k]['w'], round(r[k]['med'], 1)) for k in ("tert", "fin", "cpo", "cpd")})
print(rho)
