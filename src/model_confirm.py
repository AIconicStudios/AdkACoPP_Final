import os
import numpy as np, pandas as pd, sys, time, warnings
warnings.filterwarnings("ignore")
sys.argv = ["x", "none"]; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "balanced3.py")).read().split('which = open("which.txt")')[0])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from model_lib2 import *; C1, C2 = [float(v) for v in np.load("out/model_coefs2.npy")]
from scipy import stats
SEEDS_T = list(range(6000, 6020)); rows = []; t0 = time.time(); rg = np.random.default_rng(12345)
def make_table(i):
    m = int(rg.choice([8, 12, 16])); n = int(rg.choice([800, 1500])); f = int(rg.integers(1, 4)); L = rg.normal(0, 1, (m, f)) * rg.choice([0.2, 0.5, 0.8], size=(m, 1)); L[rg.random(m) < 0.3] *= 0.1   # some near-independent columns
    F = rg.standard_normal((n, f)); E = rg.standard_normal((n, m)); Z = F @ L.T + E * np.sqrt(np.maximum(1 - (L**2).sum(1), 0.15)); Z = np.where(np.arange(m) % 2 == 0, np.exp(0.5 * Z), Z); return Z
for i in range(30):
    X = make_table(i); n, m = X.shape; zx = rank_matrix(X); Cx = spearman_corr(X); off = ~np.eye(m, dtype=bool); ctx = (zx, Cx, [(np.abs(Cx) > t) & off for t in (0.3, 0.5)]); As = {s: generated_values(X, np.random.default_rng(s)) for s in SEEDS_T}
    for p in (0.05, 0.10, 0.25):
        kb = max(3, int(round(p * n))); km, pg = alloc_model2(X, kb, C1, C2)
        for meth, ks in (("uniform", np.full(m, kb)), ("model", km)):
            for s in SEEDS_T: r = one3(X, ks, s, As[s], ctx); rows.append((i, n, m, p, kb, meth, s, r[0], r[2], float(np.mean(np.log2(ks))), pg))
    if i % 5 == 4: print(i + 1, "tables", f"{time.time()-t0:.0f}s", flush=True)
D = pd.DataFrame(rows, columns=["table", "n", "m", "p", "kb", "method", "seed", "cpe", "sig05", "H", "pred"]); D.to_csv(OUT + "model_confirm.csv", index=False)
for metric, lab in (("cpe", "PRIMARY: all-pairs rank error"), ("sig05", "strong-pair error")):
    res = []
    for (t, p), g in D.groupby(["table", "p"]):
        b = g[g.method == "uniform"].sort_values("seed")[metric].values; c = g[g.method == "model"].sort_values("seed")[metric].values
        if np.isnan(b).any() or np.isnan(c).any(): continue
        same = np.allclose(b, c); pv = 1.0 if same else stats.ttest_rel(b, c)[1]; res.append((100 * (b.mean() - c.mean()) / b.mean() if not same else 0.0, pv, same, g.pred.iloc[0]))
    R = pd.DataFrame(res, columns=["change", "pv", "same", "pred"]); s = R.pv < 0.01
    print(f"{lab}: {len(R)} settings (30 new tables x 3 block shares): better {int(((R.change>0)&s).sum())}, worse {int(((R.change<0)&s).sum())}, not different {int((~s).sum())} (identical to uniform in {int(R.same.sum())}); median over settings where it changed: {R[~R.same].change.median():+.1f}%; predicted-vs-measured corr {np.corrcoef(R.pred, R.change)[0,1]:+.2f}")
