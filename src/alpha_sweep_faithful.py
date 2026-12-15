import os
import numpy as np, pandas as pd, sys, time, warnings
warnings.filterwarnings("ignore")
sys.argv = ["x", "none"]; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "balanced3.py")).read().split('which = open("which.txt")')[0])
from scipy import stats
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]; rows = []; t0 = time.time(); Xs, cols = load_datasets()
for name, X in Xs.items():
    n, m = X.shape; zx = rank_matrix(X); Cx = spearman_corr(X); off = ~np.eye(m, dtype=bool); ctx = (zx, Cx, [(np.abs(Cx) > t) & off for t in (0.3, 0.5)]); As = {s: generated_values(X, np.random.default_rng(s)) for s in SEEDS}
    for p in PS:
        kb = max(3, int(round(p * n))); cfg = [("uniform", -1.0, np.full(m, kb))] + [("adk", a, alloc_balanced(X, kb, 0.6, "adk", alpha=a)) for a in ALPHAS]
        for meth, a, ks in cfg:
            for s in SEEDS: r = one3(X, ks, s, As[s], ctx); rows.append((name, p, meth, a, s, r[0], r[2], len(set(map(tuple, [ks])))))
    print(name, f"{time.time()-t0:.0f}s", flush=True)
D = pd.DataFrame(rows, columns=["dataset", "p", "method", "alpha", "seed", "cpe", "sig05", "x"]); D.to_csv(OUT + "alpha_sweep_faithful.csv", index=False)
for metric, lab in (("cpe", "PRIMARY all-pairs rank error"), ("sig05", "strong-pair error")):
    print(f"\n{lab}: tertile Ad-k vs uniform, 36 settings, by alpha")
    for a in ALPHAS:
        res = []
        for (ds, p), g in D.groupby(["dataset", "p"]):
            b = g[g.method == "uniform"].sort_values("seed")[metric].values; c = g[(g.method == "adk") & (g.alpha == a)].sort_values("seed")[metric].values
            if np.isnan(b).any(): continue
            same = np.allclose(b, c); pv = 1.0 if same else stats.ttest_rel(b, c)[1]; res.append((100 * (b.mean() - c.mean()) / b.mean() if not same else 0.0, pv))
        R = pd.DataFrame(res, columns=["ch", "pv"]); s = R.pv < 0.01
        print(f"  alpha={a:<4}: better {int(((R.ch>0)&s).sum()):2d}, worse {int(((R.ch<0)&s).sum()):2d}, not different {int((~s).sum()):2d}; median change {R.ch.median():+6.1f}%")
