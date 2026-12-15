import os
import numpy as np, pandas as pd, sys, time, warnings
warnings.filterwarnings("ignore")
sys.argv = ["x", "none"]; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "balanced3.py")).read().split('which = open("which.txt")')[0])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from model_lib2 import *; C1, C2 = [float(v) for v in np.load("out/model_coefs2.npy")]
FRESH = list(range(5000, 5030)); rows = []; t0 = time.time(); Xs, cols = load_datasets()
for name, X in Xs.items():
    n, m = X.shape; zx = rank_matrix(X); Cx = spearman_corr(X); off = ~np.eye(m, dtype=bool); ctx = (zx, Cx, [(np.abs(Cx) > t) & off for t in (0.3, 0.5)]); As = {s: generated_values(X, np.random.default_rng(s)) for s in FRESH}
    for p in PS:
        kb = max(3, int(round(p * n))); km, pg = alloc_model2(X, kb, C1, C2)
        cfg = [("uniform", np.full(m, kb), 0), ("model", km, 0), ("reverse", alloc_model2(X, kb, C1, C2, "reverse")[0], 0)] + [("random", alloc_model2(X, kb, C1, C2, "random", np.random.default_rng(800 + r))[0], r) for r in range(8)]
        for meth, ks, d in cfg:
            H = float(np.mean(np.log2(ks)))
            for s in FRESH: r = one3(X, ks, s, As[s], ctx); rows.append((name, p, kb, meth, d, s, *r, H, int(ks.min()), int(ks.max()), pg))
    print(name, f"{time.time()-t0:.0f}s", flush=True)
pd.DataFrame(rows, columns=["dataset", "p", "kb", "method", "draw", "seed", "cpe", "sig03", "sig05", "um", "H", "kmin", "kmax", "pred_gain"]).to_csv(OUT + "model_alloc2.csv", index=False); print("SAVED", flush=True)
