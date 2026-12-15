import os
import numpy as np, pandas as pd, sys, time, warnings
warnings.filterwarnings("ignore")
sys.argv = ["x", "none"]; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "balanced3.py")).read().split('which = open("which.txt")')[0])
from derived_lib import *
FRESH = list(range(3000, 3030)); BETAS = [0.25, 0.5, 0.75, 1.0]; rows = []; t0 = time.time(); Xs, cols = load_datasets()
for name, X in Xs.items():
    n, m = X.shape; zx = rank_matrix(X); Cx = spearman_corr(X); off = ~np.eye(m, dtype=bool); ctx = (zx, Cx, [(np.abs(Cx) > t) & off for t in (0.3, 0.5)])
    As = {s: generated_values(X, np.random.default_rng(s)) for s in FRESH}
    for p in PS:
        kb = max(3, int(round(p * n))); cfg = [("uniform", 0.0, 0, np.full(m, kb))] + [("derived", b, 0, alloc_derived(X, kb, b)) for b in BETAS] + [("reverse", 0.5, 0, alloc_derived(X, kb, 0.5, "reverse"))] + [("random", 0.5, r, alloc_derived(X, kb, 0.5, "random", np.random.default_rng(700 + r))) for r in range(8)]
        for meth, par, d, ks in cfg:
            H = float(np.mean(np.log2(ks)))
            for s in FRESH: r = one3(X, ks, s, As[s], ctx); rows.append((name, p, kb, meth, par, d, s, *r, H, int(ks.min()), int(ks.max())))
    print(name, f"{time.time()-t0:.0f}s", flush=True)
pd.DataFrame(rows, columns=["dataset", "p", "kb", "method", "par", "draw", "seed", "cpe", "sig03", "sig05", "um", "H", "kmin", "kmax"]).to_csv(OUT + "derived.csv", index=False); print("SAVED", flush=True)
