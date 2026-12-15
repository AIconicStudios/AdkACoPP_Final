import os
import numpy as np, pandas as pd, sys, time, warnings
warnings.filterwarnings("ignore")
sys.argv = ["x", "none"]; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "balanced3.py")).read().split('which = open("which.txt")')[0])
HIS = [0.6]
def run_orig(name, X, rows):
    n, m = X.shape; zx = rank_matrix(X); Cx = spearman_corr(X); off = ~np.eye(m, dtype=bool); ctx = (zx, Cx, [(np.abs(Cx) > t) & off for t in (0.3, 0.5)]); noise = float((np.where(off, np.abs(Cx), 0).max(1) < 0.3).mean())
    for p in PS:
        kb = max(3, int(round(p * n))); cfgs = [("uniform", 0.0, 0, np.full(m, kb)), ("adk", 0.6, 0, alloc_balanced(X, kb, 0.6, "adk")), ("reverse", 0.6, 0, alloc_balanced(X, kb, 0.6, "reverse")), ("cp", 0.6, 0, alloc_cp_balanced(X, kb, 0.6))]
        cfgs += [("random", 0.6, r, alloc_balanced(X, kb, 0.6, "random", np.random.default_rng(900 + r))) for r in range(8)]
        for meth, hi, d, ks in cfgs:
            H = float(np.mean(np.log2(np.minimum(ks, n))))
            for s in SEEDS: r = one3(X, ks, s, None, ctx); rows.append(("real", name, p, kb, meth, hi, d, s, *r, H, noise))
Xs, cols = load_datasets(); rows = []; t0 = time.time()
for name, X in Xs.items(): run_orig(name, X, rows); print(name, f"{time.time()-t0:.0f}s", flush=True)
pd.DataFrame(rows, columns=["set", "dataset", "p", "kb", "method", "hi", "draw", "seed", "cpe_rank", "sig03", "sig05", "um", "H", "noise"]).to_csv(OUT + "rank_datasets_original.csv", index=False); print("SAVED", flush=True)
