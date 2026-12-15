import os
import numpy as np, pandas as pd, sys, time, warnings
warnings.filterwarnings("ignore")
sys.argv = ["x", "none"]; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiments.py")).read().split('if __name__ == "__main__":')[0])
from spread_lib import *
Xs, cols = load_datasets(); HS = [0.95, 0.9, 0.85, 0.8, 0.7, 0.6]; GS = [0.03, 0.06, 0.1, 0.15, 0.25]; PS4 = [0.02, 0.05, 0.10, 0.25]; rows = []; t0 = time.time()
def cpe_rank(Cx, Y, m): D = np.abs(Cx - spearman_corr(Y)); return float(np.where(np.isnan(D), 0, D).sum() / (m * m))
for name, X in Xs.items():
    n, m = X.shape; Cx = spearman_corr(X); As = {s: generated_values(X, np.random.default_rng(s)) for s in SEEDS}
    for p in PS4:
        kb = max(3, int(round(p * n))); cfg = [("uniform", 0.0, np.full(m, kb))] + [("tier", h, alloc_tier_cons(X, kb, h)) for h in HS] + [("cont", g, alloc_cont_cons(X, kb, g)) for g in GS]
        for kind, par, ks in cfg:
            dH = float(np.mean(np.log2(ks)) - np.log2(kb))
            for s in SEEDS:
                rng = np.random.default_rng([s, int(np.sum(ks * np.arange(1, m + 1))) % 2**31]); rows.append((name, p, kb, kind, par, s, cpe_rank(Cx, alg2(X, ks, rng, As[s]), m), dH, int((ks != kb).sum())))
    print(name, f"{time.time()-t0:.0f}s", flush=True)
pd.DataFrame(rows, columns=["dataset", "p", "kb", "kind", "par", "seed", "cpe", "dH", "n_changed"]).to_csv(OUT + "spread_phase1.csv", index=False); print("SAVED", flush=True)
