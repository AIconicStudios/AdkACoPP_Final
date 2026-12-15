import os
import numpy as np, pandas as pd, sys, time, json, warnings
warnings.filterwarnings("ignore")
sys.argv = ["x", "none"]; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiments.py")).read().split('if __name__ == "__main__":')[0])
PS = [0.02, 0.05, 0.10, 0.25]; HIS = [0.6, 0.75]
def one3(X, ks, seed, A, ctx):
    zx, Cx, masks = ctx; rng = np.random.default_rng([seed, int(np.sum(np.asarray(ks) * np.arange(1, len(ks) + 1))) % 2**31])
    Y = alg2(X, ks, rng, A); Cy = spearman_corr(Y); m = X.shape[1]; D = np.abs(Cx - Cy); D = np.where(np.isnan(D), 0, D)
    out = [D.sum() / (m * m)] + [D[mk].mean() if mk.any() else np.nan for mk in masks]; return out + [metric_UM_fast(zx, Y)]
def run_bal3(name, X, ps, tag, rows):
    n, m = X.shape; zx = rank_matrix(X); Cx = spearman_corr(X); off = ~np.eye(m, dtype=bool); masks = [(np.abs(Cx) > t) & off for t in (0.3, 0.5)]
    ctx = (zx, Cx, masks); As = {s: generated_values(X, np.random.default_rng(s)) for s in SEEDS}; noise = float((np.where(off, np.abs(Cx), 0).max(1) < 0.3).mean())
    for p in ps:
        kb = max(3, int(round(p * n))); cfgs = [("uniform", 0.0, 0, np.full(m, kb))]
        for hi in HIS:
            cfgs.append(("adk", hi, 0, alloc_balanced(X, kb, hi, "adk"))); cfgs.append(("reverse", hi, 0, alloc_balanced(X, kb, hi, "reverse"))); cfgs.append(("cp", hi, 0, alloc_cp_balanced(X, kb, hi)))
            cfgs += [("random", hi, r, alloc_balanced(X, kb, hi, "random", np.random.default_rng(900 + r))) for r in range(8)]
        for meth, hi, d, ks in cfgs:
            H = float(np.mean(np.log2(np.minimum(ks, n))))
            for s in SEEDS:
                r = one3(X, ks, s, As[s], ctx); rows.append((tag, name, p, kb, meth, hi, d, s, *r, H, noise))
which = open("which.txt").read().strip(); t0 = time.time(); rows = []
if which == "datasets":
    Xs, cols = load_datasets()
    for name, X in Xs.items(): run_bal3(name, X, PS, "real", rows); print(name, f"{time.time()-t0:.0f}s", flush=True)
else:
    for c in (2, 3, 4, 6, 8, 10, 12): run_bal3(f"cluster c={c}", sim_cluster(c), [0.05, 0.10, 0.25], "sim", rows)
    for rho in (0.3, 0.6): run_bal3(f"equicorrelated rho={rho}", sim_equi(rho), [0.05, 0.10, 0.25], "sim", rows)
pd.DataFrame(rows, columns=["set", "dataset", "p", "kb", "method", "hi", "draw", "seed", "cpe_rank", "sig03", "sig05", "um", "H", "noise"]).to_csv(OUT + f"rank_{which}.csv", index=False); print("SAVED", f"{time.time()-t0:.0f}s", flush=True)
