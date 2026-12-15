import os
import numpy as np, pandas as pd, sys, time, json, warnings
warnings.filterwarnings("ignore")
sys.argv = ["x", "none"]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "balanced3.py")).read().split('which = open("which.txt")')[0]; exec(src)
Xs, cols = load_datasets(); R = {}
# 1. uniform trade-off curve and floor (k = n) on the rank error
curve = []
for name, X in Xs.items():
    n, m = X.shape; zx = rank_matrix(X); Cx = spearman_corr(X); off = ~np.eye(m, dtype=bool); ctx = (zx, Cx, [(np.abs(Cx) > t) & off for t in (0.3, 0.5)])
    As = {s: generated_values(X, np.random.default_rng(s)) for s in SEEDS}
    grid = sorted(set(int(round(v)) for v in np.geomspace(2, max(n // 2, 3), 12)) | {n})
    for k in grid:
        v = np.array([one3(X, np.full(m, k), s, As[s], ctx) for s in SEEDS]); curve.append(dict(dataset=name, n=n, k=k, share=k / n, cpe_rank=v[:, 0].mean(), sig05=np.nanmean(v[:, 2]), um=v[:, 3].mean()))
pd.DataFrame(curve).to_csv(OUT + "uniform_curve.csv", index=False); print("curve done", flush=True)
# 2. runtime: allocation + generation against uniform generation
import timeit
rt = []
for name, X in Xs.items():
    n, m = X.shape; kb = max(3, int(round(0.05 * n))); A = generated_values(X, np.random.default_rng(1)); rng = np.random.default_rng(2)
    t_gen = min(timeit.repeat(lambda: alg2(X, kb, rng, A), number=5, repeat=15)) / 5
    t_adk = min(timeit.repeat(lambda: alg2(X, alloc_balanced(X, kb, 0.6, "adk"), rng, A), number=5, repeat=15)) / 5
    t_cp = min(timeit.repeat(lambda: alg2(X, alloc_cp_balanced(X, kb, 0.6), rng, A), number=5, repeat=15)) / 5
    t_alloc = min(timeit.repeat(lambda: alloc_balanced(X, kb, 0.6, "adk"), number=5, repeat=15)) / 5
    rt.append(dict(dataset=name, n=n, m=m, uniform_ms=1000 * t_gen, adk_ms=1000 * t_adk, cp_ms=1000 * t_cp, alloc_ms=1000 * t_alloc, adk_overhead_pct=100 * (t_adk - t_gen) / t_gen, cp_overhead_pct=100 * (t_cp - t_gen) / t_gen))
pd.DataFrame(rt).to_csv(OUT + "runtime.csv", index=False); print("runtime done", flush=True)
# 3. allocation examples
ex = {}
for name in ("CASC (Census)", "Simulated financial"):
    X = Xs[name]; n, m = X.shape; kb = int(round(0.05 * n)); s = importance(X); t = tiers(s); a = alloc_balanced(X, kb, 0.6, "adk"); c = alloc_cp_balanced(X, kb, 0.6); C = np.abs(spearman_corr(X)); np.fill_diagonal(C, 0)
    ex[name] = dict(kb=kb, rows=[dict(attribute=cols[name][j], centrality=float(C[j].sum()), max_rho=float(C[j].max()), adk_k=int(a[j]), cp_k=int(c[j])) for j in np.argsort(-s)])
json.dump(ex, open(OUT + "allocation_examples.json", "w"), indent=1)
# 4. determinism: regenerate two datasets of the main run and compare with the stored file
stored = pd.read_csv(OUT + "rank_datasets.csv"); ok = {}
for name in ("Wine", "Simulated healthcare"):
    rows = []; run_bal3(name, Xs[name], PS, "real", rows)
    new = pd.DataFrame(rows, columns=["set", "dataset", "p", "kb", "method", "hi", "draw", "seed", "cpe_rank", "sig03", "sig05", "um", "H", "noise"]); old = stored[stored.dataset == name].reset_index(drop=True)
    ok[name] = dict(rows=len(new), max_abs_diff=float(np.nanmax(np.abs(new[["cpe_rank", "sig03", "sig05", "um", "H"]].values - old[["cpe_rank", "sig03", "sig05", "um", "H"]].values))))
json.dump(ok, open(OUT + "determinism.json", "w"), indent=1); print(ok)
