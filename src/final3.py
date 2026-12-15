import os
import numpy as np, pandas as pd, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from final2 import *
def alloc_cpfinal(X, kb, floor=0.0, tau=0.5, iters=1200, seed=0):
    """CP-Perm, final form: block sizes that minimise the expected rank-correlation error summed over the strong pairs (|rho_s| > tau) under the
    permutation error model, at mean entropy >= the uniform baseline's, only for columns the model covers, with a floor of floor*kb."""
    n, m = X.shape; R = spearman_corr(X); S = (np.abs(R) > tau) & ~np.eye(m, dtype=bool); mf = np.array([np.unique(X[:, j], return_counts=True)[1].max() for j in range(m)]); free = np.where(mf <= kb / 2)[0]; k = np.full(m, int(kb))
    if len(free) < 2 or not S.any(): return k
    low = max(2, int(np.ceil(floor * kb))); hi = max(3, n // 2); target = m * np.log2(kb) - 1e-12; r = np.random.default_rng(seed)
    def f(kv): e, _ = pair_err(keff2(kv, n), R, n); return float(e[S].sum())
    cur = f(k)
    for _ in range(iters):
        a, b = r.choice(free, 2, replace=False); ka = int(np.clip(round(k[a] * r.choice([0.8, 0.9, 1.1, 1.25])), low, hi))
        if ka == k[a]: continue
        kn = k.copy(); kn[a] = ka; need = target - (np.sum(np.log2(kn)) - np.log2(kn[b])); kb_new = max(low, int(np.ceil(2 ** need - 1e-9)) if need > 1 else 2)
        if kb_new > hi: continue
        kn[b] = kb_new
        if np.sum(np.log2(kn)) < target: continue
        c = f(kn)
        if c < cur - 1e-12: k, cur = kn, c
    return k
def run_table3(name, X, group, seeds, shares, rows, floors, downstream=False, cm3_seeds=0):
    X = np.asarray(X, float); n, m = X.shape; h = n // 2
    for p in shares:
        kb = max(3, int(round(p * h)))
        for si, s in enumerate(seeds):
            rr = np.random.default_rng([s, 99]); sa = int(rr.integers(m)); other = [j for j in range(m) if j != sa]; qi = [int(j) for j in rr.choice(other, 3, replace=False)]
            perm = np.random.default_rng(s).permutation(n); mem, non = X[perm[:h]], X[perm[h:2 * h]]; Cx = spearman_corr(mem); W = np.abs(Cx).copy(); np.fill_diagonal(W, 0); A = generated_values(mem, np.random.default_rng(s))
            ks = {"uniform": np.full(m, kb), "cp": alloc_cp_balanced(mem, kb, 0.6)}
            for fl in floors: ks[f"CPF{int(fl*100)}"] = alloc_cpfinal(mem, kb, fl)
            for meth, k in ks.items():
                syn = alg2(mem, k, np.random.default_rng([s, 7]), A); D = np.abs(Cx - spearman_corr(syn)); D = np.where(np.isnan(D), 0, D); np.fill_diagonal(D, 0)
                u1 = float((W * D).sum() / max(W.sum(), 1e-12)); allp = float(D.sum() / (m * m)); strong = float(D[W > 0.5].mean()) if (W > 0.5).any() else np.nan
                u2 = r2(non[:, sa], RandomForestRegressor(**RFp).fit(syn[:, other], syn[:, sa]).predict(non[:, other])) if downstream else np.nan
                ai = r2(mem[:, sa], RandomForestRegressor(**RFp).fit(syn[:, qi], syn[:, sa]).predict(mem[:, qi])); cm3 = metric_CM3(mem, syn) if si < cm3_seeds else np.nan
                rows.append((group, name, p, s, meth, u1, allp, strong, u2, ai, mia(mem, non, syn), linkage(mem, syn, qi, sa), cm3, float(np.mean(np.log2(k)) - np.log2(kb)), int(k.min()), kb))
