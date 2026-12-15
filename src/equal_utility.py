import os
# PRE-SPECIFIED: scale Ad-k's block sizes by c in {1.0,1.1,1.25,1.5,1.75,2.0}; take the largest c whose mean weighted rank error is <= uniform's.
# Privacy gain at equal utility = mean log2 k (Ad-k scaled) - log2 kb  (the base paper's entropy bound). Reported per setting.
import numpy as np, pandas as pd, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from final_metrics import *
CS = [1.0, 1.1, 1.25, 1.5, 1.75, 2.0]
def u1_of(mem, ks, A, s):
    Cx = spearman_corr(mem); W = np.abs(Cx).copy(); np.fill_diagonal(W, 0); syn = alg2(mem, ks, np.random.default_rng([s, 7]), A); D = np.abs(Cx - spearman_corr(syn)); D = np.where(np.isnan(D), 0, D); np.fill_diagonal(D, 0); return float((W * D).sum() / max(W.sum(), 1e-12))
def run(name, X, group, seeds, rows):
    X = np.asarray(X, float); n, m = X.shape; h = n // 2
    for p in (0.05, 0.10, 0.25):
        kb = max(3, int(round(p * h))); res = {c: [] for c in CS}; ub = []; Hs = {c: [] for c in CS}
        for s in seeds:
            perm = np.random.default_rng(s).permutation(n); mem = X[perm[:h]]; A = generated_values(mem, np.random.default_rng(s)); ub.append(u1_of(mem, np.full(m, kb), A, s)); k0 = alloc_balanced(mem, kb, 0.6, "adk")
            for c in CS: ks = np.clip(np.round(k0 * c).astype(int), 2, max(3, h // 2)); res[c].append(u1_of(mem, ks, A, s)); Hs[c].append(float(np.mean(np.log2(ks)) - np.log2(kb)))
        best = max([c for c in CS if np.mean(res[c]) <= np.mean(ub)] or [None], key=lambda c: -1 if c is None else c); gain = np.nan if best is None else float(np.mean(Hs[best]))
        rows.append((group, name, p, best if best is not None else np.nan, gain, float(np.mean(Hs[1.0])), float(np.mean(res[1.0])), float(np.mean(ub))))
if __name__ == "__main__":
    t0 = time.time(); Xs, _ = load_datasets(); rows = []
    for name, X in Xs.items(): run(name, X, "dev", list(range(18000, 18012)), rows)
    rg = np.random.default_rng(20261112)
    for i in range(20):
        m = int(rg.choice([6, 8, 12, 16])); n = int(rg.choice([800, 1500])); f = int(rg.integers(1, 4)); L = rg.normal(0, 1, (m, f)) * rg.choice([0.2, 0.5, 0.8], size=(m, 1)); L[rg.random(m) < 0.3] *= 0.1
        Fm = rg.standard_normal((n, f)); E = rg.standard_normal((n, m)); Z = Fm @ L.T + E * np.sqrt(np.maximum(1 - (L**2).sum(1), 0.15)); X = np.where(np.arange(m) % 2 == 0, np.exp(0.5 * Z), Z); tied = i % 2 == 1
        if tied:
            for j in np.where(rg.random(m) < 0.4)[0]: lv = int(rg.integers(2, 12)); X[:, j] = np.digitize(X[:, j], np.quantile(X[:, j], np.linspace(0, 1, lv + 1)[1:-1]))
        run(f"sim{'T' if tied else 'C'}{i}", X, "heldout_sim", list(range(20000, 20012)), rows)
    pd.DataFrame(rows, columns=["group", "dataset", "p", "best_scale", "entropy_gain_bits", "entropy_gain_at_scale1", "u1_adk", "u1_uniform"]).to_csv("out/equal_utility.csv", index=False); print("SAVED", f"{time.time()-t0:.0f}s", flush=True)
