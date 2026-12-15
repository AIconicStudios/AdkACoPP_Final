import os
import numpy as np, pandas as pd, sys, time, warnings
warnings.filterwarnings("ignore")
sys.argv = ["x", "none"]; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiments.py")).read().split('if __name__ == "__main__":')[0])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.stats import norm
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from model_lib2 import keff2
C1, C2 = [float(v) for v in np.load("out/model_coefs2.npy")]
RFp = dict(n_estimators=30, max_depth=10, min_samples_leaf=3, random_state=0, n_jobs=1)
def pair_err(K2, R, n):
    S = K2[:, None] + K2[None, :]; r = np.abs(R); np.fill_diagonal(r, 0); mu = C1 * r * S / n**2; sig = C2 * np.sqrt(S) * np.sqrt(np.maximum(1 - r**2, 0.05)) / n**1.5
    z = mu / sig; e = sig * np.sqrt(2 / np.pi) * np.exp(-z**2 / 2) + mu * (1 - 2 * norm.cdf(-z)); np.fill_diagonal(e, 0); return e, r
def alloc_final(X, kb, floor=0.0, iters=1200, seed=0):
    """Ad-k, final form: attribute-specific block sizes that minimise the pair-weighted expected rank-correlation error (the primary metric)
    under the permutation error model, at mean entropy >= the uniform baseline's, only for columns the model covers (longest run of identical
    values < kb/2), and with a floor: no block below floor*kb."""
    n, m = X.shape; R = spearman_corr(X); mf = np.array([np.unique(X[:, j], return_counts=True)[1].max() for j in range(m)]); free = np.where(mf <= kb / 2)[0]; k = np.full(m, int(kb))
    if len(free) < 2: return k
    low = max(2, int(np.ceil(floor * kb))); hi = max(3, n // 2); target = m * np.log2(kb) - 1e-12; r = np.random.default_rng(seed)
    def f(kv): e, w = pair_err(keff2(kv, n), R, n); return float((w * e).sum())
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
def r2(t, p): return 1 - ((t - p) ** 2).sum() / max(((t - t.mean()) ** 2).sum(), 1e-12)
def mia(mem, non, syn):
    sc = StandardScaler().fit(np.vstack([mem, non])); nn = NearestNeighbors(n_neighbors=1).fit(sc.transform(syn)); dm = nn.kneighbors(sc.transform(mem))[0].ravel(); dn = nn.kneighbors(sc.transform(non))[0].ravel(); return roc_auc_score(np.r_[np.ones(len(dm)), np.zeros(len(dn))], -np.r_[dm, dn])
def linkage(mem, syn, qi, sa):
    sc = StandardScaler().fit(mem[:, qi]); nn = NearestNeighbors(n_neighbors=1).fit(sc.transform(syn[:, qi])); idx = nn.kneighbors(sc.transform(mem[:, qi]))[1].ravel(); return float(np.mean(np.abs(syn[idx, sa] - mem[:, sa])) / (mem[:, sa].std() + 1e-12))
COLS2 = ["group", "dataset", "p", "seed", "method", "u1", "allpairs", "strong", "u2", "attr_inf", "mia", "link", "cm3", "dH", "kmin", "kb"]
def run_table2(name, X, group, seeds, shares, rows, floors, downstream=False, cm3_seeds=0):
    X = np.asarray(X, float); n, m = X.shape; h = n // 2
    for p in shares:
        kb = max(3, int(round(p * h)))
        for si, s in enumerate(seeds):
            rr = np.random.default_rng([s, 99]); sa = int(rr.integers(m)); other = [j for j in range(m) if j != sa]; qi = [int(j) for j in rr.choice(other, 3, replace=False)]   # random roles, shared by all methods within a seed
            perm = np.random.default_rng(s).permutation(n); mem, non = X[perm[:h]], X[perm[h:2 * h]]; Cx = spearman_corr(mem); W = np.abs(Cx).copy(); np.fill_diagonal(W, 0); A = generated_values(mem, np.random.default_rng(s))
            ks = {"uniform": np.full(m, kb), "adk": alloc_balanced(mem, kb, 0.6, "adk")}
            for fl in floors: ks[f"F{int(fl*100)}"] = alloc_final(mem, kb, fl)
            for meth, k in ks.items():
                syn = alg2(mem, k, np.random.default_rng([s, 7]), A); D = np.abs(Cx - spearman_corr(syn)); D = np.where(np.isnan(D), 0, D); np.fill_diagonal(D, 0)
                u1 = float((W * D).sum() / max(W.sum(), 1e-12)); allp = float(D.sum() / (m * m)); strong = float(D[W > 0.5].mean()) if (W > 0.5).any() else np.nan
                u2 = r2(non[:, sa], RandomForestRegressor(**RFp).fit(syn[:, other], syn[:, sa]).predict(non[:, other])) if downstream else np.nan
                ai = r2(mem[:, sa], RandomForestRegressor(**RFp).fit(syn[:, qi], syn[:, sa]).predict(mem[:, qi])); cm3 = metric_CM3(mem, syn) if si < cm3_seeds else np.nan
                rows.append((group, name, p, s, meth, u1, allp, strong, u2, ai, mia(mem, non, syn), linkage(mem, syn, qi, sa), cm3, float(np.mean(np.log2(k)) - np.log2(kb)), int(k.min()), kb))
def sim_table(rg, i):
    m = int(rg.choice([6, 8, 12, 16])); n = int(rg.choice([800, 1500])); f = int(rg.integers(1, 4)); L = rg.normal(0, 1, (m, f)) * rg.choice([0.2, 0.5, 0.8], size=(m, 1)); L[rg.random(m) < 0.3] *= 0.1
    Fm = rg.standard_normal((n, f)); E = rg.standard_normal((n, m)); Z = Fm @ L.T + E * np.sqrt(np.maximum(1 - (L**2).sum(1), 0.15)); X = np.where(np.arange(m) % 2 == 0, np.exp(0.5 * Z), Z); tied = i % 2 == 1
    if tied:
        for j in np.where(rg.random(m) < 0.4)[0]: lv = int(rg.integers(2, 12)); X[:, j] = np.digitize(X[:, j], np.quantile(X[:, j], np.linspace(0, 1, lv + 1)[1:-1]))
    return X, tied
if __name__ == "__main__" and len(sys.argv) == 2:
    t0 = time.time(); Xs, _ = load_datasets(); rows = []; run_table2("Auto MPG", Xs["Auto MPG"], "dev", [22000, 22001], [0.10], rows, [0.0, 0.7, 0.85]); print(f"timing: {time.time()-t0:.1f}s for 1 small table x 1 share x 2 seeds x 5 methods")
