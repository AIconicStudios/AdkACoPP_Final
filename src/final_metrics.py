import os
# PRE-SPECIFIED (fixed before running): methods uniform / Ad-k (tertile, offset 0.6, entropy-balanced) / CP-Perm at equal mean entropy.
# Primary utility U1 = pair-weighted rank-correlation error (weights |rho_s| of the original). Co-primary U2 = downstream R2 (train synthetic, test real).
# Privacy = attribute inference R2 (margin +0.03), membership AUC (+0.02), linkage error (-0.03), one-sided 95% bound on the paired difference.
# Roles by rule: sensitive attribute SA = most central column; QIs = the 3 columns most correlated with SA. Success = U1 significantly better (p<0.01) AND all 3 attack measures non-inferior.
import numpy as np, pandas as pd, sys, time, warnings
warnings.filterwarnings("ignore")
sys.argv = ["x", "none"]; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiments.py")).read().split('if __name__ == "__main__":')[0])
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
RF = dict(n_estimators=40, max_depth=12, min_samples_leaf=3, random_state=0, n_jobs=1)
def roles(X):
    C = np.abs(spearman_corr(X)); np.fill_diagonal(C, 0); sa = int(np.argmax(C.sum(1))); qi = [int(j) for j in np.argsort(-C[sa]) if j != sa][:3]; return sa, qi
def r2(t, p): return 1 - ((t - p) ** 2).sum() / max(((t - t.mean()) ** 2).sum(), 1e-12)
def mia(mem, non, syn):
    sc = StandardScaler().fit(np.vstack([mem, non])); nn = NearestNeighbors(n_neighbors=1).fit(sc.transform(syn)); dm = nn.kneighbors(sc.transform(mem))[0].ravel(); dn = nn.kneighbors(sc.transform(non))[0].ravel(); return roc_auc_score(np.r_[np.ones(len(dm)), np.zeros(len(dn))], -np.r_[dm, dn])
def linkage(mem, syn, qi, sa):
    sc = StandardScaler().fit(mem[:, qi]); nn = NearestNeighbors(n_neighbors=1).fit(sc.transform(syn[:, qi])); idx = nn.kneighbors(sc.transform(mem[:, qi]))[1].ravel(); return float(np.mean(np.abs(syn[idx, sa] - mem[:, sa])) / (mem[:, sa].std() + 1e-12))
def run_table(name, X, group, seeds, shares, rows, cm3_seeds=5):
    X = np.asarray(X, dtype=float); n, m = X.shape; sa, qi = roles(X); other = [j for j in range(m) if j != sa]; h = n // 2
    for p in shares:
        kb = max(3, int(round(p * h)))
        for s in seeds:
            perm = np.random.default_rng(s).permutation(n); mem, non = X[perm[:h]], X[perm[h:2 * h]]; Cx = spearman_corr(mem); W = np.abs(Cx).copy(); np.fill_diagonal(W, 0)
            A = generated_values(mem, np.random.default_rng(s)); ks = {"uniform": np.full(m, kb), "adk": alloc_balanced(mem, kb, 0.6, "adk"), "cp": alloc_cp_balanced(mem, kb, 0.6)}
            for meth, k in ks.items():
                syn = alg2(mem, k, np.random.default_rng([s, 7]), A); D = np.abs(Cx - spearman_corr(syn)); D = np.where(np.isnan(D), 0, D); np.fill_diagonal(D, 0)
                u1 = float((W * D).sum() / max(W.sum(), 1e-12)); allp = float(D.sum() / (m * m)); strong = float(D[W > 0.5].mean()) if (W > 0.5).any() else np.nan
                d = RF and RandomForestRegressor(**RF).fit(syn[:, other], syn[:, sa]); u2 = r2(non[:, sa], d.predict(non[:, other]))
                a = RandomForestRegressor(**RF).fit(syn[:, qi], syn[:, sa]); ai = r2(mem[:, sa], a.predict(mem[:, qi]))
                cm3 = metric_CM3(mem, syn) if s in seeds[:cm3_seeds] else np.nan
                rows.append((group, name, p, s, meth, u1, allp, strong, u2, ai, mia(mem, non, syn), linkage(mem, syn, qi, sa), cm3, float(np.mean(np.log2(k)) - np.log2(kb)), int(k.min()), kb))
COLS = ["group", "dataset", "p", "seed", "method", "u1", "allpairs", "strong", "u2", "attr_inf", "mia", "link", "cm3", "dH", "kmin", "kb"]
if __name__ == "__main__" and len(sys.argv) == 2:
    t0 = time.time(); Xs, _ = load_datasets(); rows = []; run_table("Auto MPG", Xs["Auto MPG"], "dev", list(range(18000, 18003)), [0.10], rows); print(f"timing: {time.time()-t0:.1f}s for 1 table x 1 share x 3 seeds x 3 methods (n={Xs['Auto MPG'].shape})")
