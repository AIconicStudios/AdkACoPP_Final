import os
import numpy as np, pandas as pd, sys, time, warnings
warnings.filterwarnings("ignore")
sys.argv = ["x", "none"]; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiments.py")).read().split('if __name__ == "__main__":')[0])
from spread_lib import *
from scipy import stats
HS = [0.95, 0.9, 0.85, 0.8, 0.7, 0.6]; GS = [0.03, 0.06, 0.1]
def cpe_rank(Cx, Y, m): D = np.abs(Cx - spearman_corr(Y)); return float(np.where(np.isnan(D), 0, D).sum() / (m * m))
def run_setting(X, kb, pilot, test):
    n, m = X.shape; Cx = spearman_corr(X); ku = np.full(m, kb)
    cands = [("tier", h, alloc_tier_cons(X, kb, h)) for h in HS]   # tertile rule only: only the offset size is swept
    def gen(ks, seeds, As): return np.array([cpe_rank(Cx, alg2(X, ks, np.random.default_rng([s, int(np.sum(ks * np.arange(1, m + 1))) % 2**31]), As[s]), m) for s in seeds])
    Ap = {s: generated_values(X, np.random.default_rng(s)) for s in pilot}; ub = gen(ku, pilot, Ap); best = None
    for kind, par, ks in cands:
        if np.array_equal(ks, ku): continue
        c = gen(ks, pilot, Ap); gain = ub.mean() - c.mean()
        if gain > 0.01 * ub.mean() and stats.ttest_rel(ub, c, alternative="greater")[1] < 0.05 and (best is None or c.mean() < best[2]): best = (kind, par, c.mean(), ks)
    if best is None: return None
    At = {s: generated_values(X, np.random.default_rng(s)) for s in test}; tb = gen(ku, test, At); tc = gen(best[3], test, At)
    return 100 * (tb.mean() - tc.mean()) / tb.mean(), float(stats.ttest_rel(tb, tc)[1]), f"{best[0]} {best[1]}"
def summarise(R, label):
    n = len(R); chosen = [r for r in R if r is not None]; ch = np.array([r[0] for r in chosen]); pv = np.array([r[1] for r in chosen]); s = pv < 0.01
    allch = np.array([0.0 if r is None else r[0] for r in R])
    print(f"{label}: {n} settings | pilot kept uniform in {n-len(chosen)} | adaptive chosen in {len(chosen)}: significantly better {int(((ch>0)&s).sum())}, significantly worse {int(((ch<0)&s).sum())}, not different {int((~s).sum())}")
    if len(chosen): print(f"      among chosen: median change {np.median(ch):+.1f}%, worst {ch.min():+.1f}%, best {ch.max():+.1f}%; changes below -2%: {int((ch < -2).sum())}; mean change over ALL {n} settings (ties count as 0): {allch.mean():+.2f}%")
if __name__ == "__main__":
    t0 = time.time(); Xs, _ = load_datasets(); R1 = []
    for name, X in Xs.items():
        for p in (0.02, 0.05, 0.10, 0.25): R1.append(run_setting(X, max(3, int(round(p * X.shape[0]))), list(range(11000, 11015)), list(range(11100, 11130))))
        print(name, f"{time.time()-t0:.0f}s", flush=True)
    summarise(R1, "A) nine datasets, tertile-only, new pilot seeds 11000-11014, test seeds 11100-11129")
    rg = np.random.default_rng(2024); R2 = []
    for i in range(30):
        m = int(rg.choice([8, 12, 16])); n = int(rg.choice([800, 1500])); f = int(rg.integers(1, 4)); L = rg.normal(0, 1, (m, f)) * rg.choice([0.2, 0.5, 0.8], size=(m, 1)); L[rg.random(m) < 0.3] *= 0.1
        F = rg.standard_normal((n, f)); E = rg.standard_normal((n, m)); Z = F @ L.T + E * np.sqrt(np.maximum(1 - (L**2).sum(1), 0.15)); X = np.where(np.arange(m) % 2 == 0, np.exp(0.5 * Z), Z)
        for p in (0.05, 0.10, 0.25): R2.append(run_setting(X, max(3, int(round(p * n))), list(range(12000, 12015)), list(range(12100, 12130))))
        if i % 10 == 9: print("tables", i + 1, f"{time.time()-t0:.0f}s", flush=True)
    summarise(R2, "B) tertile-only, 30 further new random tables x 3 block shares")
