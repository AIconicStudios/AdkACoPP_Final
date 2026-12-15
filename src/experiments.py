import os
import numpy as np, pandas as pd, sys, time, warnings, json
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from perm import *
from scipy import stats
OUT = "out/"; import os; os.makedirs(OUT, exist_ok=True)
SEEDS = list(range(42, 72)); PS = [0.02, 0.05, 0.10]; MODES = ["sampled", "original"]

# ------------------------------------------------------------------ datasets
def load_datasets():
    from adkacopp import generate_financial_dataset, generate_healthcare_dataset
    from sklearn.datasets import load_breast_cancer, load_wine, load_diabetes
    D = {}
    D["Artificial (paper)"] = pd.read_excel("data/original.xlsx")[["X1", "X2", "X3", "X4", "X5"]].astype(float)
    D["Simulated financial"] = generate_financial_dataset(1000, 42); D["Simulated healthcare"] = generate_healthcare_dataset(1500, 42)
    D["CASC (Census)"] = pd.read_csv("data/CASCrefmicrodata12.csv")
    D["Breast cancer"] = load_breast_cancer(as_frame=True).data; D["Wine"] = load_wine(as_frame=True).data; D["Diabetes"] = load_diabetes(as_frame=True).data
    dm = pd.read_csv("data/diamonds.csv").select_dtypes(include=[np.number]); D["Diamonds (3000-row sample)"] = dm.sample(3000, random_state=0).reset_index(drop=True)
    mp = pd.read_csv("data/mpg.csv").select_dtypes(include=[np.number]).dropna(); D["Auto MPG"] = mp.reset_index(drop=True)
    return {k: v.select_dtypes(include=[np.number]).values.astype(float) for k, v in D.items()}, {k: list(v.select_dtypes(include=[np.number]).columns) for k, v in D.items()}

def density(X, tau=0.5):
    C = np.abs(np.corrcoef(X.T)); iu = np.triu_indices(X.shape[1], 1); return float((C[iu] > tau).mean())

def sim_cluster(c, n=1500, m=12, rho=0.7, seed=1):
    rng = np.random.default_rng(seed); f = rng.standard_normal(n); cols = []
    for i in range(m):
        z = np.sqrt(rho) * f + np.sqrt(1 - rho) * rng.standard_normal(n) if i < c else rng.standard_normal(n)
        cols.append(np.exp(0.6 * z) if i % 2 == 0 else z * (1 + i))
    return np.column_stack(cols)

def sim_equi(rho, n=1500, m=12, seed=2):
    rng = np.random.default_rng(seed); f = rng.standard_normal(n); Z = np.sqrt(rho) * f[:, None] + np.sqrt(1 - rho) * rng.standard_normal((n, m)); return Z

# ------------------------------------------------------------------ one generation
def one(X, ks, seed, A, mode, zx):
    rng = np.random.default_rng([seed, int(np.sum(np.asarray(ks) * np.arange(1, len(ks) + 1))) % 2**31])
    Y = alg2(X, ks, rng, A if mode == "sampled" else None)
    return cpe(X, Y), metric_UM_fast(zx, Y)

def metric_UM_fast(zx, Y):
    m = zx.shape[1]; CX = np.cov(zx.T); CY = np.cov(rank_matrix(Y).T); w, V = np.linalg.eigh(CX); idx = np.argsort(w)[::-1]; w = w[idx]; V = V[:, idx]
    lx = w / np.trace(CX); ly = np.einsum("ij,ik,kj->j", V, CY, V) / np.trace(CY); den = ((lx - 1 / m) ** 2).sum()
    return 1.0 if den < 1e-14 else float(1 - min(1.0, ((lx - ly) ** 2).sum() / den))

def run(name, X, modes, ps, tag, rows, frows):
    n, m = X.shape; zx = rank_matrix(X); ks_grid = sorted(set(int(round(v)) for v in np.geomspace(2, max(n // 2, 3), 16)))
    As = {s: generated_values(X, np.random.default_rng(s)) for s in SEEDS}
    for mode in modes:
        for k in ks_grid:
            for s in SEEDS:
                c, u = one(X, np.full(m, k), s, As[s], mode, zx); frows.append((tag, name, mode, k, s, c, u, np.log2(k)))
        for p in ps:
            kb = max(3, int(round(p * n)))
            cfgs = {"uniform": [np.full(m, kb)], "adk": [alloc_adk(X, kb)], "adk_wide": [alloc_adk(X, kb, hi=0.5, lo=2.0)], "cp": [alloc_cp(X, kb)], "reverse": [alloc_reverse(X, kb)],
                    "random": [alloc_random(X, kb, np.random.default_rng(500 + r)) for r in range(8)]}
            for meth, lst in cfgs.items():
                for d, ks in enumerate(lst):
                    H = mean_entropy(ks)
                    for s in SEEDS:
                        c, u = one(X, ks, s, As[s], mode, zx); rows.append((tag, name, mode, p, kb, meth, d, s, c, u, H, int(min(ks))))

if __name__ == "__main__":
    which = sys.argv[1]; t0 = time.time(); rows, frows = [], []
    if which == "datasets":
        Xs, cols = load_datasets()
        dens = {k: dict(n=v.shape[0], m=v.shape[1], density=density(v)) for k, v in Xs.items()}; json.dump(dens, open(OUT + "dataset_density.json", "w"), indent=1)
        for name, X in Xs.items(): run(name, X, MODES, PS, "real", rows, frows); print(f"{name} done {time.time()-t0:.0f}s", flush=True)
    else:
        for c in (2, 3, 4, 6, 8, 10, 12): run(f"cluster c={c}", sim_cluster(c), ["sampled"], [0.05, 0.10], "sim", rows, frows); print(f"cluster {c} done {time.time()-t0:.0f}s", flush=True)
        for rho in (0.3, 0.6): run(f"equicorrelated rho={rho}", sim_equi(rho), ["sampled"], [0.05, 0.10], "sim", rows, frows); print(f"equi {rho} done", flush=True)
        json.dump({f"cluster c={c}": density(sim_cluster(c)) for c in (2, 3, 4, 6, 8, 10, 12)} | {f"equicorrelated rho={r}": density(sim_equi(r)) for r in (0.3, 0.6)}, open(OUT + "sim_density.json", "w"), indent=1)
    pd.DataFrame(rows, columns=["set", "dataset", "mode", "p", "kb", "method", "draw", "seed", "cpe", "um", "H", "mink"]).to_csv(OUT + f"raw_{which}.csv", index=False)
    pd.DataFrame(frows, columns=["set", "dataset", "mode", "k", "seed", "cpe", "um", "H"]).to_csv(OUT + f"frontier_{which}.csv", index=False); print("SAVED", f"{time.time()-t0:.0f}s", flush=True)
