import os
import numpy as np, pandas as pd, sys, time, warnings
warnings.filterwarnings("ignore")
sys.argv = ["x", "none"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sweep_confirm_tertile import run_setting, summarise, spearman_corr
F = "data/"
def get(n, sample=None):
    d = (pd.read_json(F + n) if n.endswith(".json") else pd.read_csv(F + n)).select_dtypes(include=[np.number]).dropna(); d = d.loc[:, d.nunique() > 1]
    return d.sample(sample, random_state=0).reset_index(drop=True) if sample and len(d) > sample else d
SETS = {"California housing (3000-row sample)": get("housing.csv", 3000), "NYC taxi trips (3000-row sample)": get("taxis.csv", 3000), "Titanic passengers": get("titanic.csv"), "Gapminder (country-years)": get("gapminder_with_codes.csv"), "Exoplanets": get("planets.csv")}
t0 = time.time(); out = []
for name, d in SETS.items():
    X = d.values.astype(float); n, m = X.shape; C = np.abs(spearman_corr(X)); np.fill_diagonal(C, 0); iu = np.triu_indices(m, 1)
    ties = float(np.mean([1 - len(np.unique(X[:, j])) / n for j in range(m)])); nf = float((C.max(1) < 0.3).mean()); sp = float((C[iu] > 0.5).mean())
    res = [run_setting(X, max(3, int(round(p * n))), list(range(13000, 13015)), list(range(13100, 13130))) for p in (0.02, 0.05, 0.10, 0.25)]
    desc = []
    for p, r in zip((2, 5, 10, 25), res): desc.append(f"{p}%: " + ("uniform" if r is None else f"{r[0]:+.1f}%{'' if r[1] < 0.01 else '†'} ({r[2]})"))
    print(f"{name:38} n={n:5d} m={m} | dependence-free columns {100*nf:3.0f}% | strong pairs {100*sp:3.0f}% | tied-value share {100*ties:4.0f}% || " + "; ".join(desc), flush=True)
    out += res
summarise(out, "\nALL five real tables x 4 block shares (fixed procedure, new seeds 13000-13129)")
