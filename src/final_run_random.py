import os
# PRE-SPECIFIED sensitivity: privacy under RANDOM roles (SA and 3 QIs drawn at random, 2 draws per table), same margins as before.
import numpy as np, pandas as pd, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import final_metrics as fm
from final_metrics import *
RR = np.random.default_rng(55555)
def rand_roles(X): m = X.shape[1]; sa = int(RR.integers(m)); qi = [int(j) for j in RR.choice([j for j in range(m) if j != sa], 3, replace=False)]; return sa, qi
fm.roles = rand_roles
F = "data/"
def get(n, sample=None):
    d = (pd.read_json(F + n) if n.endswith(".json") else pd.read_csv(F + n)).select_dtypes(include=[np.number]).dropna(); d = d.loc[:, d.nunique() > 1]
    return d.sample(sample, random_state=0).reset_index(drop=True) if sample and len(d) > sample else d
SH = [0.05, 0.10, 0.25]; rows = []; t0 = time.time(); Xs, _ = load_datasets()
for name, X in Xs.items():
    for r in (1, 2): run_table(f"{name}|r{r}", X, "dev", list(range(18000, 18012)), SH, rows, cm3_seeds=0)
    print("dev", name, f"{time.time()-t0:.0f}s", flush=True)
for name, d in {"California housing": get("housing.csv", 3000), "NYC taxi trips": get("taxis.csv", 3000), "Titanic": get("titanic.csv"), "Gapminder": get("gapminder_with_codes.csv"), "Exoplanets": get("planets.csv")}.items():
    for r in (1, 2): run_table(f"{name}|r{r}", d.values, "heldout_real", list(range(19000, 19012)), SH, rows, cm3_seeds=0)
    print("real", name, f"{time.time()-t0:.0f}s", flush=True)
rg = np.random.default_rng(20261112)
for i in range(20):
    m = int(rg.choice([6, 8, 12, 16])); n = int(rg.choice([800, 1500])); f = int(rg.integers(1, 4)); L = rg.normal(0, 1, (m, f)) * rg.choice([0.2, 0.5, 0.8], size=(m, 1)); L[rg.random(m) < 0.3] *= 0.1
    Fm = rg.standard_normal((n, f)); E = rg.standard_normal((n, m)); Z = Fm @ L.T + E * np.sqrt(np.maximum(1 - (L**2).sum(1), 0.15)); X = np.where(np.arange(m) % 2 == 0, np.exp(0.5 * Z), Z); tied = i % 2 == 1
    if tied:
        for j in np.where(rg.random(m) < 0.4)[0]: lv = int(rg.integers(2, 12)); X[:, j] = np.digitize(X[:, j], np.quantile(X[:, j], np.linspace(0, 1, lv + 1)[1:-1]))
    for r in (1, 2): run_table(f"sim{'T' if tied else 'C'}{i}|r{r}", X, "heldout_sim_tied" if tied else "heldout_sim_cont", list(range(20000, 20012)), SH, rows, cm3_seeds=0)
    if i % 5 == 4: print("sim", i + 1, f"{time.time()-t0:.0f}s", flush=True)
pd.DataFrame(rows, columns=COLS).to_csv("out/final_metrics_random.csv", index=False); print("SAVED", flush=True)
