import os
import numpy as np, pandas as pd, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from final3 import *
F = "data/"
def get(n, sample=None):
    d = (pd.read_json(F + n) if n.endswith(".json") else pd.read_csv(F + n)).select_dtypes(include=[np.number]).dropna(); d = d.loc[:, d.nunique() > 1]
    return d.sample(sample, random_state=0).reset_index(drop=True) if sample and len(d) > sample else d
t0 = time.time(); rows = []; SH = [0.05, 0.10, 0.25]; S = list(range(23000, 23012))
for name, d in {"California housing": get("housing.csv", 3000), "NYC taxi trips": get("taxis.csv", 3000), "Titanic": get("titanic.csv"), "Gapminder": get("gapminder_with_codes.csv"), "Exoplanets": get("planets.csv")}.items(): run_table3(name, d.values, "confirm_real", S, SH, rows, [0.7], downstream=True, cm3_seeds=3)
print("real done", f"{time.time()-t0:.0f}s", flush=True); rg = np.random.default_rng(33333)
for i in range(30):
    X, tied = sim_table(rg, i); run_table3(f"csim{'T' if tied else 'C'}{i}", X, "confirm_sim", S, SH, rows, [0.7], downstream=True, cm3_seeds=3)
pd.DataFrame(rows, columns=COLS2).to_csv("out/final3_confirm.csv", index=False); print("SAVED", f"{time.time()-t0:.0f}s", flush=True)
