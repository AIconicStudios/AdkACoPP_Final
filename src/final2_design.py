import os
import numpy as np, pandas as pd, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from final2 import *
t0 = time.time(); Xs, _ = load_datasets(); rows = []; SH = [0.05, 0.10, 0.25]; FL = [0.0, 0.7, 0.85]; S = list(range(22000, 22008))
for name, X in Xs.items(): run_table2(name, X, "design_dev", S, SH, rows, FL, cm3_seeds=3); print("dev", name, f"{time.time()-t0:.0f}s", flush=True)
rg = np.random.default_rng(11111)
for i in range(12):
    X, tied = sim_table(rg, i); run_table2(f"dsim{'T' if tied else 'C'}{i}", X, "design_sim", S, SH, rows, FL, cm3_seeds=3)
    if i % 4 == 3: print("sim", i + 1, f"{time.time()-t0:.0f}s", flush=True)
pd.DataFrame(rows, columns=COLS2).to_csv("out/final2_design.csv", index=False); print("SAVED", flush=True)
