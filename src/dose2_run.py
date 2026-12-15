import os
# Dose-response for the FINAL forms (Ad-k final F0; CP-Perm derived with floor 0.7) on the same tables as the earlier dose test (generator seed 777777).
import numpy as np, pandas as pd, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from final3 import *
rg = np.random.default_rng(777777); rowsA = []; rowsC = []; t0 = time.time(); S = list(range(21000, 21012))
for share in (0.0, 0.1, 0.2, 0.3, 0.5):
    for t in range(8):
        m = 12; n = int(rg.choice([1000, 1500])); ni = int(round(share * m)); nd = m - ni; f = 2
        L = np.zeros((m, f)); L[:nd, 0] = rg.uniform(0.6, 0.9, nd) * (np.arange(nd) % 2 == 0); L[:nd, 1] = rg.uniform(0.6, 0.9, nd) * (np.arange(nd) % 2 == 1)
        Fm = rg.standard_normal((n, f)); E = rg.standard_normal((n, m)); Z = Fm @ L.T + E * np.sqrt(np.maximum(1 - (L**2).sum(1), 0.05)); perm = rg.permutation(m); Z = Z[:, perm]; X = np.where(np.arange(m) % 2 == 0, np.exp(0.5 * Z), Z)
        run_table2(f"s{int(share*100)}_t{t}", X, f"dose{int(share*100)}", S, [0.05, 0.10, 0.25], rowsA, [0.0], downstream=False, cm3_seeds=0)
        run_table3(f"s{int(share*100)}_t{t}", X, f"dose{int(share*100)}", S, [0.05, 0.10, 0.25], rowsC, [0.7], downstream=False, cm3_seeds=0)
    print("share", share, f"{time.time()-t0:.0f}s", flush=True)
pd.DataFrame(rowsA, columns=COLS2).to_csv("out/dose2_adk.csv", index=False); pd.DataFrame(rowsC, columns=COLS2).to_csv("out/dose2_cp.csv", index=False); print("SAVED", flush=True)
