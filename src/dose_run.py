import os
# PRE-SPECIFIED: same generator, only the share of independent columns varies (0, 10, 20, 30, 50% of 12 columns). Hypothesis: Ad-k's utility gain (U1) rises with the share and is not positive at 0%.
import numpy as np, pandas as pd, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from final_metrics import *
rg = np.random.default_rng(777777); rows = []; t0 = time.time(); meta = []
for share in (0.0, 0.1, 0.2, 0.3, 0.5):
    for t in range(8):
        m = 12; n = int(rg.choice([1000, 1500])); ni = int(round(share * m)); nd = m - ni; f = 2
        L = np.zeros((m, f)); L[:nd, 0] = rg.uniform(0.6, 0.9, nd) * (np.arange(nd) % 2 == 0); L[:nd, 1] = rg.uniform(0.6, 0.9, nd) * (np.arange(nd) % 2 == 1)   # two factors, strong loadings
        Fm = rg.standard_normal((n, f)); E = rg.standard_normal((n, m)); Z = Fm @ L.T + E * np.sqrt(np.maximum(1 - (L**2).sum(1), 0.05)); perm = rg.permutation(m); Z = Z[:, perm]
        X = np.where(np.arange(m) % 2 == 0, np.exp(0.5 * Z), Z); C = np.abs(spearman_corr(X)); np.fill_diagonal(C, 0); meta.append((share, t, float((C.max(1) < 0.3).mean())))
        run_table(f"s{int(share*100)}_t{t}", X, f"dose{int(share*100)}", list(range(21000, 21012)), [0.05, 0.10, 0.25], rows, cm3_seeds=0)
    print("share", share, f"{time.time()-t0:.0f}s", flush=True)
pd.DataFrame(rows, columns=COLS).to_csv("out/dose_metrics.csv", index=False); pd.DataFrame(meta, columns=["share", "table", "measured_share"]).to_csv("out/dose_meta.csv", index=False); print("SAVED", flush=True)
