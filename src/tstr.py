import os
import numpy as np, pandas as pd, sys, time, warnings
warnings.filterwarnings("ignore")
sys.argv = ["x", "none"]; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiments.py")).read().split('if __name__ == "__main__":')[0])
from sklearn.ensemble import RandomForestRegressor
Xs, cols = load_datasets()
TARGET = {"Simulated financial": "income", "Simulated healthcare": "treatment_cost", "CASC (Census)": "TAXINC", "Diamonds (3000-row sample)": "price", "Breast cancer": "mean area", "Auto MPG": "mpg", "Artificial (paper)": "X3", "Diabetes": "bmi"}
def r2(t, p): return 1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum()
rows = []; t0 = time.time()
for name, tn in TARGET.items():
    X = Xs[name]; names = cols[name]; sa = names.index(tn); rest = [j for j in range(X.shape[1]) if j != sa]; n, m = X.shape
    for p in (0.05, 0.10, 0.25):
        for s in range(42, 57):
            rng = np.random.default_rng(s); perm = rng.permutation(n); h = n // 2; mem, test = X[perm[:h]], X[perm[h:2 * h]]; kb = max(3, int(round(p * h))); A = generated_values(mem, np.random.default_rng(s))
            cfg = {"uniform": np.full(m, kb), "adk": alloc_balanced(mem, kb, 0.6, "adk"), "random": alloc_balanced(mem, kb, 0.6, "random", np.random.default_rng(900 + s)), "reverse": alloc_balanced(mem, kb, 0.6, "reverse"), "cp": alloc_cp_balanced(mem, kb, 0.6)}
            for meth, ks in cfg.items():
                syn = alg2(mem, ks, np.random.default_rng([s, 5]), A)
                rf = RandomForestRegressor(n_estimators=60, random_state=0, n_jobs=1).fit(syn[:, rest], syn[:, sa]); rows.append(dict(dataset=name, p=p, method=meth, seed=s, tstr=r2(test[:, sa], rf.predict(test[:, rest]))))
    rf = RandomForestRegressor(n_estimators=60, random_state=0, n_jobs=1).fit(mem[:, rest], mem[:, sa]); print(name, f"{time.time()-t0:.0f}s", flush=True)
pd.DataFrame(rows).to_csv(OUT + "tstr.csv", index=False); print("SAVED", flush=True)
