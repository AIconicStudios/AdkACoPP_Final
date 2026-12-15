import os
import numpy as np, pandas as pd, sys, time, warnings
warnings.filterwarnings("ignore")
sys.argv = ["x", "none"]; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiments.py")).read().split('if __name__ == "__main__":')[0])
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
Xs, cols = load_datasets()
ROLES = {"Simulated financial": (["age", "education_years", "zip_code", "household_size", "work_hours"], "income"),
         "Simulated healthcare": (["age", "gender", "bmi", "admission_day", "insurance_code"], "treatment_cost"),
         "CASC (Census)": (["AFNLWGT", "POTHVAL", "INTVAL", "EMCONTRB"], "TAXINC"),
         "Diamonds (3000-row sample)": (["carat", "depth", "table"], "price"),
         "Breast cancer": (["mean texture", "mean smoothness", "mean symmetry", "mean fractal dimension", "texture error"], "mean area"),
         "Auto MPG": (["cylinders", "model_year", "acceleration"], "mpg")}
def mia(mem, non, syn):
    sc = StandardScaler().fit(np.vstack([mem, non])); nn = NearestNeighbors(n_neighbors=1).fit(sc.transform(syn))
    dm = nn.kneighbors(sc.transform(mem))[0].ravel(); dn = nn.kneighbors(sc.transform(non))[0].ravel(); return roc_auc_score(np.r_[np.ones(len(dm)), np.zeros(len(dn))], -np.r_[dm, dn])
def value_mia(mem, non, syn):
    sets = [set(np.round(syn[:, j], 6)) for j in range(syn.shape[1])]
    f = lambda Z: np.array([np.mean([round(Z[i, j], 6) in sets[j] for j in range(Z.shape[1])]) for i in range(len(Z))]); a, b = f(mem), f(non)
    return roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b])
def attr_inf(mem, syn, qi, sa):
    rf = RandomForestRegressor(n_estimators=60, random_state=0, n_jobs=1).fit(syn[:, qi], syn[:, sa]); p = rf.predict(mem[:, qi]); t = mem[:, sa]; return 1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum()
def linkage(mem, syn, qi, sa):
    sc = StandardScaler().fit(mem[:, qi]); nn = NearestNeighbors(n_neighbors=1).fit(sc.transform(syn[:, qi])); idx = nn.kneighbors(sc.transform(mem[:, qi]))[1].ravel()
    return float(np.mean(np.abs(syn[idx, sa] - mem[:, sa])) / mem[:, sa].std())
rows = []; t0 = time.time(); ATT = list(range(42, 57)); CMS = list(range(42, 52))
for name, (qn, sn) in ROLES.items():
    X = Xs[name]; names = cols[name]; qi = [names.index(c) for c in qn]; sa = names.index(sn); n, m = X.shape
    for s in ATT:
        rng = np.random.default_rng(s); perm = rng.permutation(n); h = n // 2; mem, non = X[perm[:h]], X[perm[h:2 * h]]; kb = max(3, int(round(0.05 * h)))
        A = generated_values(mem, np.random.default_rng(s))
        ks = {"uniform": np.full(m, kb), "adk": alloc_balanced(mem, kb, 0.6, "adk"), "random": alloc_balanced(mem, kb, 0.6, "random", np.random.default_rng(900 + s)), "reverse": alloc_balanced(mem, kb, 0.6, "reverse")}
        for meth, k in ks.items():
            syn = alg2(mem, k, np.random.default_rng([s, 7]), A)
            rows.append(dict(dataset=name, mode="sampled", method=meth, seed=s, mia=mia(mem, non, syn), vmia=value_mia(mem, non, syn), r2=attr_inf(mem, syn, qi, sa), link=linkage(mem, syn, qi, sa)))
        for meth in ("uniform", "adk"):
            syn = alg2(mem, ks[meth], np.random.default_rng([s, 7]), None)
            rows.append(dict(dataset=name, mode="original", method=meth, seed=s, mia=mia(mem, non, syn), vmia=value_mia(mem, non, syn), r2=attr_inf(mem, syn, qi, sa), link=linkage(mem, syn, qi, sa)))
        # real-data reference for the adversary (trained on the real member data)
    rf = RandomForestRegressor(n_estimators=60, random_state=0, n_jobs=1).fit(mem[:, qi], mem[:, sa]); 
    for s in CMS:   # CM3 on the full dataset
        kb = max(3, int(round(0.05 * n))); A = generated_values(X, np.random.default_rng(s))
        for meth, k in {"uniform": np.full(m, kb), "adk": alloc_balanced(X, kb, 0.6, "adk"), "random": alloc_balanced(X, kb, 0.6, "random", np.random.default_rng(900 + s)), "reverse": alloc_balanced(X, kb, 0.6, "reverse")}.items():
            syn = alg2(X, k, np.random.default_rng([s, 9]), A); rows.append(dict(dataset=name, mode="cm3", method=meth, seed=s, cm3=metric_CM3(X, syn), u=metric_U(X, syn)))
    print(name, f"{time.time()-t0:.0f}s", flush=True)
pd.DataFrame(rows).to_csv(OUT + "attacks_faithful.csv", index=False); print("SAVED", flush=True)
