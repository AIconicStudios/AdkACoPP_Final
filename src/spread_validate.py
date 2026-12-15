import os
import numpy as np, pandas as pd, sys, warnings
warnings.filterwarnings("ignore")
sys.argv = ["x", "none"]; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiments.py")).read().split('if __name__ == "__main__":')[0])
from spread_lib import *
from scipy import stats
Xs, cols = load_datasets(); sel = pd.read_csv(OUT + "spread_selected.csv"); FRESH = list(range(2000, 2030)); rows = []
def cpe_rank(Cx, Y, m): D = np.abs(Cx - spearman_corr(Y)); return float(np.where(np.isnan(D), 0, D).sum() / (m * m))
for r in sel[sel.choice != "uniform"].itertuples():
    X = Xs[r.dataset]; n, m = X.shape; Cx = spearman_corr(X); kb = max(3, int(round(r.p * n))); kind, par = r.choice.split(); par = float(par)
    ks = alloc_tier_cons(X, kb, par) if kind == "tier" else alloc_cont_cons(X, kb, par); ku = np.full(m, kb); As = {s: generated_values(X, np.random.default_rng(s)) for s in FRESH}
    f = lambda k, s: cpe_rank(Cx, alg2(X, k, np.random.default_rng([s, int(np.sum(k * np.arange(1, m + 1))) % 2**31]), As[s]), m)
    b = np.array([f(ku, s) for s in FRESH]); c = np.array([f(ks, s) for s in FRESH]); pv = stats.ttest_rel(b, c)[1]
    rows.append((r.dataset, r.p, r.choice, 100 * (b.mean() - c.mean()) / b.mean(), pv, r.change))
V = pd.DataFrame(rows, columns=["dataset", "p", "choice", "fresh_change", "fresh_p", "orig_change"]); V.to_csv(OUT + "spread_validate.csv", index=False)
s = V.fresh_p < 0.01
print(f"fresh seeds 2000-2029, the {len(V)} settings where the pilot chose an adaptive allocation:")
print(f"  significantly better {int(((V.fresh_change>0)&s).sum())}, significantly worse {int(((V.fresh_change<0)&s).sum())}, not different {int((~s).sum())}; median change {V.fresh_change.median():+.1f}%")
print(V.round(2).to_string(index=False))
