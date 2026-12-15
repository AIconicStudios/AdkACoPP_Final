import numpy as np, pandas as pd, json, warnings
warnings.filterwarnings("ignore")
from perm import *
R = "data/"
X = pd.read_excel(R + "original.xlsx")[["X1","X2","X3","X4","X5"]].values.astype(float); A = pd.read_csv(R + "synthetic.csv")[["Y1","Y2","Y3","Y4","Y5"]].values.astype(float); n, m = X.shape
PAPER = {"Algorithm 1": (0.00153621, 0.99963197, 0.46535679), ("Algorithm 2", 1): (0.00109379, 0.99997113, 0.00000002), ("Algorithm 2", 50): (0.00147800, 0.99989857, 0.48408073), ("Algorithm 2", 100): (0.00225551, 0.99930648, 0.53753237), ("Algorithm 2", 250): (0.00847751, 0.98814777, 0.65423529), ("Algorithm 2", 1000): (0.05460976, 0.63360468, 0.97545976),
 ("Algorithm 3", 1): (0.00110857, 0.99990723, 0.00000002), ("Algorithm 3", 50): (0.00259849, 0.99997500, 0.46999510), ("Algorithm 3", 100): (0.00266053, 0.99965373, 0.54214920), ("Algorithm 3", 250): (0.00444821, 0.99098253, 0.67808630), ("Algorithm 3", 1000): (0.05067025, 0.66263375, 0.98147624)}
def avg(fn, runs=5): return np.mean([[metric_U(X, y), metric_UM(X, y), metric_CM3(X, y)] for y in [fn(np.random.default_rng(1000 + i)) for i in range(runs)]], axis=0)
out = []
for key, pap in PAPER.items():
    if key == "Algorithm 1": ours = avg(lambda g: alg1(X, g, A)); lab = key
    else:
        alg, k = key; lab = f"{alg}, k = {k}"
        ours = avg(lambda g: alg2(X, k, g, A)) if alg == "Algorithm 2" else avg(lambda g: alg3(X, np.full(m, k), [3, 4], k, g, A)[0])
    out.append(dict(method=lab, U=float(ours[0]), U_paper=pap[0], UM=float(ours[1]), UM_paper=pap[1], CM3=float(ours[2]), CM3_paper=pap[2]))
g = np.random.default_rng(7); disp = {}
for k in (2, 5, 50, 250):
    d = 0
    for j in range(3): y, zn = alg2_column(X[:, j], k, g); d = max(d, int(np.abs(zn - rank0(X[:, j])).max()))
    G = n // k; disp[k] = dict(max_displacement=d, bound=n - (G - 1) * k - 1)
mdav_ok = {}
for k in (2, 5, 50):
    _, lab = alg3(X, np.full(m, k), [3, 4], k, np.random.default_rng(1), A); sz = np.bincount(lab); mdav_ok[k] = dict(groups=int(len(sz)), min=int(sz.min()), max=int(sz.max()))
P = np.corrcoef(alg2(X, 50, np.random.default_rng(3), A)[:, :3].T)[np.triu_indices(3, 1)]
json.dump(dict(table=out, displacement=disp, mdav=mdav_ok, corr_k50=[float(v) for v in P]), open("out/validation.json", "w"), indent=1); print("validation saved")
