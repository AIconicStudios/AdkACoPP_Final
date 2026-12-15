import numpy as np, warnings
warnings.filterwarnings("ignore")
from scipy import stats
from perm import alg2_column, rank0
rng = np.random.default_rng(0); n = 1000; reps = 300; ks = [10, 25, 50, 100, 200, 400]
def pair(rho, ki, kj):
    z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], size=n); r0 = np.column_stack([rank0(z[:, 0]), rank0(z[:, 1])]).astype(float); s0 = np.corrcoef(r0.T)[0, 1]
    a = alg2_column(r0[:, 0], ki, rng)[0]; b = alg2_column(r0[:, 1], kj, rng)[0]; return np.corrcoef(a, b)[0, 1] - s0
rows = []
for rho in (0.0, 0.5, 0.9):
    for ki in ks:
        for kj in ks:
            if kj < ki: continue
            d = np.array([pair(rho, ki, kj) for _ in range(reps)]); rows.append((rho, ki, kj, d.mean(), d.std(), np.abs(d).mean()))
R = np.array(rows); rho, ki, kj, mu, sd, mad = R.T; S = (ki**2 + kj**2)
# noise model: sd ~ c2 * sqrt(S) / n^1.5 ; bias model: mu ~ -c1 * rho_s * S / n^2
rs = 6 / np.pi * np.arcsin(rho / 2)
c2 = np.sum(sd * np.sqrt(S) / n**1.5) / np.sum(S / n**3); c1 = -np.sum(mu * rs * S / n**2) / np.sum((rs * S / n**2) ** 2 + 1e-18)
pred_sd = c2 * np.sqrt(S) / n**1.5; r2sd = 1 - np.sum((sd - pred_sd) ** 2) / np.sum((sd - sd.mean()) ** 2)
mask = rho > 0; pred_mu = -c1 * rs * S / n**2; r2mu = 1 - np.sum((mu[mask] - pred_mu[mask]) ** 2) / np.sum((mu[mask] - mu[mask].mean()) ** 2)
print(f"noise: sd(delta rho) ~ {c2:.2f}*sqrt(ki^2+kj^2)/n^1.5   (theory: sqrt(2)=1.41)   R2 = {r2sd:.3f}")
print(f"bias : mean(delta rho) ~ -{c1:.2f}*rho_s*(ki^2+kj^2)/n^2   R2 = {r2mu:.3f}")
print("does the noise depend on the correlation? mean sd by rho for k=50/50:", {float(r): round(float(sd[(rho == r) & (ki == 50) & (kj == 50)][0]), 5) for r in (0.0, 0.5, 0.9)})
for k_ in (50, 200):
    sel = (ki == k_) & (kj == k_); print(f"k_i = k_j = {k_} (n=1000): |bias| for rho_s=0.7: {abs(float(mu[sel & (rho == 0.9)][0])):.4f} vs noise sd {float(sd[sel][0]):.4f}")
np.save("out/model_coefs.npy", np.array([c1, c2]))
