import numpy as np, warnings
warnings.filterwarnings("ignore")
from perm import alg2_column, rank0
from model_lib2 import keff2
rng = np.random.default_rng(1); n = 1000; reps = 250; ks = [10, 25, 50, 100, 200, 330, 450]; rows = []
def pair(rho, ki, kj):
    z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], size=n); r0 = np.column_stack([rank0(z[:, 0]), rank0(z[:, 1])]).astype(float); s0 = np.corrcoef(r0.T)[0, 1]
    return np.corrcoef(alg2_column(r0[:, 0], ki, rng)[0], alg2_column(r0[:, 1], kj, rng)[0])[0, 1] - s0
for rho in (0.0, 0.5, 0.9):
    for ki in ks:
        for kj in ks:
            if kj < ki: continue
            d = np.array([pair(rho, ki, kj) for _ in range(reps)]); rows.append((rho, ki, kj, d.mean(), d.std()))
R = np.array(rows); rho, ki, kj, mu, sd = R.T; S = keff2(ki, n) + keff2(kj, n); rs = 6 / np.pi * np.arcsin(rho / 2)
fac = np.sqrt(np.maximum(1 - rs**2, 0.05)); c2 = np.sum(sd * np.sqrt(S) * fac / n**1.5) / np.sum(S * fac**2 / n**3); c1 = -np.sum(mu * rs * S / n**2) / np.sum((rs * S / n**2) ** 2 + 1e-18)
pred_sd = c2 * np.sqrt(S) * fac / n**1.5; r2sd = 1 - np.sum((sd - pred_sd) ** 2) / np.sum((sd - sd.mean()) ** 2); m_ = rho > 0; pred_mu = -c1 * rs * S / n**2; r2mu = 1 - np.sum((mu[m_] - pred_mu[m_]) ** 2) / np.sum((mu[m_] - mu[m_].mean()) ** 2)
print(f"with the true group structure: c2 = {c2:.2f} (noise R2 {r2sd:.3f}), c1 = {c1:.2f} (bias R2 {r2mu:.3f})"); np.save("out/model_coefs2.npy", np.array([c1, c2]))
