import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
from perm import *
C1, C2 = [float(v) for v in np.load("out/model_coefs.npy")]
def expected_cpe(u, R, n):
    k = np.exp(u); S = k[:, None] ** 2 + k[None, :] ** 2; r = np.abs(R); np.fill_diagonal(r, 0)
    mu = C1 * r * S / n**2; sig = C2 * np.sqrt(S) * np.sqrt(np.maximum(1 - r**2, 0.05)) / n**1.5
    z = mu / sig; e = sig * np.sqrt(2 / np.pi) * np.exp(-z**2 / 2) + mu * (1 - 2 * norm.cdf(-z)); np.fill_diagonal(e, 0); return float(e.sum())
def alloc_model(X, kb, mode="adk", rng=None):
    """Attribute-specific block sizes that minimise the model-predicted all-pairs rank error at equal mean entropy
    (two-part error model: noise + correlation-weighted attenuation). Starts from uniform; rounded; mean entropy never below uniform's."""
    n, m = X.shape; R = spearman_corr(X); u0 = np.full(m, np.log(kb)); lo, hi = np.log(2), np.log(max(3, n / 2))
    res = minimize(expected_cpe, u0, args=(R, n), method="SLSQP", bounds=[(lo, hi)] * m, constraints=[{"type": "eq", "fun": lambda u: np.mean(u) - np.log(kb)}], options={"maxiter": 300, "ftol": 1e-12})
    u = res.x if res.success or True else u0; ki = np.maximum(2, np.round(np.exp(u))).astype(int); w = np.abs(R).sum(1); order = np.argsort(w); i = 0
    while np.mean(np.log2(ki)) < np.log2(kb) - 1e-12 and i < 100000: j = order[i % m]; ki[j] = min(ki[j] + 1, int(np.exp(hi))); i += 1
    pred_u = expected_cpe(u0, R, n); pred_o = expected_cpe(np.log(ki.astype(float)), R, n)
    if mode == "reverse": ki = np.sort(ki)[np.argsort(np.argsort(w))] if False else np.sort(ki)[::-1][np.argsort(np.argsort(-w))] if False else np.sort(ki)[np.argsort(np.argsort(w))]
    if mode == "random": ki = rng.permutation(ki)
    return ki, pred_u, pred_o
