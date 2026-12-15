import numpy as np
from scipy.stats import norm
from perm import *
def keff2(k, n):
    """Effective squared displacement scale of Algorithm 2 for subset size k: groups of k, the last holding the remainder."""
    k = np.asarray(k, dtype=float); G = np.maximum(np.floor(n / k), 1); L = n - (G - 1) * k; return ((G - 1) * k**3 + L**3) / n
def pair_cost(K2, R, n, c1, c2):
    S = K2[:, None] + K2[None, :]; r = np.abs(R); np.fill_diagonal(r, 0); mu = c1 * r * S / n**2; sig = c2 * np.sqrt(S) * np.sqrt(np.maximum(1 - r**2, 0.05)) / n**1.5
    z = mu / sig; e = sig * np.sqrt(2 / np.pi) * np.exp(-z**2 / 2) + mu * (1 - 2 * norm.cdf(-z)); np.fill_diagonal(e, 0); return float(e.sum())
def alloc_model2(X, kb, c1, c2, mode="adk", rng=None, iters=3000, seed=0):
    n, m = X.shape; R = spearman_corr(X); k = np.full(m, int(kb)); hi = max(3, n // 2); target = m * np.log2(kb) - 1e-12; r = np.random.default_rng(seed)
    f = lambda kk: pair_cost(keff2(kk, n), R, n, c1, c2); cur = f(k); base = cur
    for _ in range(iters):
        a, b = r.choice(m, 2, replace=False); fac = r.choice([0.8, 0.9, 1.1, 1.25]); ka = int(np.clip(round(k[a] * fac), 2, hi))
        if ka == k[a]: continue
        kn = k.copy(); kn[a] = ka
        # restore the entropy budget by rescaling attribute b to the smallest integer meeting it
        need = target - (np.sum(np.log2(kn)) - np.log2(kn[b])); kb_new = int(np.ceil(2 ** need - 1e-9)) if need > 1 else 2
        if kb_new < 2 or kb_new > hi: continue
        kn[b] = kb_new
        if np.sum(np.log2(kn)) < target: continue
        c = f(kn)
        if c < cur - 1e-12: k, cur = kn, c
    w = np.abs(R).sum(1)
    if mode == "reverse": k = np.sort(k)[np.argsort(np.argsort(w))]
    if mode == "random": k = rng.permutation(k)
    return k, 100 * (base - cur) / base
