import numpy as np
from perm import *
def alloc_tier_cons(X, kb, h, mode="adk", rng=None):
    """Ad-k tertiles with smallest block round(h*kb); largest block is the SMALLEST integer that keeps the mean entropy
    at or above log2(kb). So Ad-k never has less mean entropy than the uniform baseline (conservative matching)."""
    s = importance(X); m = len(s); t = tiers(s); n0, n1, n2 = int((t == 0).sum()), int((t == 1).sum()), int((t == 2).sum())
    khi = max(2, int(round(h * kb)))
    if khi >= kb or n2 == 0 or n0 == 0: return np.full(m, int(kb))
    target = m * np.log2(kb) - n0 * np.log2(khi) - n1 * np.log2(kb); klo = int(np.ceil(2 ** (target / n2) - 1e-9))
    while n2 * np.log2(klo) < target - 1e-12: klo += 1
    order = np.argsort(-s, kind="stable"); sizes = np.array([khi] * n0 + [int(kb)] * n1 + [klo] * n2); ks = np.empty(m, dtype=int)
    if mode == "adk": ks[order] = sizes
    elif mode == "reverse": ks[order] = sizes[::-1]
    else: ks[order] = rng.permutation(sizes)
    return ks
def alloc_cont_cons(X, kb, gamma):
    """Continuous variant: log k_j = log kb - gamma * z_j (z = standardised importance), rounded, then nudged upward until
    the mean entropy is at or above log2(kb)."""
    s = importance(X); z = (s - s.mean()) / (s.std() + 1e-12); ks = np.maximum(2, np.round(kb * np.exp(-gamma * z))).astype(int)
    if gamma == 0: return np.full(len(s), int(kb))
    order = np.argsort(z)                      # least important first: they receive the upward nudges
    i = 0
    while np.mean(np.log2(ks)) < np.log2(kb) - 1e-12: ks[order[i % len(ks)]] += 1; i += 1
    return ks
