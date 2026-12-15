import numpy as np
from perm import *
def centrality(X):
    C = np.abs(spearman_corr(X)); np.fill_diagonal(C, 0); return C.sum(1)
def alloc_derived(X, kb, beta=0.5, mode="adk", rng=None):
    """k_j proportional to centrality_j ** (-beta); beta = 1/2 is the first-order optimum of the all-pairs rank error under the
    equal-entropy constraint. Rescaled so that mean log2 k equals log2 kb; clipped to [2, n/2]; rounded; nudged so that the
    mean entropy is never below the uniform baseline's."""
    n, m = X.shape; w = np.maximum(centrality(X), 1e-3); gm = np.exp(np.mean(np.log(w))); kr = kb * (w / gm) ** (-beta)
    lo, hi = 2.0, max(3.0, n / 2)
    def H(s): return np.mean(np.log2(np.clip(s * kr, lo, hi))) - np.log2(kb)
    a, b = 1e-3, 1e3
    for _ in range(80):
        mid = np.sqrt(a * b)
        if H(mid) < 0: a = mid
        else: b = mid
    k = np.clip(b * kr, lo, hi); ki = np.maximum(2, np.round(k)).astype(int)
    order = np.argsort(w)                                  # cheapest attributes to enlarge first (least central)
    i = 0
    while np.mean(np.log2(ki)) < np.log2(kb) - 1e-12 and i < 100000: j = order[i % m]; ki[j] = min(ki[j] + 1, int(hi)); i += 1
    if mode == "reverse": ki = ki[np.argsort(np.argsort(-w))][np.argsort(np.argsort(w))] if False else np.sort(ki)[np.argsort(np.argsort(w))]
    if mode == "random": ki = rng.permutation(ki)
    return ki
