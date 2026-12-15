"""
Faithful implementation of Domingo-Ferrer, Muralidhar & Martinez (2025), "Synthetic Data Generation via the
Permutation Paradigm With Optional k-Anonymity" (IEEE TDSC 22(3), 3155-3165), plus the attribute-adaptive
allocation (Ad-k) evaluated in this study.

Algorithm 1: sampling with fixed correlations (NORTA).
Algorithm 2: controlled permutation: ranks are permuted within groups of k consecutive RANKS, per attribute.
Algorithm 3: Algorithm 2 for non-quasi-identifiers + MDAV microaggregation / joint permutation for quasi-identifiers.
Metrics: U (propensity), UM (rank-covariance eigenvalue metric), CM3 (canonical-correlation confidentiality).
"""
import numpy as np
from scipy import stats, linalg

# ----------------------------------------------------------------------------- basic helpers
def rank0(x):
    """0-based ranks; ties broken by position (stable)."""
    return np.argsort(np.argsort(x, kind="stable"), kind="stable")

def rank_matrix(X): return np.column_stack([rank0(X[:, j]) for j in range(X.shape[1])])

def sample_marginal(x, rng):
    """Draw n values from a distribution fitted to x (the paper's step 'generate synthetic values for each attribute
    independently'): empirical pmf for discrete attributes, Gaussian-kernel smoothed bootstrap (Silverman bandwidth),
    clipped to the observed range, for continuous ones. Integer-valued attributes stay integer-valued."""
    n = len(x); vals, cnt = np.unique(x, return_counts=True)
    if len(vals) <= 20: return rng.choice(vals, size=n, p=cnt / cnt.sum())
    sd = np.std(x, ddof=1); iqr = stats.iqr(x) / 1.34; h = 0.9 * min(sd, iqr if iqr > 0 else sd) * n ** (-0.2)
    s = np.clip(rng.choice(x, size=n) + rng.normal(0, h, size=n), x.min(), x.max())
    return np.round(s) if np.all(x == np.round(x)) else s

def generated_values(X, rng):
    return np.column_stack([sample_marginal(X[:, j], rng) for j in range(X.shape[1])])

# ----------------------------------------------------------------------------- Algorithm 2
def alg2_column(x, k, rng, a=None):
    """Controlled permutation of one attribute. x: original values; k: rank-subset size; a: generated values
    (default: x itself, i.e. the values-reuse variant). Ranks {0..n-1} are grouped into G = floor(n/k) subsets of k
    consecutive ranks, the last holding between k and 2k-1 ranks; the rank of each record is permuted within its subset."""
    n = len(x); k = int(max(1, min(k, n))); z = rank0(x); order = np.argsort(z)          # order[r] = record of rank r
    G = max(n // k, 1); r = np.arange(n); gid = np.minimum(r // k, G - 1)
    perm_r = np.lexsort((rng.random(n), gid))                                             # random order inside each subset
    znew = np.empty(n, dtype=int); znew[order] = perm_r
    return np.sort(x if a is None else a)[znew], znew

def alg2(X, ks, rng, A=None):
    """ks: scalar or per-attribute vector of rank-subset sizes. A: generated values matrix (None => reuse X)."""
    n, m = X.shape; ks = np.broadcast_to(np.asarray(ks), (m,)); Y = np.empty_like(X, dtype=float)
    for j in range(m): Y[:, j] = alg2_column(X[:, j], int(ks[j]), rng, None if A is None else A[:, j])[0]
    return Y

# ----------------------------------------------------------------------------- Algorithm 1
def nearest_corr(P):
    w, v = np.linalg.eigh(P); w = np.clip(w, 1e-8, None); Q = (v * w) @ v.T; d = np.sqrt(np.diag(Q)); return Q / np.outer(d, d)

def alg1(X, rng, A=None):
    n, m = X.shape; R = stats.spearmanr(X).correlation; R = np.atleast_2d(R)
    P = nearest_corr(2 * np.sin(np.pi / 6 * R)); L = np.linalg.cholesky(P)
    B = rng.standard_normal((n, m)) @ L.T; Zs = rank_matrix(B)
    A = generated_values(X, rng) if A is None else A
    return np.column_stack([np.sort(A[:, j])[Zs[:, j]] for j in range(m)])

# ----------------------------------------------------------------------------- Algorithm 3
def mdav(R, k):
    """MDAV microaggregation with fixed group size k on rows of R (rank tuples); groups hold between k and 2k-1 records."""
    n = len(R); Rs = (R - R.mean(0)) / (R.std(0) + 1e-12); labels = -np.ones(n, dtype=int); rem = np.arange(n); g = 0
    d2 = lambda P, x: ((P - x) ** 2).sum(1)
    while len(rem) >= 3 * k:
        P = Rs[rem]; c = P.mean(0); r = np.argmax(d2(P, c)); xr = P[r]; s = np.argmax(d2(P, xr)); xs = P[s]
        idx = np.argsort(d2(P, xr))[:k]; labels[rem[idx]] = g; g += 1
        keep = np.ones(len(rem), bool); keep[idx] = False; rem2 = rem[keep]; P2 = Rs[rem2]
        if not keep[s]: xs = P2[np.argmax(d2(P2, xr))]                                   # x_s was absorbed: use the farthest left
        idx2 = np.argsort(d2(P2, xs))[:k]; labels[rem2[idx2]] = g; g += 1
        keep2 = np.ones(len(rem2), bool); keep2[idx2] = False; rem = rem2[keep2]
    if len(rem) >= 2 * k:
        P = Rs[rem]; c = P.mean(0); r = np.argmax(d2(P, c)); idx = np.argsort(d2(P, P[r]))[:k]; labels[rem[idx]] = g; g += 1
        keep = np.ones(len(rem), bool); keep[idx] = False; labels[rem[keep]] = g; g += 1
    elif len(rem) > 0: labels[rem] = g; g += 1
    return labels

def alg3(X, ks, qi, k_qi, rng, A=None):
    """ks: per-attribute rank-subset sizes for NON-quasi-identifiers; qi: indices of quasi-identifier columns, which are
    microaggregated jointly with group size k_qi (MDAV on rank tuples) and permuted jointly within each group."""
    n, m = X.shape; A = generated_values(X, rng) if A is None else A; ks = np.broadcast_to(np.asarray(ks), (m,)); qi = list(qi)
    Y = np.empty((n, m)); Z = rank_matrix(X)
    for j in range(m):
        if j not in qi: Y[:, j] = alg2_column(X[:, j], int(ks[j]), rng, A[:, j])[0]
    labels = mdav(Z[:, qi].astype(float), k_qi); Zs = Z[:, qi].copy()
    for g in np.unique(labels):
        I = np.where(labels == g)[0]; Zs[I] = Z[:, qi][rng.permutation(I)]
    for t, j in enumerate(qi): Y[:, j] = np.sort(A[:, j])[Zs[:, t]]
    return Y, labels

# ----------------------------------------------------------------------------- metrics of the paper
def metric_UM(X, Y):
    """UM(X,Y), Expression (1): similarity of the covariance matrices of the rank matrices through eigenvalues."""
    m = X.shape[1]; CX = np.cov(rank_matrix(X).T); CY = np.cov(rank_matrix(Y).T)
    w, V = np.linalg.eigh(CX); idx = np.argsort(w)[::-1]; w = w[idx]; V = V[:, idx]
    lx = w / np.trace(CX); ly = np.array([V[:, j] @ CY @ V[:, j] for j in range(m)]) / np.trace(CY)
    den = ((lx - 1 / m) ** 2).sum()
    if den < 1e-14: return 1.0
    return float(1 - min(1.0, ((lx - ly) ** 2).sum() / den))

def metric_U(X, Y):
    """Propensity-score utility U = (1/2n) sum (p_hat - 1/2)^2; I regressed linearly on all attributes plus two-way
    interactions (main effects only when m > 15, to avoid overfitting, as the paper cautions)."""
    n, m = X.shape; S = np.vstack([X, Y]).astype(float); S = (S - S.mean(0)) / (S.std(0) + 1e-12); cols = [S[:, j] for j in range(m)]
    if m <= 15: cols += [S[:, i] * S[:, j] for i in range(m) for j in range(i + 1, m)]
    F = np.column_stack([np.ones(2 * n)] + cols); I = np.r_[np.zeros(n), np.ones(n)]
    beta = np.linalg.lstsq(F, I, rcond=None)[0]; p = F @ beta; return float(np.mean((p - 0.5) ** 2))

def _orth(M):
    U, s, _ = np.linalg.svd(M - M.mean(0), full_matrices=False); return U[:, s > 1e-9 * s.max()]

def metric_CM3(X, Y):
    """CM3 = min_j CM2(X_-j, Y_-j), with X and Y each sorted by attribute j and CM2 = prod(1 - rho_i^2) over the
    canonical correlations between the two projections (Expression (2))."""
    m = X.shape[1]; best = 1.0
    for j in range(m):
        xs = np.delete(X[np.argsort(X[:, j], kind="stable")], j, axis=1); ys = np.delete(Y[np.argsort(Y[:, j], kind="stable")], j, axis=1)
        Qx, Qy = _orth(xs.astype(float)), _orth(ys.astype(float)); rho = np.clip(np.linalg.svd(Qx.T @ Qy, compute_uv=False), 0, 1)
        best = min(best, float(np.prod(1 - rho ** 2)))
    return best

def cpe(X, Y):
    """Correlation Preservation Error (Pearson), mean over all m^2 cells."""
    m = X.shape[1]; C0 = np.corrcoef(X.T); C1 = np.corrcoef(Y.T); return float(np.nansum(np.abs(C0 - C1)) / (m * m))

# ----------------------------------------------------------------------------- allocations (Ad-k and controls)
def spearman_corr(X):
    R = np.column_stack([stats.rankdata(X[:, j]) for j in range(X.shape[1])]); return np.corrcoef(R.T)

def importance(X, alpha=1.0, method="spearman"):
    """Composite attribute importance. Default is rank-based (Spearman), as in the paper; method='pearson' is the value-based variant."""
    C = np.abs(spearman_corr(X) if method == "spearman" else np.corrcoef(X.T)); np.fill_diagonal(C, 0); c = C.sum(1); g = X.var(0, ddof=1) / X.var(0, ddof=1).max()
    return alpha * (c / c.max() if c.max() > 0 else c) + (1 - alpha) * g

def tiers(s):
    m = len(s); ss = np.sort(s); lo, hi = ss[m // 3], ss[2 * m // 3]; return np.where(s >= hi, 0, np.where(s >= lo, 1, 2))   # 0 important, 1 mid, 2 low

def ks_from_tiers(t, kb, hi=0.6, lo=1.6): return np.array([max(2, int(round(hi * kb))), int(kb), int(round(lo * kb))])[t]

def alloc_adk(X, kb, alpha=1.0, hi=0.6, lo=1.6): return ks_from_tiers(tiers(importance(X, alpha)), kb, hi, lo)
def alloc_reverse(X, kb, alpha=1.0, hi=0.6, lo=1.6): return ks_from_tiers(2 - tiers(importance(X, alpha)), kb, hi, lo)
def alloc_random(X, kb, rng, alpha=1.0, hi=0.6, lo=1.6): return ks_from_tiers(rng.permutation(tiers(importance(X, alpha))), kb, hi, lo)
def alloc_cp(X, kb, tau=0.5, hi=0.6, lo=1.4):
    C = np.abs(spearman_corr(X)); np.fill_diagonal(C, 0); strong = (C > tau).any(1)
    return np.where(strong, max(2, int(round(hi * kb))), int(round(lo * kb)))
def mean_entropy(ks): return float(np.mean(np.log2(ks)))

# ----------------------------------------------------------------------------- entropy-balanced allocations
def _balanced_sizes(counts, kb, hi):
    """Block sizes (k_hi, k_mid=kb, k_lo) with the low-tier size chosen so that the mean of log2(k) equals log2(kb) as
    closely as integer sizes allow. counts = (n_important, n_mid, n_low)."""
    n0, n1, n2 = counts; khi = max(2, int(round(hi * kb)))
    if n2 == 0: return khi, kb, kb
    target = (n0 + n1 + n2) * np.log2(kb) - n0 * np.log2(khi) - n1 * np.log2(kb)
    cand = np.arange(kb, 12 * kb + 1); err = np.abs(n2 * np.log2(cand) - target); klo = int(cand[np.argmin(err)])
    return khi, kb, klo

def alloc_balanced(X, kb, hi=0.6, mode="adk", rng=None, alpha=1.0):
    """mode: 'adk' = smallest blocks on the MOST important attributes; 'reverse' = on the LEAST important; 'random' = random
    attributes. All three use the same multiset of block sizes, hence the same mean entropy, which equals that of uniform kb."""
    s = importance(X, alpha); m = len(s); order = np.argsort(-s, kind="stable"); t = tiers(s); counts = (int((t == 0).sum()), int((t == 1).sum()), int((t == 2).sum()))
    khi, kmid, klo = _balanced_sizes(counts, kb, hi); sizes = np.array([khi] * counts[0] + [kmid] * counts[1] + [klo] * counts[2])   # sorted: important first
    ks = np.empty(m, dtype=int)
    if mode == "adk": ks[order] = sizes
    elif mode == "reverse": ks[order] = sizes[::-1]
    else: ks[order] = rng.permutation(sizes)
    return ks

def alloc_cp_balanced(X, kb, hi=0.6, tau=0.5):
    C = np.abs(spearman_corr(X)); np.fill_diagonal(C, 0); strong = (C > tau).any(1); ns = int(strong.sum()); m = len(strong)
    khi = max(2, int(round(hi * kb)))
    if ns in (0, m): return np.full(m, kb)
    target = m * np.log2(kb) - ns * np.log2(khi); cand = np.arange(kb, 40 * kb + 1); klo = int(cand[np.argmin(np.abs((m - ns) * np.log2(cand) - target))])
    return np.where(strong, khi, klo)
