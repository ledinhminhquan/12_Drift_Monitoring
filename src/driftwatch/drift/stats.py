"""Statistical primitives for the drift-detector battery — pure numpy + stdlib.

Everything here is self-contained (no scipy dependency) so the whole battery runs
offline and deterministically:

* :func:`ks_2samp` — two-sample Kolmogorov–Smirnov statistic + asymptotic p-value.
* :func:`chi_square_test` — two-sample chi-square over categorical counts, with a
  pure-python regularized incomplete-gamma survival function for the p-value.
* :func:`psi` — Population Stability Index with the conventional 0.1 / 0.25 bands.
* :func:`mmd2_rbf`, :func:`median_bandwidth`, :func:`mmd_permutation_test` — the RBF
  Maximum Mean Discrepancy two-sample test (the multivariate / embedding detector).
* :func:`correct_pvalues` — Bonferroni / Benjamini–Hochberg multiple-testing control.

The implementations follow standard references (Numerical Recipes for the KS p-value
and the incomplete gamma; Gretton et al. 2012 for MMD). They favour clarity and
robustness over micro-optimisation; the kernel detector caps the sample size
(``DriftConfig.mmd_sample``) to keep the O(n^2) Gram matrix small.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Kolmogorov–Smirnov two-sample test
# ─────────────────────────────────────────────────────────────────────────────

def _ks_pvalue(d: float, n: int, m: int) -> float:
    """Asymptotic KS p-value (Numerical Recipes ``probks``)."""
    if n == 0 or m == 0:
        return 1.0
    en = math.sqrt(n * m / float(n + m))
    lam = (en + 0.12 + 0.11 / en) * d
    if lam <= 0:
        return 1.0
    s = 0.0
    fac = 2.0
    prev = 0.0
    for k in range(1, 101):
        term = fac * math.exp(-2.0 * lam * lam * k * k)
        s += term if (k % 2 == 1) else -term
        if abs(term) <= 1e-10 * prev or abs(term) <= 1e-12:
            break
        prev = abs(term)
        # alternate sign handled above via parity
        fac = 2.0
    return float(min(1.0, max(0.0, s)))


def ks_2samp(x: Sequence[float], y: Sequence[float]) -> Tuple[float, float]:
    """Two-sample KS: returns (D statistic, p-value). Pure numpy."""
    a = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=np.float64)
    b = np.asarray([v for v in y if v is not None and np.isfinite(v)], dtype=np.float64)
    n, m = a.size, b.size
    if n == 0 or m == 0:
        return 0.0, 1.0
    a.sort()
    b.sort()
    allv = np.concatenate([a, b])
    allv.sort(kind="mergesort")
    cdf_a = np.searchsorted(a, allv, side="right") / n
    cdf_b = np.searchsorted(b, allv, side="right") / m
    d = float(np.max(np.abs(cdf_a - cdf_b)))
    return d, _ks_pvalue(d, n, m)


# ─────────────────────────────────────────────────────────────────────────────
# Regularized incomplete gamma (for the chi-square survival function)
# ─────────────────────────────────────────────────────────────────────────────

def _gammq(a: float, x: float) -> float:
    """Upper regularized incomplete gamma Q(a, x) = 1 - P(a, x)."""
    if x < 0 or a <= 0:
        return 1.0
    if x == 0:
        return 1.0
    if x < a + 1.0:
        # series representation for P(a,x), then Q = 1 - P
        ap = a
        s = 1.0 / a
        delv = s
        for _ in range(1000):
            ap += 1.0
            delv *= x / ap
            s += delv
            if abs(delv) < abs(s) * 1e-12:
                break
        gln = math.lgamma(a)
        return float(max(0.0, 1.0 - s * math.exp(-x + a * math.log(x) - gln)))
    # continued fraction for Q(a,x)
    gln = math.lgamma(a)
    b = x + 1.0 - a
    c = 1.0 / 1e-30
    d = 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-30:
            d = 1e-30
        c = b + an / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delv = d * c
        h *= delv
        if abs(delv - 1.0) < 1e-12:
            break
    return float(max(0.0, min(1.0, math.exp(-x + a * math.log(x) - gln) * h)))


def chi2_sf(stat: float, dof: int) -> float:
    """Chi-square survival function P(X > stat) for ``dof`` degrees of freedom."""
    if dof <= 0:
        return 1.0
    return _gammq(dof / 2.0, stat / 2.0)


def chi_square_test(counts_a: Sequence[float], counts_b: Sequence[float]) -> Tuple[float, float, int]:
    """Two-sample chi-square over aligned category counts.

    Builds the 2xK contingency table of (reference, current) counts and returns
    (chi2 statistic, p-value, dof). Categories with zero total are dropped.
    """
    a = np.asarray(counts_a, dtype=np.float64)
    b = np.asarray(counts_b, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        return 0.0, 1.0, 0
    keep = (a + b) > 0
    a, b = a[keep], b[keep]
    k = a.size
    if k < 2:
        return 0.0, 1.0, 0
    na, nb = a.sum(), b.sum()
    if na == 0 or nb == 0:
        return 0.0, 1.0, 0
    total = na + nb
    chi2 = 0.0
    for i in range(k):
        col = a[i] + b[i]
        exp_a = na * col / total
        exp_b = nb * col / total
        if exp_a > 0:
            chi2 += (a[i] - exp_a) ** 2 / exp_a
        if exp_b > 0:
            chi2 += (b[i] - exp_b) ** 2 / exp_b
    dof = k - 1
    return float(chi2), float(chi2_sf(chi2, dof)), dof


# ─────────────────────────────────────────────────────────────────────────────
# Population Stability Index
# ─────────────────────────────────────────────────────────────────────────────

def psi(expected: Sequence[float], actual: Sequence[float], bins: int = 10) -> float:
    """Population Stability Index between two continuous samples.

    Bins by the *expected* (reference) quantiles, then sums
    ``(a% - e%) * ln(a% / e%)`` with a small epsilon to avoid div-by-zero.
    Convention: < 0.1 no shift · 0.1–0.25 moderate · > 0.25 major.
    """
    e = np.asarray([v for v in expected if v is not None and np.isfinite(v)], dtype=np.float64)
    a = np.asarray([v for v in actual if v is not None and np.isfinite(v)], dtype=np.float64)
    if e.size == 0 or a.size == 0:
        return 0.0
    qs = np.linspace(0, 100, bins + 1)
    edges = np.percentile(e, qs)
    edges[0], edges[-1] = -np.inf, np.inf
    # collapse duplicate edges (low-variance features)
    edges = np.unique(edges)
    if edges.size < 3:
        return 0.0
    e_hist, _ = np.histogram(e, bins=edges)
    a_hist, _ = np.histogram(a, bins=edges)
    eps = 1e-6
    e_pct = e_hist / max(1, e.size) + eps
    a_pct = a_hist / max(1, a.size) + eps
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def psi_band(value: float, moderate: float = 0.10, major: float = 0.25) -> str:
    if value >= major:
        return "major"
    if value >= moderate:
        return "moderate"
    return "none"


# ─────────────────────────────────────────────────────────────────────────────
# Maximum Mean Discrepancy (RBF kernel two-sample test)
# ─────────────────────────────────────────────────────────────────────────────

def _pairwise_sq_dists(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    xx = np.sum(X * X, axis=1)[:, None]
    yy = np.sum(Y * Y, axis=1)[None, :]
    d = xx + yy - 2.0 * (X @ Y.T)
    return np.maximum(d, 0.0)


def median_bandwidth(X: np.ndarray, Y: np.ndarray) -> float:
    """Median-heuristic RBF bandwidth (sigma) from the pooled pairwise distances."""
    Z = np.vstack([X, Y])
    n = Z.shape[0]
    if n > 200:  # subsample for the median estimate
        idx = np.linspace(0, n - 1, 200).astype(int)
        Z = Z[idx]
    d2 = _pairwise_sq_dists(Z, Z)
    iu = np.triu_indices(d2.shape[0], k=1)
    med = np.median(d2[iu]) if iu[0].size else 1.0
    sigma = math.sqrt(max(med, 1e-12) / 2.0)
    return float(max(sigma, 1e-6))


def mmd2_rbf(X: np.ndarray, Y: np.ndarray, gamma: float) -> float:
    """Biased MMD^2 estimate with RBF kernel k(a,b)=exp(-gamma*||a-b||^2)."""
    Kxx = np.exp(-gamma * _pairwise_sq_dists(X, X))
    Kyy = np.exp(-gamma * _pairwise_sq_dists(Y, Y))
    Kxy = np.exp(-gamma * _pairwise_sq_dists(X, Y))
    return float(Kxx.mean() + Kyy.mean() - 2.0 * Kxy.mean())


def _mmd2_from_K(K: np.ndarray, ix: np.ndarray, iy: np.ndarray) -> float:
    """Biased MMD^2 from a precomputed full kernel matrix and the two index sets."""
    Kxx = K[np.ix_(ix, ix)]
    Kyy = K[np.ix_(iy, iy)]
    Kxy = K[np.ix_(ix, iy)]
    return float(Kxx.mean() + Kyy.mean() - 2.0 * Kxy.mean())


def mmd_permutation_test(X: np.ndarray, Y: np.ndarray, n_permutations: int = 100,
                         seed: int = 42) -> Dict[str, float]:
    """RBF-MMD two-sample permutation test.

    Returns ``{mmd2, p_value, distance, n_permutations}`` where ``p_value`` is the
    permutation estimate ``(#perm >= observed + 1) / (n_permutations + 1)`` and
    ``distance`` is sqrt(max(mmd2, 0)) for reporting an effect size. The full pooled
    kernel matrix is computed **once**; each permutation is a cheap index re-slice.
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    if Y.ndim == 1:
        Y = Y[:, None]
    if X.shape[0] < 2 or Y.shape[0] < 2:
        return {"mmd2": 0.0, "p_value": 1.0, "distance": 0.0, "n_permutations": 0}
    gamma = 1.0 / (2.0 * median_bandwidth(X, Y) ** 2)
    Z = np.vstack([X, Y])
    n = X.shape[0]
    N = Z.shape[0]
    K = np.exp(-gamma * _pairwise_sq_dists(Z, Z))   # full kernel computed ONCE
    idx_x = np.arange(n)
    idx_y = np.arange(n, N)
    observed = _mmd2_from_K(K, idx_x, idx_y)
    rng = np.random.RandomState(seed)
    count = 0
    for _ in range(n_permutations):
        perm = rng.permutation(N)
        if _mmd2_from_K(K, perm[:n], perm[n:]) >= observed:
            count += 1
    p = (count + 1) / (n_permutations + 1)
    return {"mmd2": float(observed), "p_value": float(p),
            "distance": float(math.sqrt(max(observed, 0.0))),
            "n_permutations": int(n_permutations)}


# ─────────────────────────────────────────────────────────────────────────────
# Multiple-testing correction
# ─────────────────────────────────────────────────────────────────────────────

def correct_pvalues(pvalues: Sequence[float], method: str = "bonferroni",
                    alpha: float = 0.05) -> Dict[str, object]:
    """Correct a family of p-values. Returns reject flags + the adjusted p-values."""
    p = np.asarray(list(pvalues), dtype=np.float64)
    n = p.size
    if n == 0:
        return {"reject": [], "adjusted": [], "method": method, "alpha": alpha}
    method = (method or "none").lower()
    if method == "bonferroni":
        adj = np.minimum(p * n, 1.0)
        reject = adj < alpha
    elif method in ("fdr_bh", "bh", "fdr"):
        order = np.argsort(p)
        ranked = p[order]
        adj_sorted = np.minimum.accumulate((ranked * n / (np.arange(n) + 1))[::-1])[::-1]
        adj_sorted = np.minimum(adj_sorted, 1.0)
        adj = np.empty_like(adj_sorted)
        adj[order] = adj_sorted
        reject = adj < alpha
    else:  # no correction
        adj = p.copy()
        reject = adj < alpha
    return {"reject": [bool(x) for x in reject], "adjusted": [float(x) for x in adj],
            "method": method, "alpha": float(alpha)}


# ─────────────────────────────────────────────────────────────────────────────
# Page–Hinkley change detector (concept drift on a streaming error signal)
# ─────────────────────────────────────────────────────────────────────────────

class PageHinkley:
    """One-sided Page–Hinkley test for an increase in a streamed scalar (e.g. error).

    Tracks the cumulative running mean ``x_mean`` and the cumulative deviation
    ``m_t = Σ (x_t - x_mean - delta)``; with ``M_t = min(m_t)`` it flags a change the
    first step ``m_t - M_t > lambda`` (after a ``min_instances`` warm-up). ``delta`` is
    the allowed magnitude of change (tolerance). See Page (1954); the convention
    matches `river`'s ``PageHinkley`` (upward mode). Calibrate ``lambda`` to the window
    size — the no-drift excursion of the cumulative sum grows ~sqrt(window).
    """

    def __init__(self, delta: float = 0.005, lambda_: float = 10.0, min_instances: int = 30):
        self.delta = float(delta)
        self.lambda_ = float(lambda_)
        self.min_instances = int(min_instances)
        self.reset()

    def reset(self) -> None:
        self.n = 0
        self.x_mean = 0.0
        self.m_t = 0.0
        self.m_min = 0.0
        self.changed = False
        self.change_index: Optional[int] = None

    def update(self, x: float) -> bool:
        """Feed one observation; returns True the first step a change is detected."""
        self.n += 1
        self.x_mean += (x - self.x_mean) / self.n
        # cumulative deviation above the running mean minus tolerance
        self.m_t += (x - self.x_mean - self.delta)
        self.m_min = min(self.m_min, self.m_t)
        if self.n >= self.min_instances and (self.m_t - self.m_min) > self.lambda_ and not self.changed:
            self.changed = True
            self.change_index = self.n
        return self.changed

    def run(self, stream: Sequence[float]) -> Dict[str, object]:
        """Feed a whole stream; returns {changed, change_index, n, ph_stat}."""
        self.reset()
        for x in stream:
            if self.update(float(x)):
                break
        return {"changed": bool(self.changed), "change_index": self.change_index,
                "n": self.n, "ph_stat": round(self.m_t - self.m_min, 6)}


__all__ = ["ks_2samp", "chi_square_test", "chi2_sf", "psi", "psi_band",
           "mmd2_rbf", "median_bandwidth", "mmd_permutation_test",
           "correct_pvalues", "PageHinkley"]
