"""Evaluation of the violation probability

    V(x) = P( max_{i=1..K} sum_j z_ij^2 x_j^2 > RHS ).

Method. With z_ij = MEAN_j + sqrt(0.5) eta_j + sqrt(0.5) e_ij, the K rows are
conditionally i.i.d. given eta = (eta_1, ..., eta_n). Hence

    V(x) = E_eta[ 1 - (1 - p(eta))^K ],
    p(eta) = P( sum_j lam_j (E_j + d_j)^2 > RHS ),  E ~ N(0, I_n),

with lam_j = x_j^2 / 2 and d_j = (MEAN_j + sqrt(0.5) eta_j) / sqrt(0.5).
p(eta) is the upper tail of a weighted noncentral chi-square variable and is
computed by the Lugannani-Rice saddlepoint approximation (on the log scale,
so that probabilities far below machine precision are representable).
The outer expectation over eta (n-dimensional) is computed by importance
sampling from a defensive mixture of scaled standard normals.
The accuracy is checked against crude Monte Carlo in validate_violation.py.
"""
import numpy as np
from scipy.special import erfcx

from config import N_VARS, N_ROWS, RHS, MEAN

SQRT_HALF = np.sqrt(0.5)


def log_tail_noncentral(lam, d2, q):
    """log P( sum_j lam_j (E_j + d_j)^2 > q ) for each row of d2 (shape (M, n)).

    Lugannani-Rice: P ~ 1 - Phi(w) + phi(w) (1/u - 1/w), where t solves K'(t) = q,
    w = sign(t) sqrt(2 (t q - K(t))), u = t sqrt(K''(t)), and K is the cumulant
    generating function K(t) = sum_j [ -0.5 log(1 - 2 lam_j t) + lam_j d_j^2 t / (1 - 2 lam_j t) ].
    """
    M = d2.shape[0]
    L = lam[None, :]
    hi = np.full(M, (1 - 1e-12) / (2 * lam.max()))
    lo = np.full(M, -1e4 / lam.min())
    for _ in range(55):                       # bisection on K'(t) = q (K' is increasing)
        mid = 0.5 * (lo + hi)
        a = 1 - 2 * L * mid[:, None]
        f = (L / a + L * d2 / a ** 2).sum(1) - q
        lo = np.where(f < 0, mid, lo)
        hi = np.where(f >= 0, mid, hi)
    t = 0.5 * (lo + hi)
    for _ in range(4):                        # safeguarded Newton refinement
        a = 1 - 2 * L * t[:, None]
        f = (L / a + L * d2 / a ** 2).sum(1) - q
        fp = (2 * L ** 2 / a ** 2 + 4 * L ** 2 * d2 / a ** 3).sum(1)
        t = np.clip(t - f / fp, lo, hi)
    a = 1 - 2 * L * t[:, None]
    Kt = (-0.5 * np.log(a) + L * d2 * t[:, None] / a).sum(1)
    K2 = (2 * L ** 2 / a ** 2 + 4 * L ** 2 * d2 / a ** 3).sum(1)
    w = np.sign(t) * np.sqrt(np.maximum(2 * (t * q - Kt), 0.0))
    u = t * np.sqrt(K2)
    out = np.full(M, np.log(0.5))             # w ~ 0: q at the saddlepoint mean
    ok = np.abs(w) > 1e-4
    wb, ub = w[ok], u[ok]
    mills = np.sqrt(np.pi / 2) * erfcx(wb / np.sqrt(2))     # (1 - Phi(w)) / phi(w)
    corr = np.maximum(mills + 1 / ub - 1 / wb, 1e-300)
    out[ok] = -0.5 * wb ** 2 - 0.5 * np.log(2 * np.pi) + np.log(corr)
    return np.minimum(out, 0.0)


class ViolationEvaluator:
    """Estimator of V(x). The outer importance-sampling sample is drawn once
    (seed `seed`) and reused for every x, so the estimator is deterministic."""

    def __init__(self, num_outer, seed, scales=(1.0, 1.5, 2.0, 2.5, 3.0)):
        rng = np.random.default_rng(seed)
        n = N_VARS
        sc = np.asarray(scales)[rng.integers(0, len(scales), num_outer)]
        eta = rng.standard_normal((num_outer, n)) * sc[:, None]
        r2 = (eta ** 2).sum(1)
        mix = sum(np.exp(-0.5 * r2 / g ** 2) / g ** n for g in scales) / len(scales)
        self.log_weight = -0.5 * r2 - np.log(mix)            # standard normal density / proposal density
        self.d2 = ((MEAN[None, :] + SQRT_HALF * eta) / SQRT_HALF) ** 2

    def log_violation(self, x):
        """Returns (log V(x), relative standard error of the estimate)."""
        x = np.asarray(x, dtype=float)
        if np.all(x == 0):
            return -np.inf, 0.0
        x = np.maximum(x, 1e-300)
        lam = 0.5 * x ** 2
        lp = log_tail_noncentral(lam, self.d2, RHS)
        p = np.exp(lp)
        K = N_ROWS
        # log(1 - (1 - p)^K), accurate for tiny p
        lf = np.where(p < 1e-8,
                      np.log(K) + lp + np.log1p(-0.5 * (K - 1) * np.minimum(p, 1e-8)),
                      np.log(np.maximum(-np.expm1(K * np.log1p(-np.minimum(p, 1 - 1e-16))), 1e-300)))
        lt = self.log_weight + lf
        m = lt.max()
        t = np.exp(lt - m)
        mean = t.mean()
        rel_se = t.std(ddof=1) / np.sqrt(t.size) / mean
        return m + np.log(mean), rel_se
