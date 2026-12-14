"""Check the violation-probability evaluation of violation.py.

(a) Against crude Monte Carlo with N_MC samples at designs for which violation.py
    gives V = 1e-3, 1e-4, 1e-5.
(b) Against adaptive quadrature (scipy.integrate.quad, applied to the integrand
    rescaled by its maximum) at designs with x_h = 0.1, 0.3, 0.6, 1.0, 1.5, for
    which V ranges from about 0.4 to about 3e-18.
Output: results/validation_violation.csv
"""
import csv
import os
import time

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import log_ndtr

from config import XW_LO, LOG_A, LOG_B, VALIDATION_SEED
from problem import sample_z, g_scaled
from violation import log_violation, M1, M2, S1, SLOPE, SD2, U_LOWER

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "validation_violation.csv")
N_MC = 100_000_000
BATCH = 2_000_000


def log_violation_quad(x):
    xw, xh = x
    c1, c2 = xw + 2 * xh, 2 * xw + 2 * xh
    t = c1 - LOG_A
    u0 = (t - M1) / S1

    def log_f(u):
        z1 = M1 + S1 * u
        gap = -np.expm1(min(z1 - t, 0.0))
        if gap <= 0:
            return -0.5 * u * u - 0.5 * np.log(2 * np.pi)
        tau = 0.5 * (c2 + np.log(gap) - LOG_B)
        return -0.5 * u * u - 0.5 * np.log(2 * np.pi) + log_ndtr(-(tau - (M2 + SLOPE * u)) / SD2)

    grid = np.linspace(U_LOWER, u0, 2001)
    m = max(log_f(u) for u in grid)
    val, _ = quad(lambda u: np.exp(log_f(u) - m), U_LOWER, u0, limit=500, epsabs=0, epsrel=1e-10,
                  points=[grid[int(np.argmax([log_f(u) for u in grid]))]])
    return float(np.logaddexp(log_ndtr(-u0), m + np.log(val)))


def x_for_target(target):
    """Design with x_w = XW_LO (as at the optimum) and V(x) = target."""
    xh = brentq(lambda h: log_violation(np.array([XW_LO, h])) - np.log(target), -0.5, 5.0, xtol=1e-14)
    return np.array([XW_LO, xh])


def main():
    rows = []
    # (a) crude Monte Carlo
    rng = np.random.default_rng(VALIDATION_SEED)
    xs = [(tg, x_for_target(tg)) for tg in [1e-3, 1e-4, 1e-5]]
    counts = np.zeros(len(xs))
    t0 = time.time()
    for _ in range(N_MC // BATCH):
        z = sample_z(BATCH, rng)
        for k, (_, x) in enumerate(xs):
            counts[k] += (g_scaled(x, z) > 0).sum()
    print(f"crude MC done in {time.time() - t0:.0f}s", flush=True)
    for k, (tg, x) in enumerate(xs):
        v = np.exp(log_violation(x))
        p = counts[k] / N_MC
        rows.append({"check": "crude_MC", "target": tg, "x_w": x[0], "x_h": x[1], "V_integration": v,
                     "V_reference": p, "reference_rel_se": np.sqrt((1 - p) / (N_MC * p)),
                     "relative_difference": v / p - 1, "reference_detail": f"{int(counts[k])} hits in {N_MC}"})
    # (b) adaptive quadrature
    for xh in [0.1, 0.3, 0.6, 1.0, 1.5]:
        x = np.array([XW_LO, xh])
        lv, lq = log_violation(x), log_violation_quad(x)
        rows.append({"check": "quad", "target": np.nan, "x_w": x[0], "x_h": x[1], "V_integration": np.exp(lv),
                     "V_reference": np.exp(lq), "reference_rel_se": np.nan,
                     "relative_difference": np.expm1(lv - lq), "reference_detail": "scipy.integrate.quad"})
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['check']:8s} x_h={r['x_h']:.4f}  V={r['V_integration']:.4e}  ref={r['V_reference']:.4e}  "
              f"rel diff={r['relative_difference']:+.2e}  ({r['reference_detail']})")


if __name__ == "__main__":
    main()
