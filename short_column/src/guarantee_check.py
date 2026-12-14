"""Check for which risk levels eps and sample sizes N the feasibility guarantee of
the decision-scaled SA holds.

Let F(a) = {x : V(x) <= a}, and let X be the decision set. For s >= 1, the set of
all x in X with V(x / s) <= a is X ∩ s F(a) (gamma = 1). For s given by
problem.choose_s with s > 1, eps^((1 + delta) / s^alpha) = eps_bar(N, beta), and
the first inclusion of the asymptotic scaling property at the risk level eps is

    X ∩ s F(eps_bar(N, beta))  ⊆  X ∩ F(eps).                                (*)

The solution of the decision-scaled SA belongs to the left-hand side of (*)
with probability at least 1 - beta (feasibility guarantee of the classical SA,
applied to the scaled scenario program). Hence, if (*) holds, then the solution
of the decision-scaled SA satisfies V(x_hat) <= eps with probability at least
1 - beta. Inclusion (*) holds if and only if

    sup_V = sup { V(x) : x in X, V(x / s) <= eps_bar(N, beta) }  <=  eps.

Method. V is nonincreasing in x_w and in x_h. Hence, for a given x_w, the
pairs (x_w, x_h) in X ∩ s F(a) are those with x_h >= h(x_w), where

    h(x_w) = max( XH_LO, s * h_a(x_w / s) )

and h_a(w) is the solution h of V((w, h)) = a (root finding with brentq).
Therefore sup_V is the maximum of V((x_w, h(x_w))) over XW_LO <= x_w <= XW_HI.
The maximum is computed on a uniform grid of N_XW values of x_w, followed by a
bounded scalar maximization between the two grid points adjacent to the best
grid point. V is evaluated by violation.log_violation.

If s = 1, the decision-scaled SA is the classical SA, eps >= eps_bar(N, beta),
and the feasibility guarantee of the classical SA applies.

Output: results/guarantee.csv, one row per (eps, N):
  s, eps_bar      parameter s and eps_bar(N, beta)
  sup_V           the supremum above (empty if s = 1)
  sup_V_over_eps  sup_V / eps (empty if s = 1)
  x_w, x_h        maximizer (empty if s = 1)
  guaranteed      1 if s = 1 or sup_V <= eps, and 0 otherwise
"""
import csv
import os

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from config import EPSILONS, N_GRID, XW_LO, XW_HI, XH_LO
from problem import choose_s
from violation import log_violation

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "guarantee.csv")
N_XW = 201              # number of grid values of x_w
H_BRACKET = (-2.0, 8.0)  # V((w, h)) is about 1 at h = -2 and below 1e-300 at h = 8


def h_level(w, log_a):
    """Solution h of log V((w, h)) = log_a."""
    return brentq(lambda h: log_violation(np.array([w, h])) - log_a, *H_BRACKET, xtol=1e-13)


def worst_log_v(xw, s, log_a):
    """log V at the point of X ∩ s F(a) with the given x_w and the smallest x_h."""
    xh = max(XH_LO, s * h_level(xw / s, log_a))
    return log_violation(np.array([xw, xh])), xh


def sup_log_v(s, log_a):
    """Maximum of worst_log_v over x_w in [XW_LO, XW_HI]. Returns (log sup_V, x_w, x_h)."""
    grid = np.linspace(XW_LO, XW_HI, N_XW)
    values = np.array([worst_log_v(xw, s, log_a)[0] for xw in grid])
    k = int(np.argmax(values))
    lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, N_XW - 1)]
    res = minimize_scalar(lambda xw: -worst_log_v(xw, s, log_a)[0], bounds=(lo, hi), method="bounded",
                          options={"xatol": 1e-10})
    xw = float(res.x) if -res.fun > values[k] else float(grid[k])
    lv, xh = worst_log_v(xw, s, log_a)
    return lv, xw, xh


def main():
    rows = []
    for eps in EPSILONS:
        for N in N_GRID[eps]:
            s, eb = choose_s(N, eps)
            if s == 1.0:
                rows.append({"eps": eps, "N": N, "s": s, "eps_bar": eb, "sup_V": "", "sup_V_over_eps": "",
                             "x_w": "", "x_h": "", "guaranteed": 1})
            else:
                lv, xw, xh = sup_log_v(s, np.log(eb))
                sup_v = float(np.exp(lv))
                rows.append({"eps": eps, "N": N, "s": s, "eps_bar": eb, "sup_V": sup_v,
                             "sup_V_over_eps": sup_v / eps, "x_w": xw, "x_h": xh,
                             "guaranteed": int(sup_v <= eps)})
            r = rows[-1]
            print(f"eps={eps:g}  N={N:>8d}  s={s:.4f}  sup_V/eps={r['sup_V_over_eps'] if s > 1 else '-':<22}"
                  f"  guaranteed={r['guaranteed']}", flush=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
