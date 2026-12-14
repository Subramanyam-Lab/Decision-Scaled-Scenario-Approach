"""Check for which risk levels eps and sample sizes N the feasibility guarantee of
the decision-scaled SA holds.

Let F(a) = {x : V(x) <= a}, and let X = [0, U]^n be the decision set. For s >= 1,
the set of all x in X with V(s x) <= a is X ∩ s^(-1) F(a) (gamma = -1). For s
given by problem.choose_s with s > 1, eps^((1 + delta) / s^alpha) = eps_bar(N, beta),
and the first inclusion of the asymptotic scaling property at the risk level
eps is

    X ∩ s^(-1) F(eps_bar(N, beta))  ⊆  X ∩ F(eps).                           (*)

The solution of the decision-scaled SA belongs to the left-hand side of (*)
with probability at least 1 - beta (feasibility guarantee of the classical SA,
applied to the scaled scenario program). Hence, if (*) holds, then the solution
of the decision-scaled SA satisfies V(x_hat) <= eps with probability at least
1 - beta. Inclusion (*) holds if and only if

    sup_V = sup { V(x) : x in X, V(s x) <= eps_bar(N, beta) }  <=  eps.

Method. Write x = (sqrt(RHS) / t) d with a direction d (d >= 0, ||d|| = 1) and
t > 0, and let v_d(t) = V((sqrt(RHS) / t) d), which is nonincreasing in t. For a
given d, the condition V(s x) <= a reads v_d(t / s) <= a, that is, t >= s t_a(d)
with v_d(t_a(d)) = a. Hence the supremum of V over the points of X ∩ s^(-1) F(a)
with direction d is v_d(s t_a(d)), and sup_V is the maximum of v_d(s t_a(d))
over the directions d. (The bound x_j <= U is inactive at all points
considered, which the code asserts.)

  1. Profiles. For every direction d of a finite set, log v_d(t) is evaluated
     with the estimator in violation.py at the values t of T_GRID and
     interpolated in t by a monotone cubic (PCHIP). The interpolant gives
     t_a(d) and v_d(s t_a(d)) for every (eps, N).
  2. Directions. The set consists of (i) N_FIXED fixed directions (coordinate
     directions, pairs of coordinates at five angles, the diagonal) and N_RANDOM
     random directions, and (ii) in each of two refinement rounds, N_PERTURB
     random perturbations of every direction that is the best one for some
     (eps, N) so far (multiplicative lognormal perturbations with standard
     deviations 0.3 and 0.1). Every component of a direction is at least
     D_MIN before normalization, because the estimator in violation.py requires
     positive components. V is continuous, so that this restriction does not
     change the supremum.
  3. For every (eps, N), t_a(d) is recomputed for the best direction by root
     finding on the estimator itself (brentq), and sup_V is reported as the
     value of the estimator at the resulting point.

The result is the maximum over a finite set of directions of an estimate of V,
not a certified supremum.

If s = 1, the decision-scaled SA is the classical SA, eps >= eps_bar(N, beta),
and the feasibility guarantee of the classical SA applies.

Output: results/guarantee.csv, one row per (eps, N):
  s, eps_bar       parameter s and eps_bar(N, beta)
  sup_V            the maximum above (empty if s = 1)
  sup_V_over_eps   sup_V / eps (empty if s = 1)
  V_rel_se         relative standard error of the estimate sup_V
  x1, ..., xn      maximizer
  directions       number of directions examined
  guaranteed       1 if s = 1 or sup_V <= eps, and 0 otherwise

Usage:  python guarantee_check.py [--workers 2]
"""
import argparse
import csv
import os
import time
from multiprocessing import Pool

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

from config import (N_VARS, RHS, UPPER, EPSILONS, N_GRID, IS_SEED, IS_OUTER_SAMPLES,
                    GUARANTEE_SEED)
from problem import choose_s
from violation import ViolationEvaluator

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "guarantee.csv")
T_GRID = np.linspace(1.0, 6.6, 57)      # values of t = sqrt(RHS) / ||x|| of the profiles
D_MIN = 0.01                            # smallest component of a direction before normalization
N_RANDOM = 150                          # random directions of the initial set
N_PERTURB = 40                          # perturbations per best direction and refinement round
PERTURB_SD = (0.3, 0.1)                 # standard deviations of the two refinement rounds

_EVAL = None


def _init_worker():
    global _EVAL
    _EVAL = ViolationEvaluator(IS_OUTER_SAMPLES, IS_SEED)


def normalize(d):
    d = np.maximum(np.asarray(d, dtype=float), D_MIN)
    return d / np.linalg.norm(d)


def fixed_directions():
    out = [np.eye(N_VARS)[j] for j in range(N_VARS)]
    for i in range(N_VARS):
        for j in range(i + 1, N_VARS):
            for frac in (0.1, 0.25, 0.5, 0.75, 0.9):
                d = np.zeros(N_VARS)
                d[i], d[j] = np.cos(frac * np.pi / 2), np.sin(frac * np.pi / 2)
                out.append(d)
    out.append(np.ones(N_VARS))
    return [normalize(d) for d in out]


def random_directions(rng):
    out = []
    for _ in range(N_RANDOM):
        power = rng.choice([1.0, 3.0])       # power 3 gives directions close to the coordinate directions
        out.append(normalize(np.abs(rng.standard_normal(N_VARS)) ** power))
    return out


def profile(d):
    """log v_d(t) at the values t of T_GRID."""
    return np.array([_EVAL.log_violation(np.sqrt(RHS) / t * d)[0] for t in T_GRID])


def worst_from_profile(logv, s, log_a):
    """log v_d(s t_a(d)) from the interpolated profile."""
    if not (logv[0] > log_a and np.all(np.diff(logv) < 0)):
        raise RuntimeError("profile does not cover the level or is not decreasing")
    f = PchipInterpolator(T_GRID, logv)
    t_a = brentq(lambda t: f(t) - log_a, T_GRID[0], T_GRID[-1], xtol=1e-12)
    if s * t_a > T_GRID[-1]:
        raise RuntimeError("T_GRID is too short")
    return float(f(s * t_a))


def worst_direct(d, s, log_a):
    """v_d(s t_a(d)) by root finding on the estimator. Returns (log V, rel. se, x)."""
    t_a = brentq(lambda t: _EVAL.log_violation(np.sqrt(RHS) / t * d)[0] - log_a,
                 T_GRID[0], T_GRID[-1], xtol=1e-10)
    x = np.sqrt(RHS) / (s * t_a) * d
    assert np.all(s * x <= UPPER), "the bound x_j <= U is active"
    lv, se = _EVAL.log_violation(x)
    return lv, se, x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    cases = []
    for eps in EPSILONS:
        for N in N_GRID[eps]:
            s, eb = choose_s(N, eps)
            cases.append((eps, N, s, eb))
    scaled = [c for c in cases if c[2] > 1.0]
    rng = np.random.default_rng(GUARANTEE_SEED)
    t0 = time.time()
    with Pool(a.workers, initializer=_init_worker) as pool:
        dirs = fixed_directions()
        n_fixed = len(dirs)
        dirs += random_directions(rng)
        profiles = pool.map(profile, dirs)
        print(f"{len(dirs)} directions ({n_fixed} fixed)  elapsed {time.time() - t0:.0f}s", flush=True)

        def best():
            vals = np.array([[worst_from_profile(p, s, np.log(eb)) for p in profiles]
                             for (_, _, s, eb) in scaled])
            return vals.argmax(axis=1), vals.max(axis=1)

        for sd in PERTURB_SD:
            new = [normalize(dirs[k] * np.exp(sd * rng.standard_normal(N_VARS)))
                   for k in sorted(set(best()[0].tolist())) for _ in range(N_PERTURB)]
            profiles += pool.map(profile, new)
            dirs += new
            print(f"{len(dirs)} directions after refinement with sd {sd}  elapsed {time.time() - t0:.0f}s",
                  flush=True)
        arg, val = best()
        direct = pool.starmap(worst_direct, [(dirs[k], s, np.log(eb))
                                             for k, (_, _, s, eb) in zip(arg, scaled)])
    rows, it = [], iter(zip(val, direct))
    for eps, N, s, eb in cases:
        row = {"eps": eps, "N": N, "s": s, "eps_bar": eb, "sup_V": "", "sup_V_over_eps": "", "V_rel_se": "",
               **{f"x{j + 1}": "" for j in range(N_VARS)}, "directions": "", "guaranteed": 1}
        if s > 1.0:
            lv_interp, (lv, se, x) = next(it)
            sup_v = float(np.exp(lv))
            row.update({"sup_V": sup_v, "sup_V_over_eps": sup_v / eps, "V_rel_se": float(se),
                        **{f"x{j + 1}": float(x[j]) for j in range(N_VARS)},
                        "directions": len(dirs), "guaranteed": int(sup_v <= eps)})
            print(f"eps={eps:g}  N={N:>8d}  s={s:.4f}  sup_V/eps={sup_v / eps:.4f}  (rel. se {se:.3f}, "
                  f"interpolated {np.exp(lv_interp) / eps:.4f})  guaranteed={row['guaranteed']}", flush=True)
        else:
            print(f"eps={eps:g}  N={N:>8d}  s=1  guaranteed=1", flush=True)
        rows.append(row)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
