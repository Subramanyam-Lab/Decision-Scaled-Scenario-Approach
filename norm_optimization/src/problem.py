"""Sampling, scenario programs, and the choice of the scaling parameter s."""
import numpy as np
from scipy.optimize import minimize, brentq, nnls
from scipy.stats import binom

from config import N_VARS, N_ROWS, RHS, UPPER, MEAN, BETA, DELTA, ALPHA

SQRT_HALF = np.sqrt(0.5)


def sample_z(num, rng):
    """Draw `num` i.i.d. samples of z. Returns an array of shape (num, K, n)."""
    eta = rng.standard_normal((num, 1, N_VARS))
    e = rng.standard_normal((num, N_ROWS, N_VARS))
    return MEAN[None, None, :] + SQRT_HALF * eta + SQRT_HALF * e


def solve_scenario_program(z, s=1.0, tol=1e-9, max_iter=200):
    """Solve the scenario program (SSP_{N,s}) for samples z of shape (N, K, n);
    s = 1 gives the classical SA (SP_N). See solve_from_squares."""
    return solve_from_squares((z * z).reshape(-1, N_VARS), s, tol, max_iter)


def solve_from_squares(z2, s=1.0, tol=1e-9, max_iter=200):
    """Solve the scenario program (SSP_{N,s}) given the squares z_ij^2 as an array
    z2 of shape (N * K, n), with one row per pair (sample, i).

        minimize  -1^T x
        s.t.      s^2 * sum_j z_ij^2 x_j^2 <= RHS  for all samples and all rows i,
                  0 <= x_j <= UPPER.

    The sampled constraint g(s x, z) <= 0 is equivalent to
    s^2 * sum_j z_ij^2 x_j^2 <= RHS for all rows i.

    Constraint generation: the program with a subset of the constraints is
    solved with SLSQP, the (at most 10) most violated constraints are added to
    the subset, and the loop stops when no constraint is violated (relative
    tolerance `tol`). The stationarity residual of the KKT conditions at the
    returned point is computed by kkt_residual.

    Returns (x, number_of_iterations, number_of_constraints_used, kkt_residual).
    """
    A = z2 if s == 1.0 else (s * s) * z2               # one row per (sample, i); no copy if s = 1
    active = set(np.argmax(A, axis=0).tolist()) | {int(np.argmax(A.sum(axis=1)))}
    x = np.ones(N_VARS)
    ones = np.ones(N_VARS)
    for it in range(1, max_iter + 1):
        Aa = A[sorted(active)]
        x0 = x * min(1.0, np.sqrt(0.99 * RHS / np.max(Aa @ x ** 2)))
        res = minimize(
            lambda v: -v.sum(), x0, jac=lambda v: -ones, method="SLSQP",
            constraints=[{"type": "ineq",
                          "fun": lambda v: RHS - Aa @ v ** 2,
                          "jac": lambda v: -2.0 * Aa * v[None, :]}],
            bounds=[(0.0, UPPER)] * N_VARS,
            options={"ftol": 1e-12, "maxiter": 1000})
        # SLSQP exit mode 8 (positive directional derivative for linesearch) is not treated
        # as a failure: with ftol = 1e-12, it can be returned at a point that is optimal up
        # to rounding errors. Optimality of the returned point is not assumed but assessed
        # by the KKT residual computed on exit.
        if not res.success and res.status != 8:
            raise RuntimeError(f"SLSQP failed: {res.message}")
        x = res.x
        values = A @ x ** 2
        violated = np.where(values > RHS * (1.0 + tol))[0]
        if violated.size == 0:
            return x, it, len(active), kkt_residual(A, x)
        worst = violated[np.argsort(-values[violated])[:10]]
        active |= set(worst.tolist())
    raise RuntimeError("constraint generation did not converge")


def kkt_residual(A, x, act_tol=1e-6):
    """Stationarity residual of: minimize -1^T x s.t. A x^2 <= RHS, 0 <= x <= UPPER,
    with nonnegative multipliers fitted by NNLS on the (nearly) active constraints."""
    values = A @ x ** 2
    act = np.where(values >= RHS * (1 - act_tol))[0]
    cols = [2.0 * A[r] * x for r in act]
    cols += [-np.eye(N_VARS)[j] for j in range(N_VARS) if x[j] <= 1e-9]
    cols += [np.eye(N_VARS)[j] for j in range(N_VARS) if x[j] >= UPPER - 1e-9]
    if not cols:
        return float(np.inf)
    G = np.array(cols).T
    mult, _ = nnls(G, np.ones(N_VARS))
    return float(np.max(np.abs(G @ mult - 1.0)))


def sa_risk_bound(N, eps, n=N_VARS):
    """Right-hand side of the SA feasibility bound: sum_{j=0}^{n} C(N,j) eps^j (1-eps)^(N-j)."""
    return binom.cdf(n, N, eps)


def eps_bar(N, beta=BETA, n=N_VARS):
    """Smallest eps for which the SA bound with N samples is <= beta (requires N >= n+1)."""
    return brentq(lambda e: sa_risk_bound(N, e, n) - beta, 1e-15, 1 - 1e-15, xtol=1e-300, rtol=1e-14)


def choose_s(N, eps, beta=BETA, delta=DELTA, alpha=ALPHA):
    """Scaling parameter s: s = 1 if eps >= eps_bar(N), otherwise
    s^alpha = (1 + delta) log(1/eps) / log(1/eps_bar(N))."""
    eb = eps_bar(N, beta)
    if eps >= eb:
        return 1.0, eb
    return ((1 + delta) * np.log(1 / eps) / np.log(1 / eb)) ** (1 / alpha), eb
