"""Sampling, scenario programs, and the choice of the scaling parameter s."""
import numpy as np
from scipy.optimize import minimize, brentq, nnls
from scipy.stats import binom

from config import (N_VARS, MEAN, COV, LOG_A, LOG_B, XW_LO, XW_HI, XH_LO,
                    BETA, DELTA, ALPHA)

CHOL = np.linalg.cholesky(COV)
D1 = np.array([-1.0, -2.0])   # gradient of the first exponent with respect to (x_w, x_h)
D2 = np.array([-2.0, -2.0])   # gradient of the second exponent


def sample_z(num, rng):
    """Draw `num` i.i.d. samples of z. Returns an array of shape (num, 2)."""
    return MEAN[None, :] + rng.standard_normal((num, 2)) @ CHOL.T


def cost(x):
    """Objective c(x) = x_w + x_h."""
    return float(x[0] + x[1])


def g_scaled(x, z, s=1.0):
    """g(x / s, z) for each row of z (log-sum-exp, computed stably)."""
    e1 = LOG_A + z[:, 0] + (D1 @ x) / s
    e2 = LOG_B + 2.0 * z[:, 1] + (D2 @ x) / s
    return np.logaddexp(e1, e2)


def grad_g_scaled(x, z, s=1.0):
    """Gradient of g(x / s, z) with respect to x, for each row of z. Shape (len(z), 2)."""
    e1 = LOG_A + z[:, 0] + (D1 @ x) / s
    e2 = LOG_B + 2.0 * z[:, 1] + (D2 @ x) / s
    w1 = 1.0 / (1.0 + np.exp(e2 - e1))            # softmax weight of the first term
    return (w1[:, None] * D1[None, :] + (1.0 - w1)[:, None] * D2[None, :]) / s


BOUNDS = [(XW_LO, XW_HI), (XH_LO, None)]


def solve_scenario_program(z, s=1.0, tol=1e-9, max_iter=200):
    """Solve the scenario program (SSP_{N,s}); s = 1 gives the classical SA (SP_N).

        minimize  x_w + x_h
        s.t.      g(x / s, z_i) <= 0,  i = 1..N,
                  XW_LO <= x_w <= XW_HI,  x_h >= XH_LO.

    Constraint generation: the program with a subset of the sampled constraints
    is solved with SLSQP, the (at most 10) most violated sampled constraints are
    added to the subset, and the loop stops when g(x / s, z_i) <= tol for all i.
    The stationarity residual of the KKT conditions at the returned point is
    computed by kkt_residual.

    Returns (x, number_of_iterations, number_of_constraints_used, kkt_residual).
    """
    x = np.array([XW_LO, max(XH_LO, 0.0)])
    active = {int(np.argmax(z[:, 0])), int(np.argmax(z[:, 1])), int(np.argmax(g_scaled(x, z, s)))}
    ones = np.ones(N_VARS)
    for it in range(1, max_iter + 1):
        za = z[sorted(active)]
        res = minimize(
            lambda v: v.sum(), x, jac=lambda v: ones, method="SLSQP",
            constraints=[{"type": "ineq",
                          "fun": lambda v: -g_scaled(v, za, s),
                          "jac": lambda v: -grad_g_scaled(v, za, s)}],
            bounds=BOUNDS, options={"ftol": 1e-12, "maxiter": 1000})
        # SLSQP exit mode 8 (positive directional derivative for linesearch) is not treated
        # as a failure: with ftol = 1e-12, it can be returned at a point that is optimal up
        # to rounding errors. Optimality of the returned point is not assumed but assessed
        # by the KKT residual computed on exit.
        if not res.success and res.status != 8:
            raise RuntimeError(f"SLSQP failed: {res.message}")
        x = res.x
        values = g_scaled(x, z, s)
        violated = np.where(values > tol)[0]
        if violated.size == 0:
            return x, it, len(active), kkt_residual(x, z, s, values)
        worst = violated[np.argsort(-values[violated])[:10]]
        active |= set(worst.tolist())
    raise RuntimeError("constraint generation did not converge")


def kkt_residual(x, z, s, values, act_tol=1e-7):
    """Stationarity residual of: minimize x_w + x_h s.t. g(x/s, z_i) <= 0 and the bounds,
    with nonnegative multipliers fitted by NNLS on the (nearly) active constraints."""
    act = np.where(values >= -act_tol)[0]
    cols = [-gr for gr in grad_g_scaled(x, z[act], s)]
    if x[0] <= XW_LO + 1e-9:
        cols.append(np.array([1.0, 0.0]))
    if x[0] >= XW_HI - 1e-9:
        cols.append(np.array([-1.0, 0.0]))
    if x[1] <= XH_LO + 1e-9:
        cols.append(np.array([0.0, 1.0]))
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
