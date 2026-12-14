"""Evaluation of the violation probability

    V(x) = P( A exp(z_1 - c_1) + B exp(2 z_2 - c_2) > 1 ),
    c_1 = x_w + 2 x_h,  c_2 = 2 x_w + 2 x_h,  A = exp(LOG_A),  B = exp(LOG_B),

by one-dimensional numerical integration (no sampling).

Write z_1 = m_1 + s_1 u with u standard normal. Conditionally on u, z_2 is normal
with mean m_2 + (S_12 / s_1) u and standard deviation sqrt(S_22 - S_12^2 / S_11).
Let t = c_1 - log A. If z_1 >= t, the first term alone is >= 1 and the
constraint is violated. If z_1 < t, the constraint is violated if and only if

    z_2 > tau(z_1) = ( c_2 + log(1 - exp(z_1 - t)) - log B ) / 2.

Hence, with u_0 = (t - m_1) / s_1,

    V(x) = (1 - Phi(u_0)) + int_{-inf}^{u_0} phi(u) (1 - Phi( (tau - mean_2|u) / sd_2|u )) du.

The integral is evaluated on the log scale (Simpson's rule on a uniform grid,
combined with log-sum-exp), so probabilities far below machine precision are
representable. The accuracy is checked in validate_violation.py.
"""
import numpy as np
from scipy.special import log_ndtr, logsumexp

from config import MEAN, COV, LOG_A, LOG_B

M1, M2 = MEAN
S1 = np.sqrt(COV[0, 0])
SLOPE = COV[0, 1] / S1                          # E[z_2 | u] = M2 + SLOPE * u
SD2 = np.sqrt(COV[1, 1] - COV[0, 1] ** 2 / COV[0, 0])

N_NODES = 8001          # odd, for Simpson's rule
U_LOWER = -40.0


def _simpson_log_weights(n, h):
    w = np.ones(n)
    w[1:-1:2] = 4.0
    w[2:-1:2] = 2.0
    return np.log(w * h / 3.0)


def log_violation(x):
    """Returns log V(x)."""
    xw, xh = float(x[0]), float(x[1])
    c1 = xw + 2.0 * xh
    c2 = 2.0 * xw + 2.0 * xh
    t = c1 - LOG_A
    u0 = (t - M1) / S1
    log_head = log_ndtr(-u0)                     # P(z_1 >= t)
    if u0 <= U_LOWER:
        return float(log_head)
    u = np.linspace(U_LOWER, u0, N_NODES)
    z1 = M1 + S1 * u
    # log(1 - exp(z1 - t)) for z1 < t, stable; at the endpoint z1 = t it equals -inf
    with np.errstate(divide="ignore"):
        log_gap = np.log(-np.expm1(np.minimum(z1 - t, 0.0)))
    tau = 0.5 * (c2 + log_gap - LOG_B)
    arg = (tau - (M2 + SLOPE * u)) / SD2
    log_f = -0.5 * u ** 2 - 0.5 * np.log(2 * np.pi) + log_ndtr(-arg)
    log_int = logsumexp(_simpson_log_weights(N_NODES, u[1] - u[0]) + log_f)
    return float(np.logaddexp(log_head, log_int))
