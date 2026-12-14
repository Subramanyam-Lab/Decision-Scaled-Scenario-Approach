"""Configuration of the short column design experiment: problem data, method
parameters, sample sizes, and random seeds."""
import numpy as np

# ----------------------------------------------------------------------------
# Problem (short column design in logarithmic variables relative to (W, H))
#   minimize   x_w + x_h
#   subject to P( g(x, z) <= 0 ) >= 1 - eps,
#              log(L_W/W) <= x_w <= log(U_W/W),  x_h >= log(L_H/H),
#   g(x, z) = log( 4/(C_Y W H^2) exp(z_1 - x_w - 2 x_h)
#                  + 1/(C_Y^2 W^2 H^2) exp(2 z_2 - 2 x_w - 2 x_h) ).
# Width = W exp(x_w), height = H exp(x_h), bending moment = exp(z_1),
# axial force = exp(z_2).
# ----------------------------------------------------------------------------
VAR_NAMES = ["x_w", "x_h"]
N_VARS = 2

C_Y = 5.0           # yield stress
L_W, U_W = 5.0, 15.0  # bounds on the width
L_H = 15.0          # lower bound on the height
W_REF, H_REF = 5.0, 25.0  # reference design (W, H)

XW_LO = np.log(L_W / W_REF)
XW_HI = np.log(U_W / W_REF)
XH_LO = np.log(L_H / H_REF)

LOG_A = np.log(4.0 / (C_Y * W_REF * H_REF ** 2))            # coefficient of exp(z_1 - x_w - 2 x_h)
LOG_B = np.log(1.0 / (C_Y ** 2 * W_REF ** 2 * H_REF ** 2))  # coefficient of exp(2 z_2 - 2 x_w - 2 x_h)

# Distribution of z: normal with the mean and covariance below, under which
# exp(z_1) and exp(z_2) have means 2000 and 500, standard deviations 400 and 100,
# and correlation 0.5.
MEAN = np.array([np.log(2000.0) - 0.5 * np.log(1.04), np.log(500.0) - 0.5 * np.log(1.04)])
COV = np.array([[np.log(1.04), np.log(1.02)],
                [np.log(1.02), np.log(1.04)]])

# ----------------------------------------------------------------------------
# Method parameters
# ----------------------------------------------------------------------------
BETA = 0.05         # confidence parameter
DELTA = 0.10        # relative tolerance in the choice of s
ALPHA = 2.0         # tail index of the normal distribution
# The exponent gamma of this problem equals 1: the sampled constraints of the
# decision-scaled SA are g(x / s, z_i) <= 0 (problem.g_scaled).

EPSILONS = [1e-3, 1e-4, 1e-5]   # risk levels

# Sample sizes N for each risk level eps: all values in {1, 2, 5} x 10^k with
# 0.1/eps <= N <= 100/eps (ten values for each eps). For N >= 10/eps,
# eps >= eps_bar(N, BETA), so that s = 1 (problem.choose_s).
N_GRID = {
    1e-3: [100, 200, 500, 1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000],
    1e-4: [1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000, 200_000, 500_000,
           1_000_000],
    1e-5: [10_000, 20_000, 50_000, 100_000, 200_000, 500_000, 1_000_000, 2_000_000,
           5_000_000, 10_000_000],
}
N_UNION = sorted({N for grid in N_GRID.values() for N in grid})
N_MAX = max(N_UNION)

N_REPS = 1000       # number of independent replications (trials in the paper)

# ----------------------------------------------------------------------------
# Random seeds
# ----------------------------------------------------------------------------
BASE_SEED = 20261111            # replication r uses np.random.default_rng([BASE_SEED, r])
VALIDATION_SEED = 4242          # validate_violation.py; verify_solver.py uses VALIDATION_SEED + 1
