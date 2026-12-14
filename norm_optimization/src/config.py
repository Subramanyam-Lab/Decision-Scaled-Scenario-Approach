"""Configuration of the norm optimization experiment: problem data, method
parameters, sample sizes, and random seeds."""
import numpy as np

# ----------------------------------------------------------------------------
# Problem (norm optimization with a joint chance constraint)
#   minimize   -1^T x
#   subject to P( max_{i=1..K} sum_{j=1..n} z_ij^2 x_j^2 - RHS <= 0 ) >= 1 - eps
#              0 <= x_j <= U,  j = 1..n
# ----------------------------------------------------------------------------
N_VARS = 5          # n: number of decision variables
N_ROWS = 3          # K: number of jointly required constraints
RHS = 100.0         # right-hand side of each constraint
UPPER = 100.0       # U: upper bound on each decision variable

# Distribution of z = (z_ij): normal with mean j/n, variance 1,
# Cov(z_ij, z_i'j) = 0.5 for i != i', and Cov(z_ij, z_i'j') = 0 for j != j'.
# Equivalent representation used in problem.sample_z and in violation.py:
#   z_ij = MEAN_j + sqrt(0.5) * eta_j + sqrt(0.5) * e_ij,
# with eta_j, e_ij i.i.d. standard normal.
MEAN = np.arange(1, N_VARS + 1) / N_VARS

# ----------------------------------------------------------------------------
# Method parameters
# ----------------------------------------------------------------------------
BETA = 0.05         # confidence parameter
DELTA = 0.10        # relative tolerance in the choice of s
ALPHA = 2.0         # tail index of the normal distribution
# The exponent gamma of this problem equals -1: the sampled constraints of the
# decision-scaled SA are g(s x, z_i) <= 0 (problem.solve_scenario_program).

EPSILONS = [1e-3, 1e-4, 1e-5]   # risk levels

# Sample sizes N for each risk level eps: all values in {1, 2, 5} x 10^k with
# 0.1/eps <= N <= 100/eps (ten values for each eps). For N >= 20/eps,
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
SAMPLE_BLOCK = 2_000_000    # the N_MAX samples of a replication are drawn in blocks of this size

N_REPS = 1000       # number of independent replications (trials in the paper)

# ----------------------------------------------------------------------------
# Random seeds
# ----------------------------------------------------------------------------
BASE_SEED = 20261110            # replication r uses np.random.default_rng([BASE_SEED, r])
IS_SEED = 17                    # importance-sampling sample of violation.ViolationEvaluator
IS_OUTER_SAMPLES = 20_000       # size of that sample
VALIDATION_SEED = 4242          # validate_violation.py; verify_solver.py uses VALIDATION_SEED + 1
GUARANTEE_SEED = 4244           # random directions of guarantee_check.py
