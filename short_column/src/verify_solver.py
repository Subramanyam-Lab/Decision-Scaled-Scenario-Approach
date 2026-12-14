"""Optional check: compare the constraint-generation solver with a general-purpose
conic solver (CVXPY with CLARABEL, exponential cone formulation) on randomly
generated scenario programs.

Requires: pip install -r ../requirements-validation.txt
Output: results/validation_solver.csv
"""
import csv
import os

import numpy as np
import cvxpy as cp

from config import LOG_A, LOG_B, XW_LO, XW_HI, XH_LO, VALIDATION_SEED
from problem import sample_z, solve_scenario_program

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "validation_solver.csv")


def solve_cvxpy(z, s):
    x = cp.Variable(2)
    e1 = LOG_A + z[:, 0] - (x[0] + 2 * x[1]) / s
    e2 = LOG_B + 2 * z[:, 1] - (2 * x[0] + 2 * x[1]) / s
    cons = [cp.log_sum_exp(cp.vstack([e1, e2]), axis=0) <= 0,
            x[0] >= XW_LO, x[0] <= XW_HI, x[1] >= XH_LO]
    cp.Problem(cp.Minimize(cp.sum(x)), cons).solve(solver="CLARABEL")
    return x.value


def main():
    rng = np.random.default_rng(VALIDATION_SEED + 1)
    rows = []
    for k, (N, s) in enumerate([(100, 1.0), (100, 1.6), (1000, 1.0), (1000, 1.4), (5000, 1.0), (5000, 1.2)] * 3):
        z = sample_z(N, rng)
        x_cg, *_ = solve_scenario_program(z, s)
        x_cv = solve_cvxpy(z, s)
        rows.append({"case": k, "N": N, "s": s, "max_abs_diff_x": float(np.max(np.abs(x_cg - x_cv))),
                     "objective_cg": float(x_cg.sum()), "objective_cvxpy": float(x_cv.sum())})
        print(rows[-1])
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
