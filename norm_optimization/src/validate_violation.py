"""Check the violation-probability estimator against crude Monte Carlo.

For a few decisions x (directions taken from SA solutions, scaled so that the
estimated V(x) is about 1e-3, 1e-4, 1e-5), V(x) is estimated by crude Monte
Carlo with N_MC i.i.d. samples of z and compared with the estimator in
violation.py. Output: results/validation_violation.csv
"""
import csv
import os
import time

import numpy as np
from scipy.optimize import brentq

from config import RHS, IS_SEED, IS_OUTER_SAMPLES, VALIDATION_SEED
from problem import sample_z, solve_scenario_program
from violation import ViolationEvaluator

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "validation_violation.csv")
N_MC = 100_000_000
BATCH = 1_000_000


def main():
    rng = np.random.default_rng(VALIDATION_SEED)
    ev = ViolationEvaluator(IS_OUTER_SAMPLES, IS_SEED)
    rows = []
    for d_id in range(2):
        x_dir, *_ = solve_scenario_program(sample_z(2000, rng))
        x_dir = x_dir / np.linalg.norm(x_dir)
        xs = []
        for target in [1e-3, 1e-4, 1e-5]:
            r = np.exp(brentq(lambda t: ev.log_violation(np.exp(t) * x_dir)[0] - np.log(target), -5, 5))
            xs.append((target, r * x_dir))
        counts = np.zeros(len(xs))
        t0 = time.time()
        for _ in range(N_MC // BATCH):
            z2 = sample_z(BATCH, rng) ** 2
            for k, (_, x) in enumerate(xs):
                counts[k] += ((z2 @ x ** 2).max(axis=1) > RHS).sum()
        for k, (target, x) in enumerate(xs):
            lv, se = ev.log_violation(x)
            p = counts[k] / N_MC
            rows.append({"direction": d_id, "target": target,
                         **{f"x{j + 1}": x[j] for j in range(len(x))},
                         "V_estimator": np.exp(lv), "V_estimator_rel_se": se,
                         "V_crude_MC": p, "crude_MC_hits": int(counts[k]),
                         "crude_MC_rel_se": np.sqrt((1 - p) / (N_MC * p)) if p > 0 else np.nan,
                         "relative_difference": np.exp(lv) / p - 1 if p > 0 else np.nan,
                         "crude_MC_samples": N_MC})
        print(f"direction {d_id} done in {time.time() - t0:.0f}s", flush=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"dir {r['direction']} target {r['target']:.0e}: estimator {r['V_estimator']:.4e} "
              f"(rel se {r['V_estimator_rel_se']:.3f}), crude MC {r['V_crude_MC']:.4e} "
              f"({r['crude_MC_hits']} hits), rel diff {r['relative_difference']:+.3f}")


if __name__ == "__main__":
    main()
