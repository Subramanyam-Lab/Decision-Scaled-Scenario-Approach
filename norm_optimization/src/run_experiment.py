"""Run the norm optimization experiment.

For each replication r = 0, ..., N_REPS-1:
  * draw N_MAX samples of z with rng = np.random.default_rng([BASE_SEED, r]), in
    blocks of SAMPLE_BLOCK samples; the sample for size N consists of the first
    N of them (nested samples); only the squares z_ij^2 are stored, because the
    constraints depend on z only through them;
  * for every N in the union of the grids, solve the classical SA (s = 1);
  * for every risk level eps whose grid contains N, solve the decision-scaled SA
    with s given by problem.choose_s; if s = 1, the scaled scenario program is
    the scenario program of the classical SA, and its solution is reused;
  * evaluate the violation probability of every solution with the estimator in
    violation.py.

Each block of replications is written to results/raw/chunk_XXXX.csv. Existing
chunks are skipped, so an interrupted run can be resumed with the same --reps
and --chunk (remove results/raw/ before a run with different values). Results
do not depend on the number of worker processes.

Usage:  python run_experiment.py [--workers 2] [--reps 1000] [--chunk 25]
"""
import argparse
import csv
import os
import time
from multiprocessing import Pool

import numpy as np

from config import (N_VARS, N_ROWS, EPSILONS, N_GRID, N_UNION, N_MAX, SAMPLE_BLOCK, N_REPS,
                    BASE_SEED, IS_SEED, IS_OUTER_SAMPLES)
from problem import sample_z, solve_from_squares, choose_s
from violation import ViolationEvaluator

HERE = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(HERE, "..", "results", "raw")
FIELDS = (["eps", "N", "rep", "method", "s", "eps_bar"]
          + [f"x{j + 1}" for j in range(N_VARS)]
          + ["cost", "V", "log10_V", "V_rel_se", "violated",
             "solve_time_s", "cg_iterations", "cg_constraints", "kkt_residual", "eval_time_s"])

_EVAL = None


def _init_worker():
    global _EVAL
    _EVAL = ViolationEvaluator(IS_OUTER_SAMPLES, IS_SEED)


def draw_squared_samples(rng):
    """Draw N_MAX samples of z in blocks of SAMPLE_BLOCK samples and return the
    squares z_ij^2 as an array of shape (N_MAX * K, n), with one row per pair
    (sample, i). The rows of the first N samples are the first N * K rows."""
    z2_all = np.empty((N_MAX * N_ROWS, N_VARS))
    for start in range(0, N_MAX, SAMPLE_BLOCK):
        num = min(SAMPLE_BLOCK, N_MAX - start)
        z = sample_z(num, rng).reshape(-1, N_VARS)
        np.multiply(z, z, out=z2_all[start * N_ROWS:(start + num) * N_ROWS])
    return z2_all


def run_replication(r):
    rng = np.random.default_rng([BASE_SEED, r])
    z2_all = draw_squared_samples(rng)
    rows = []
    for N in N_UNION:
        z2 = z2_all[:N * N_ROWS]
        # classical SA (independent of eps)
        t0 = time.perf_counter()
        x_sa, it_sa, nc_sa, kk_sa = solve_from_squares(z2, s=1.0)
        t_sa = time.perf_counter() - t0
        t0 = time.perf_counter()
        lv_sa, se_sa = _EVAL.log_violation(x_sa)
        e_sa = time.perf_counter() - t0
        for eps in EPSILONS:
            if N not in N_GRID[eps]:
                continue
            s, eb = choose_s(N, eps)
            rows.append(_row(eps, N, r, "SA", 1.0, eb, x_sa, lv_sa, se_sa, t_sa, it_sa, nc_sa, kk_sa, e_sa))
            if s == 1.0:
                # (SSP_{N,1}) is (SP_N): the solution of the classical SA is reused
                rows.append(_row(eps, N, r, "DSSA", 1.0, eb, x_sa, lv_sa, se_sa, t_sa, it_sa, nc_sa, kk_sa, e_sa))
                continue
            t0 = time.perf_counter()
            x_ds, it_ds, nc_ds, kk_ds = solve_from_squares(z2, s=s)
            t_ds = time.perf_counter() - t0
            t0 = time.perf_counter()
            lv_ds, se_ds = _EVAL.log_violation(x_ds)
            e_ds = time.perf_counter() - t0
            rows.append(_row(eps, N, r, "DSSA", s, eb, x_ds, lv_ds, se_ds, t_ds, it_ds, nc_ds, kk_ds, e_ds))
    return rows


def _row(eps, N, r, method, s, eb, x, lv, se, t_solve, it, nc, kkt, t_eval):
    V = float(np.exp(lv))
    return {"eps": eps, "N": N, "rep": r, "method": method, "s": s, "eps_bar": eb,
            **{f"x{j + 1}": float(x[j]) for j in range(N_VARS)},
            "cost": float(-x.sum()), "V": V, "log10_V": float(lv / np.log(10)),
            "V_rel_se": float(se), "violated": int(V > eps),
            "solve_time_s": t_solve, "cg_iterations": it, "cg_constraints": nc, "kkt_residual": kkt,
            "eval_time_s": t_eval}


def run_chunk(args):
    idx, reps = args
    path = os.path.join(RAW_DIR, f"chunk_{idx:04d}.csv")
    if os.path.exists(path):
        return idx, "skipped"
    rows = []
    for r in reps:
        rows.extend(run_replication(r))
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)
    return idx, "done"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--reps", type=int, default=N_REPS)
    ap.add_argument("--chunk", type=int, default=25)
    a = ap.parse_args()
    os.makedirs(RAW_DIR, exist_ok=True)
    reps = list(range(a.reps))
    chunks = [(i, reps[k:k + a.chunk]) for i, k in enumerate(range(0, len(reps), a.chunk))]
    t0 = time.time()
    with Pool(a.workers, initializer=_init_worker) as pool:
        for idx, status in pool.imap_unordered(run_chunk, chunks):
            print(f"chunk {idx:04d} {status}  elapsed {time.time() - t0:.0f}s", flush=True)
    print(f"ALL DONE in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
