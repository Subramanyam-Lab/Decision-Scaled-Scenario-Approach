"""Run the short column design experiment.

For each replication r = 0, ..., N_REPS-1:
  * draw N_MAX samples of z with rng = np.random.default_rng([BASE_SEED, r]);
    the sample for size N consists of the first N of them (nested samples);
  * for every N in the union of the grids, solve the classical SA (s = 1);
  * for every risk level eps whose grid contains N, solve the decision-scaled SA
    with s given by problem.choose_s; if s = 1, the scaled scenario program is
    the scenario program of the classical SA, and its solution is reused;
  * evaluate the violation probability of every solution by numerical integration
    (violation.py; deterministic, so V_rel_se is reported as 0).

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

from config import VAR_NAMES, EPSILONS, N_GRID, N_UNION, N_MAX, N_REPS, BASE_SEED
from problem import sample_z, solve_scenario_program, choose_s, cost
from violation import log_violation

HERE = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(HERE, "..", "results", "raw")
FIELDS = (["eps", "N", "rep", "method", "s", "eps_bar"]
          + VAR_NAMES
          + ["cost", "V", "log10_V", "V_rel_se", "violated",
             "solve_time_s", "cg_iterations", "cg_constraints", "kkt_residual", "eval_time_s"])


def run_replication(r):
    rng = np.random.default_rng([BASE_SEED, r])
    z_all = sample_z(N_MAX, rng)
    rows = []
    for N in N_UNION:
        z = z_all[:N]
        # classical SA (independent of eps)
        t0 = time.perf_counter()
        x_sa, it_sa, nc_sa, kk_sa = solve_scenario_program(z, s=1.0)
        t_sa = time.perf_counter() - t0
        t0 = time.perf_counter()
        lv_sa = log_violation(x_sa)
        e_sa = time.perf_counter() - t0
        for eps in EPSILONS:
            if N not in N_GRID[eps]:
                continue
            s, eb = choose_s(N, eps)
            rows.append(_row(eps, N, r, "SA", 1.0, eb, x_sa, lv_sa, t_sa, it_sa, nc_sa, kk_sa, e_sa))
            if s == 1.0:
                # (SSP_{N,1}) is (SP_N): the solution of the classical SA is reused
                rows.append(_row(eps, N, r, "DSSA", 1.0, eb, x_sa, lv_sa, t_sa, it_sa, nc_sa, kk_sa, e_sa))
                continue
            t0 = time.perf_counter()
            x_ds, it_ds, nc_ds, kk_ds = solve_scenario_program(z, s=s)
            t_ds = time.perf_counter() - t0
            t0 = time.perf_counter()
            lv_ds = log_violation(x_ds)
            e_ds = time.perf_counter() - t0
            rows.append(_row(eps, N, r, "DSSA", s, eb, x_ds, lv_ds, t_ds, it_ds, nc_ds, kk_ds, e_ds))
    return rows


def _row(eps, N, r, method, s, eb, x, lv, t_solve, it, nc, kkt, t_eval):
    V = float(np.exp(lv))
    return {"eps": eps, "N": N, "rep": r, "method": method, "s": s, "eps_bar": eb,
            **{name: float(x[j]) for j, name in enumerate(VAR_NAMES)},
            "cost": cost(x), "V": V, "log10_V": float(lv / np.log(10)),
            "V_rel_se": 0.0, "violated": int(V > eps),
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
    with Pool(a.workers) as pool:
        for idx, status in pool.imap_unordered(run_chunk, chunks):
            print(f"chunk {idx:04d} {status}  elapsed {time.time() - t0:.0f}s", flush=True)
    print(f"ALL DONE in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
