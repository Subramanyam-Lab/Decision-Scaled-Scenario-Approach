"""Merge the per-chunk files written by run_experiment.py (results/raw/) and
compute summary statistics. If results/raw/ contains no chunk file, the summary
statistics are computed from the distributed results/raw_results.csv, which is
left unchanged.

Outputs
  results/raw_results.csv  one row per (eps, N, replication, method)
  results/summary.csv      one row per (eps, N, method)

Summary columns
  failures, failure_freq, failure_wilson_lo, failure_wilson_hi
      number and fraction of replications with V(x_hat) > eps, and the 95% Wilson
      confidence interval of the fraction
  V_q05, V_q50, V_q95, V_mean          quantiles and mean of V(x_hat) over replications
  cost_q05, cost_q50, cost_q95, cost_mean, cost_std
  solve_time_mean_s, solve_time_median_s, solve_time_max_s
  eval_time_mean_s, V_rel_se_max, kkt_residual_max
  failure_freq_V_gt_0.9eps, failure_freq_V_gt_1.1eps
      failure frequency with the threshold eps replaced by 0.9 eps or 1.1 eps
      (sensitivity to a 10% relative error in the estimate of V)
"""
import glob
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")


def wilson(k, m, z=1.959963984540054):
    p = k / m
    den = 1 + z * z / m
    c = (p + z * z / (2 * m)) / den
    h = z * np.sqrt(p * (1 - p) / m + z * z / (4 * m * m)) / den
    return max(c - h, 0.0), min(c + h, 1.0)


def main():
    files = sorted(glob.glob(os.path.join(RES, "raw", "chunk_*.csv")))
    if files:
        df = pd.concat([pd.read_csv(f, float_precision="round_trip") for f in files], ignore_index=True)
    else:
        df = pd.read_csv(os.path.join(RES, "raw_results.csv"), float_precision="round_trip")
    df = df.sort_values(["eps", "method", "N", "rep"], ascending=[False, False, True, True])
    if files:
        df.to_csv(os.path.join(RES, "raw_results.csv"), index=False)
    rows = []
    for (eps, method, N), g in df.groupby(["eps", "method", "N"], sort=False):
        m = len(g)
        k = int(g["violated"].sum())
        lo, hi = wilson(k, m)
        rows.append({
            "eps": eps, "method": method, "N": N, "replications": m,
            "s": g["s"].iloc[0], "eps_bar": g["eps_bar"].iloc[0],
            "failures": k, "failure_freq": k / m,
            "failure_wilson_lo": lo, "failure_wilson_hi": hi,
            "V_q05": g["V"].quantile(0.05), "V_q50": g["V"].quantile(0.5),
            "V_q95": g["V"].quantile(0.95), "V_mean": g["V"].mean(),
            "cost_q05": g["cost"].quantile(0.05), "cost_q50": g["cost"].quantile(0.5),
            "cost_q95": g["cost"].quantile(0.95), "cost_mean": g["cost"].mean(),
            "cost_std": g["cost"].std(ddof=1),
            "solve_time_mean_s": g["solve_time_s"].mean(),
            "solve_time_median_s": g["solve_time_s"].median(),
            "solve_time_max_s": g["solve_time_s"].max(),
            "eval_time_mean_s": g["eval_time_s"].mean(),
            "V_rel_se_max": g["V_rel_se"].max(),
            "kkt_residual_max": g["kkt_residual"].max(),
            "failure_freq_V_gt_0.9eps": float((g["V"] > 0.9 * eps).mean()),
            "failure_freq_V_gt_1.1eps": float((g["V"] > 1.1 * eps).mean()),
        })
    summ = pd.DataFrame(rows).sort_values(["eps", "method", "N"], ascending=[False, False, True])
    summ.to_csv(os.path.join(RES, "summary.csv"), index=False)
    print(f"{len(df)} raw rows from {df['rep'].nunique()} replications; {len(summ)} summary rows")


if __name__ == "__main__":
    main()
