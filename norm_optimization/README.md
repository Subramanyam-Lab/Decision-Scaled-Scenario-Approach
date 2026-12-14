# Norm optimization experiment

Source code and result files of the norm optimization experiment in Section 6.2
of the paper, which compares the classical scenario approach (SA) with the
decision-scaled SA.

## Problem

    minimize   -1^T x
    subject to P( g(x, z) <= 0 ) >= 1 - eps
               0 <= x_j <= U,  j = 1..n

    g(x, z) = max_{i=1..K} sum_{j=1..n} z_ij^2 x_j^2 - 100

with n = 5, K = 3, and U = 100. The random vector z = (z_ij) is normal with
E[z_ij] = j/n, Var(z_ij) = 1, Cov(z_ij, z_i'j) = 0.5 for i != i', and
Cov(z_ij, z_i'j') = 0 for j != j'. The distribution is based on Hong et al.
(2011, Section 5.1.2).

The decision-scaled SA replaces x by s x in every sampled constraint
(gamma = -1). The parameter s is

    s = 1                                                               if eps >= eps_bar(N, beta),
    s = ( (1 + delta) log(1/eps) / log(1/eps_bar(N, beta)) )^(1/alpha)   otherwise,

where alpha = 2 and eps_bar(N, beta) is the value of eps at which
sum_{j=0}^{n} C(N,j) eps^j (1-eps)^(N-j) = beta with n = 5.

## Settings (`src/config.py`)

| Quantity | Value |
|---|---|
| beta, delta | 0.05, 0.10 |
| eps | 1e-3, 1e-4, 1e-5 |
| N | {1, 2, 5} x 10^k with 0.1/eps <= N <= 100/eps: from 100 to 1e5 (eps = 1e-3), from 1e3 to 1e6 (eps = 1e-4), and from 1e4 to 1e7 (eps = 1e-5) |
| Trials | 1000 |
| Base seed | 20261110 |

A trial of the paper is called a replication in the code and in the result
files.

## Random numbers

* Trial r uses `numpy.random.default_rng([20261110, r])` and draws 1e7 samples
  of z, in five consecutive blocks of 2e6 samples (`SAMPLE_BLOCK` in
  `src/config.py`). The sample of size N consists of the first N draws. Hence, within
  a trial, the samples are nested across N and shared by all values of eps and
  by both methods, and the trials are independent.
* The estimator of the violation probability uses one fixed importance-sampling
  sample (seed 17) for all decisions. Hence, the estimate is a deterministic
  function of the decision.
* `validate_violation.py` uses seed 4242, `verify_solver.py` uses seed 4243, and
  `guarantee_check.py` uses seed 4244.

## Methods

* **Scenario programs.** Each scenario program is solved by constraint
  generation. The program with a subset of the N K constraints is solved with
  SLSQP (SciPy), the most violated constraints are added to the subset, and
  the loop stops when no constraint is violated (relative tolerance 1e-9). For
  every solution, the stationarity residual of the KKT conditions is recorded
  (column `kkt_residual`). The largest residual in `results/raw_results.csv` is
  6.9e-8. `verify_solver.py` compares the solutions of 18 randomly generated
  scenario programs with the solutions obtained by CVXPY with CLARABEL. The
  largest differences are 2.4e-5 in a component of x and 1.1e-8 in the
  objective value (`results/validation_solver.csv`).
* **Violation probability.** Write z_ij = j/n + sqrt(0.5) eta_j + sqrt(0.5) e_ij
  with independent standard normal eta_j and e_ij. Given
  eta = (eta_1, ..., eta_n), the K rows of z are independent and identically
  distributed, so that

      V(x) = E[ 1 - (1 - p(eta))^K ],   p(eta) = P( sum_j z_1j^2 x_j^2 > 100 | eta ),

  where p(eta) is an upper tail probability of a weighted sum of noncentral
  chi-square variables. The code computes p(eta) by the Lugannani-Rice
  saddlepoint approximation on the log scale and the expectation over eta by
  importance sampling with 20,000 draws from a mixture of scaled normal
  distributions (`src/violation.py`). The resulting value is an estimate of
  V(x), and every reported violation probability of this experiment is such an
  estimate.
* **Failure.** A trial fails if the estimate of V(x_hat) exceeds eps.
  `results/summary.csv` reports the failure frequency together with a 95%
  Wilson confidence interval.
* **Feasibility guarantee.** Let F(a) = {x : V(x) <= a}, and let X = [0, U]^n
  be the decision set. The solution of the decision-scaled SA with N samples
  belongs to X ∩ s^(-1) F(eps_bar(N, beta)), the set of all x in X with V(s x)
  <= eps_bar(N, beta), with probability at least 1 - beta, by the feasibility
  guarantee of the classical SA applied to the scaled scenario program. Hence,
  the failure probability of the decision-scaled SA is at most beta whenever

      X ∩ s^(-1) F(eps_bar(N, beta))  ⊆  X ∩ F(eps).

  For the value of s above, this inclusion is the first inclusion of the
  asymptotic scaling property at the risk level eps. `guarantee_check.py`
  checks the inclusion for every eps and N with s > 1. The inclusion holds if
  and only if sup_V <= eps, where sup_V is the supremum of V(x) over all x in X
  with V(s x) <= eps_bar(N, beta). Since V(r d) is nondecreasing in r >= 0 for
  every direction d >= 0, the supremum over the points with direction d is
  attained at the largest admissible r, which is obtained by root finding, and
  sup_V is the maximum of the resulting values over the directions d. The code
  computes this maximum over a finite set of directions (fixed directions,
  random directions, and two rounds of random perturbations of the best
  directions found) with the estimator of V described above
  (`results/guarantee.csv`). The reported value of sup_V is therefore the
  maximum of an estimate over finitely many directions, not a certified
  supremum. If s = 1, the feasibility guarantee of the classical SA applies.
  With 286 directions, sup_V <= eps for all 21 pairs (eps, N) with s > 1, so
  that the inclusion holds for every eps and N of the grids. The values of
  sup_V / eps lie between 0.33 and 0.53, the relative standard errors of the
  estimates lie between 3.4% and 5.8%, and the maximum is attained at the
  direction closest to the first coordinate direction in all cases.

## Accuracy of the estimate of the violation probability

* The column `V_rel_se` of `results/raw_results.csv` reports the relative
  standard error of the importance-sampling estimate. For the solutions with
  an estimate between 0.5 eps and 2 eps, the relative standard error lies
  between 1.7% and 3.7%. The largest relative standard error is 10.4% and occurs
  at an estimate of 2.0e-11.
* `validate_violation.py` compares the estimate with crude Monte Carlo
  (1e8 samples) at six decisions for which the estimate equals 1e-3, 1e-4, or
  1e-5 (`results/validation_violation.csv`). The estimate exceeds the Monte
  Carlo value at all six decisions, by 1.3% to 11.4%. The relative standard
  errors of the Monte Carlo values are 0.3% (1e-3), 1.0% (1e-4), and 3.3% (1e-5).
* The columns `failure_freq_V_gt_0.9eps` and `failure_freq_V_gt_1.1eps` of
  `results/summary.csv` report the failure frequency with the threshold eps
  replaced by 0.9 eps and 1.1 eps. For the decision-scaled SA with
  s > 1, both columns are zero for every eps and N, and the largest ratio of the
  estimate to eps over all these solutions is 0.50.

## Software

Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, pandas 3.0.5, and Matplotlib 3.11.2
(`requirements.txt`, `environment.yml`). The optional solver check
`verify_solver.py` additionally requires CVXPY 1.9.3 and CLARABEL 0.11.1
(`requirements-validation.txt`). No commercial solver is used.

## How to run

    conda env create -f environment.yml && conda activate dssa
    # or, with Python 3.13.18: pip install -r requirements.txt
    cd src
    python run_experiment.py --workers 2      # all trials, written to results/raw/ (resumable)
    python aggregate.py                       # results/raw_results.csv, results/summary.csv
    python guarantee_check.py --workers 2     # results/guarantee.csv
    python make_figure.py                     # results/figures/norm_optimization.pdf and .png
    python validate_violation.py              # results/validation_violation.csv
    python verify_solver.py                   # optional, results/validation_solver.csv
    python environment_info.py                # optional, results/environment.json

With pip, `verify_solver.py` additionally requires
`pip install -r ../requirements-validation.txt`. `environment_info.py` replaces
the record of the reference run by the software versions and the machine of
the rerun.

Each worker process of `run_experiment.py` requires about 2.5 GB of memory,
because the largest sample size is 1e7 and the squares z_ij^2 of all samples
of a trial are kept in memory (1.2 GB). The last digits of the results depend on the number
of threads used by the linear algebra library. Setting the environment
variables `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, and `MKL_NUM_THREADS` to 1
fixes the number of threads.

## Result files

| File | Content |
|---|---|
| `results/raw_results.csv` | One row per (eps, N, trial, method): s, eps_bar, solution x1, ..., x5, cost, estimate of V (`V`), log10 of the estimate, relative standard error of the estimate (`V_rel_se`), failure indicator (`violated`), solve time, number of constraint-generation iterations, number of constraints in the final subset, KKT residual, and evaluation time of the estimate |
| `results/summary.csv` | One row per (eps, N, method): number of failures, failure frequency with Wilson confidence interval, quantiles and mean of the estimate of V and of the cost, solve-time statistics, largest relative standard error, largest KKT residual, and the two columns described in the previous section |
| `results/guarantee.csv` | One row per (eps, N): s, eps_bar, sup_V, sup_V / eps, the relative standard error of the estimate sup_V, the maximizer x1, ..., x5, the number of directions examined, and the indicator `guaranteed`, which equals 1 if s = 1 or sup_V <= eps. The columns from sup_V to the number of directions are empty if s = 1. |
| `results/figures/norm_optimization.pdf` | Figure 2 of the paper. In each panel of the failure-frequency row, the red vertical line marks the smallest N of the grid such that `guaranteed` equals 1 for this N and for every larger N of the grid. |
| `results/validation_violation.csv` | Accuracy check of the estimate of the violation probability |
| `results/validation_solver.csv` | Accuracy check of the solver |
| `results/run_log.txt` | Log of the run that produced `raw_results.csv` |
| `results/environment.json` | Software versions and machine of that run |

Notes.

* Within a trial, the solution of the classical SA does not depend on eps.
  Hence, the rows of the classical SA are repeated for each eps with the same
  solve time.
* If eps >= eps_bar(N, beta), then s = 1, and the rows of the decision-scaled SA
  contain the solution of the classical SA. In this case, the scaled scenario
  program is the scenario program of the classical SA and is not solved again,
  so that these rows also repeat the solve time.
* The constraints depend on z only through the squares z_ij^2, which are
  computed once per trial. Solve times include the scaling of the constraint
  matrix by s^2 (if s > 1) and the checks of all constraints and exclude the
  sampling and the computation of the squares.
* The per-chunk files written by `run_experiment.py` (`results/raw/`) are
  intermediate and are not distributed. Without these files, `aggregate.py`
  computes `summary.csv` from the distributed `raw_results.csv`.

## Reference run and rerun

The distributed results were produced with the settings above on the machine
described in `results/environment.json` (two CPU cores).
`run_experiment.py --workers 2` took 6197 s (`results/run_log.txt`), with the
environment variables `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, and
`MKL_NUM_THREADS` set to 1. During the first 25 minutes of this run,
`guarantee_check.py` was running on the same machine. Afterwards, two blocks of
25 trials, one per worker process, took about 280 s, which corresponds to
about 5600 s for the whole run. This affects only the recorded times and no
result of the paper, because the paper reports no run times or solve times.

A rerun reproduces the distributed results up to floating-point effects, not
necessarily bit for bit. In a rerun of the first 20 trials in
a single process, without setting these environment variables, all 1,200 failure
indicators coincided with the distributed ones, the components of the
solutions differed from the distributed ones by at most 4.1e-8, and the
estimates of V differed by at most 1.7e-7 in relative terms.
