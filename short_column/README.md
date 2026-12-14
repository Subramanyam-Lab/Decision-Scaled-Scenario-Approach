# Short column design experiment

Source code and result files of the short column design experiment in
Section 6.1 of the paper, which compares the classical scenario approach (SA)
with the decision-scaled SA.

## Problem

In logarithmic variables relative to a reference design (W, H):

    minimize   x_w + x_h
    subject to P( g(x, z) <= 0 ) >= 1 - eps
               log(L_w/W) <= x_w <= log(U_w/W),  x_h >= log(L_h/H)

    g(x, z) = log( 4/(C_Y W H^2) exp(z_1 - x_w - 2 x_h) + 1/(C_Y^2 W^2 H^2) exp(2 z_2 - 2 x_w - 2 x_h) )

The width and the height of the cross-section are W exp(x_w) and H exp(x_h).
The bending moment and the axial force are exp(z_1) and exp(z_2), where
(z_1, z_2) is denoted by (z_M, z_F) in the paper. The parameter values are based
on Tong et al. (2022, Section 5.2): L_w = 5, U_w = 15, L_h = 15, C_Y = 5, and
(W, H) = (5, 25). The vector z is normal with mean
(log 2000 - 0.5 log 1.04, log 500 - 0.5 log 1.04) and covariance matrix
[[log 1.04, log 1.02], [log 1.02, log 1.04]], under which exp(z_1) and exp(z_2)
have means 2000 and 500, standard deviations 400 and 100, and correlation 0.5.

The decision-scaled SA replaces x by x / s in every sampled constraint
(gamma = 1). The parameter s is

    s = 1                                                               if eps >= eps_bar(N, beta),
    s = ( (1 + delta) log(1/eps) / log(1/eps_bar(N, beta)) )^(1/alpha)   otherwise,

where alpha = 2 and eps_bar(N, beta) is the value of eps at which
sum_{j=0}^{n} C(N,j) eps^j (1-eps)^(N-j) = beta with n = 2.

## Settings (`src/config.py`)

| Quantity | Value |
|---|---|
| beta, delta | 0.05, 0.10 |
| eps | 1e-3, 1e-4, 1e-5 |
| N | {1, 2, 5} x 10^k with 0.1/eps <= N <= 100/eps: from 100 to 1e5 (eps = 1e-3), from 1e3 to 1e6 (eps = 1e-4), and from 1e4 to 1e7 (eps = 1e-5) |
| Trials | 1000 |
| Base seed | 20261111 |

A trial of the paper is called a replication in the code and in the result
files.

## Random numbers

* Trial r uses `numpy.random.default_rng([20261111, r])` and draws 1e7 samples
  of z once. The sample of size N consists of the first N draws. Hence, within
  a trial, the samples are nested across N and shared by all values of eps and
  by both methods, and the trials are independent.
* The violation probability is computed by deterministic numerical integration.
* `validate_violation.py` uses seed 4242, and `verify_solver.py` uses seed 4243.

## Methods

* **Scenario programs.** Each scenario program is solved by constraint
  generation. The program with a subset of the N sampled constraints is solved
  with SLSQP (SciPy), the most violated sampled constraints are added to the
  subset, and the loop stops when g <= 1e-9 for every sampled constraint. For
  every solution, the stationarity residual of the KKT conditions is recorded
  (column `kkt_residual`). The largest residual in `results/raw_results.csv` is
  1.1e-15. `verify_solver.py` compares the solutions of 18 randomly generated
  scenario programs with the solutions obtained by CVXPY with CLARABEL
  (exponential cone formulation). The largest difference in a component of x is
  2.2e-10 (`results/validation_solver.csv`).
* **Violation probability.** Given z_1, the probability that g(x, z) > 0 is
  either one or a normal tail probability in z_2. Hence, V(x) is a
  one-dimensional integral, which is evaluated on the log scale by Simpson's
  rule with 8001 nodes, so that probabilities far below machine precision are
  representable (`src/violation.py`). `validate_violation.py` compares the
  result with two references (`results/validation_violation.csv`). The first
  reference is crude Monte Carlo with 1e8 samples at three decisions with
  V = 1e-3, 1e-4, and 1e-5. The result exceeds the Monte Carlo estimates by
  0.5%, 0.9%, and 4.2%, and the relative standard errors of the Monte Carlo
  estimates are 0.3%, 1.0%, and 3.2%. The second reference is adaptive
  quadrature (`scipy.integrate.quad`) at five decisions with V between 0.38
  and 2.8e-18, where the relative differences are below 1e-12 in absolute
  value.
* **Failure.** A trial fails if V(x_hat) > eps. `results/summary.csv` reports
  the failure frequency together with a 95% Wilson confidence interval.
* **Feasibility guarantee.** Let F(a) = {x : V(x) <= a}, and let X be the
  decision set. The solution of the decision-scaled SA with N samples belongs
  to X ∩ s F(eps_bar(N, beta)), the set of all x in X with V(x / s) <=
  eps_bar(N, beta), with probability at least 1 - beta, by the feasibility
  guarantee of the classical SA applied to the scaled scenario program. Hence,
  the failure probability of the decision-scaled SA is at most beta whenever

      X ∩ s F(eps_bar(N, beta))  ⊆  X ∩ F(eps).

  For the value of s above, this inclusion is the first inclusion of the
  asymptotic scaling property at the risk level eps. `guarantee_check.py`
  checks the inclusion for every eps and N with s > 1. The inclusion holds if
  and only if sup_V <= eps, where sup_V is the supremum of V(x) over all x in X
  with V(x / s) <= eps_bar(N, beta). Since V is nonincreasing in x_w and in
  x_h, sup_V is the maximum over x_w of V((x_w, h(x_w))), where h(x_w) is the
  smallest admissible x_h and is obtained by root finding. The maximum is
  computed on a grid of 201 values of x_w, followed by a bounded scalar
  maximization (`results/guarantee.csv`). If s = 1, the feasibility guarantee
  of the classical SA applies. For eps = 1e-3, 1e-4, and 1e-5, the inclusion
  holds for the values of N of the grid with N >= 1000, N >= 5000, and N >=
  2e4, respectively, with sup_V / eps between 0.41 and 0.98, and it fails for
  the 6 smaller values of N of the grids, with sup_V / eps between 1.12 and
  3.18. In all cases, the maximum is attained at x_w = 0.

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
    python guarantee_check.py                 # results/guarantee.csv
    python make_figure.py                     # results/figures/short_column.pdf and .png
    python validate_violation.py              # results/validation_violation.csv
    python verify_solver.py                   # optional, results/validation_solver.csv
    python environment_info.py                # optional, results/environment.json

With pip, `verify_solver.py` additionally requires
`pip install -r ../requirements-validation.txt`. `environment_info.py` replaces
the record of the reference run by the software versions and the machine of
the rerun.

## Result files

| File | Content |
|---|---|
| `results/raw_results.csv` | One row per (eps, N, trial, method): s, eps_bar, solution (x_w, x_h), cost x_w + x_h, V, log10 V, failure indicator (`violated`), solve time, number of constraint-generation iterations, number of constraints in the final subset, KKT residual, and evaluation time of V. The column `V_rel_se` is 0 because V is computed by deterministic integration. |
| `results/summary.csv` | One row per (eps, N, method): number of failures, failure frequency with Wilson confidence interval, quantiles and mean of V and of the cost, solve-time statistics, and largest KKT residual. The columns `failure_freq_V_gt_0.9eps` and `failure_freq_V_gt_1.1eps` report the failure frequency with the threshold eps replaced by 0.9 eps and 1.1 eps. |
| `results/guarantee.csv` | One row per (eps, N): s, eps_bar, sup_V, sup_V / eps, the maximizer (x_w, x_h), and the indicator `guaranteed`, which equals 1 if s = 1 or sup_V <= eps. The columns from sup_V to the maximizer are empty if s = 1. |
| `results/figures/short_column.pdf` | Figure 1 of the paper. In each panel of the failure-frequency row, the red vertical line marks the smallest N of the grid such that `guaranteed` equals 1 for this N and for every larger N of the grid. |
| `results/validation_violation.csv` | Accuracy check of the violation probability |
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
* Solve times include the checks of all sampled constraints and exclude the
  sampling.
* The per-chunk files written by `run_experiment.py` (`results/raw/`) are
  intermediate and are not distributed. Without these files, `aggregate.py`
  computes `summary.csv` from the distributed `raw_results.csv`.

## Reference run and rerun

The distributed results were produced with the settings above on the machine
described in `results/environment.json` (two CPU cores).
`run_experiment.py --workers 2` took 1003 s (`results/run_log.txt`), with the
environment variables `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, and
`MKL_NUM_THREADS` set to 1.

A rerun reproduces the distributed results up to floating-point effects, not
necessarily bit for bit. In a rerun of the first 20 trials in
a single process, without setting these environment variables, all 1,200 failure
indicators coincided with the distributed ones, the components of the
solutions differed from the distributed ones by at most 6.2e-13, and the
values of V differed by at most 1.8e-11 in relative terms.
