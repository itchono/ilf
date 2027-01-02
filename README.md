# Impulsive Lyapunov Feedback for Orbit Transfers

Python implementation of **Impulsive Lyapunov Feedback (ILF)** accompanying the conference paper
*"Impulsive Orbit Transfers Through Transformation of Continuous-Thrust Lyapunov Feedback"* to be presented at SFM 2027.

ILF converts continuous-thrust Lyapunov guidance laws (such as the Q-law and the
modified CCM law) into sequences of impulsive maneuvers. The next impulse time is chosen
by minimizing the Lie derivative of the control Lyapunov function (CLF) over the upcoming
orbit, and the impulse vector is obtained from a damped Newton step projected through the
Gauss variational equations:

```math
\Delta \mathbf{v}_k =
-\left(\mathbf{G}^T \mathbf{H}_V \mathbf{G} + \gamma V \mathbf{I}\right)^{-1}
\mathbf{G}^T \nabla V .
```

The damping parameter `γ` trades off impulse magnitude against time of flight, and the
number and timing of impulses are determined automatically by the feedback law.

## Architecture

All internal guidance and propagation math is performed in canonical ILF units
(`LU = 6378.137 km`, `TU = sqrt(LU^3 / MU_EARTH)`, `mu = 1`). Public simulation boundaries
take and return dimensional SI states (metres, seconds, radians) and SI trajectories/results.
Keplerian elements are ordered `[a, e, i, raan, argp, nu]`, modified equinoctial elements
(MEE) `[a, f, g, h, k, L]`, and Cartesian states `[r, v]`.

```text
src/ilf/
  nondim.py           Canonical unit conversions (LU, TU, Earth mu)
  converters.py       Cartesian / Keplerian / MEE conversions and LVLH rotations
  gve.py              Gauss variational equations (Keplerian and MEE forms)
  orbit.py            Universal-variable two-body propagation (Stumpff functions, Lagrange f/g)
  lambert.py          JAX implementation of Izzo's Lambert solver (multi-rev)
  maneuvers.py        Hohmann transfer and multi-rev Lambert rendezvous planning/merging
  states.py           Shared canonical state conversions, impulses, and propagation dispatch
  sequence.py         ImpulseSequence: SI impulse storage, propagation, sampling, LaTeX table
  trajectory.py       SI public containers: Trajectory, TrajectoryMetrics, DiscreteResult
  plotting.py         Headless-safe Matplotlib helpers and standard ILF figure sizes
  plotstyle.mplstyle  Bundled publication plot style
  j2.py               J2 acceleration/secular rates, adaptive diffrax propagation, J2 sampling
  rendezvous.py       Two-body rendezvous workflow, RendezvousConfig, terminal J2 evaluator, J2 case presets
  guidance/
    framework.py      ContinuousGuidance / DiscreteGuidance (effectivity scan, wait, impulse)
    ccm.py            CCM / ICCM Cartesian CLF definition
    qlaw.py           QLaw / IQLaw MEE CLF definition and est_dv_go estimator
    ilgen.py          Ilgen / ImpIlgen MEE CLF definition (no Keplerian Ilgen variant)
    laws.py           Registered public laws: CCM, ICCM, QLaw, IQLaw, Ilgen, ImpIlgen
    phasing.py        Naasz target-SMA phasing helpers and wrapped angle helpers
  sim/
    discrete_sim.py           propagate_discrete_guidance (fixed target, two-body)
    discrete_sim_j2.py        propagate_discrete_guidance_j2 (DiscreteResult, J2 on/off)
    rendezvous_sim.py         propagate_discrete_guidance_rendezvous (moving target, two-body)
    rendezvous_sim_j2.py      propagate_discrete_guidance_rendezvous_j2 (moving target + J2)
    continuous_sim.py         propagate_continuous_guidance (diffrax continuous thrust)
  studies/
    cases.py          Wide-case generation, validation, CSV/sidecar metadata I/O
    mc.py             CampaignEngine/run_campaign, wide CSV schema, statuses, resume
    legacy.py         Legacy 16/18-column constants and draw/row helpers
    postprocess.py    Legacy and wide postprocessing, summaries, taxonomy, plots
    gamma_sweep.py    Gamma sweep runner, metadata, summaries, and plots
    mc_paper.py       E2 campaign summaries, est_dv_go estimator stats, paper figures
    optimal.py        E9 phase-free orbit-element matching (DE/SLSQP, Lambert)
  utils/min_scalar.py Bounded scalar minimization used by effectivity timing
scripts/              Standalone headless argparse CLI scripts (see below)
tests/                Pytest suite
```

### Guidance laws and discrete simulation

Every continuous law has a discrete impulse counterpart sharing the same CLF and parameters:

- `CCM` / `ICCM` — Cartesian angular momentum + eccentricity vector CLF (`k`, `kp`, `wp`, `rp_min`).
- `QLaw` / `IQLaw` — modified equinoctial proximity quotient (`woe`, `kp`, `wp`, `rp_min`, `deadband`).
- `Ilgen` / `ImpIlgen` — MEE quadratic CLF (`W`, `kp`, `wp`, `rp_min`); both use the MEE state
  `[a, f, g, h, k, L]`. There is no Keplerian-form Ilgen implementation.

`DiscreteGuidance` computes the effectivity over the next orbit (time for Cartesian, true
anomaly/longitude for element states) via bounded scalar minimization to choose the wait
time, then applies a damped-Newton impulse using the current `gamma`. The
`augment_target` hook is available for target modification; rendezvous Naasz phasing
augments the target MEE explicitly in the rendezvous simulators.

`propagate_discrete_guidance(...)` (fixed target, analytic two-body between impulses)
returns `(ImpulseSequence, clf_values)`, where `clf_values` is aligned as
`[clf_initial, clf_after_step_0, ...]` with length `len(sequence) + 1`. A non-finite step is
excluded and stops execution, returning the finite active prefix.

### Public SI contracts

- `ImpulseSequence` (`ilf.sequence`) — dimensional impulse times (s) and inertial delta-v (m/s),
  propagation/sampling helpers, 3D plotting, and `as_latex_table`.
- `Trajectory` (`ilf.trajectory`) — SI state history (`cartesian`, `kep`, or `mee`), optional
  controls, metadata, linear sampling, and element history conversion.
- `TrajectoryMetrics` (`ilf.trajectory`) — standard scalar metrics: total ToF/delta-v, impulse
  count, initial/final CLF, convergence, final states, and normalized MEE element errors.
- `DiscreteResult` (`ilf.trajectory`) — general discrete-simulator container holding the
  `ImpulseSequence`, Cartesian SI chaser/target `Trajectory` objects, CLF history, `extras`
  (branch-specific SI/radian diagnostics), and `metadata`.

The containers copy inputs and metadata arrays at the boundary (JAX arrays are converted to
NumPy) so returned results do not alias caller state.

### Plotting and headless behavior

`ilf.plotting` provides `FIG_SMALL = (3.5, 2.5)`, `FIG_LARGE = (7.0, 5.0)`, a bundled
`plotstyle.mplstyle`, shared plotting helpers (`apply_style`, `finish_figure`,
`plot_elements`, `plot_clf`, `plot_impulse_stem`, `plot_trajectory_3d`,
`plot_control_history`), and robust-range helpers (`DEFAULT_PLOT_PERCENTILES`, `RobustLimits`,
`robust_limits`, `validate_percentiles`, `parse_percentiles`). `plot_trajectory_3d` hides
axes, ticks, labels, panes, and grid lines (`set_axis_off()`) for a decluttered 3D view while
keeping the trajectory, Earth wireframe, target, impulses, and time colorbar. Element-grid
figures use the standard 2×3 layout (`plot_elements`, `FIG_LARGE`); there are no 3×3 grids.
Angular elements (Keplerian `raan`, `argp`, `nu`; MEE `L`) are wrapped to `[0, 360)` for
display only, for both chaser and target, so mixed converter conventions stay aligned.
Helpers accept SI inputs, save PDFs at 300 dpi with `bbox_inches="tight"`, and close figures
by default. `show=True` is an explicit opt-in and is the only place `plt.show()` is called;
all scripts select the non-interactive Agg backend and never block on display. The legacy
`ImpulseSequence.plot_trajectory(t)` call without `save_path` still warns and shows
interactively to preserve backward compatibility; scripts always pass `save_path` and
`show=False`.

### J2 dynamics and propagation

`ilf.j2` implements Earth J2 in canonical and SI-aware form:

- `j2_accel_cart`, `mee_j2_lvlh`, and `kep_secular_j2` for perturbation acceleration and
  first-order secular RAAN/argument-of-periapsis rates (adapted from the author's
  `hindsight` J2 module).
- `propagate_j2(dt, state_cart, *, j2, mu, r_body, rtol, atol, max_steps, solver)` —
  adaptive diffrax integration of two-body + J2 in canonical Cartesian coordinates. It
  returns a `J2PropagationResult` with explicit status handling (`ok`, `dt_zero`,
  `max_steps`, `solver_failed`, `nonfinite`, `invalid_dt`). On failure the returned state is
  the unchanged input state with `success=False` and the status reported; no unreported NaN
  state is returned.
- `sample_j2_trajectory(cart0_si, times, *, impulse_times, impulse_vals, ...)` — sequential
  adaptive J2 propagation in SI units for dense sampling, never two-body interpolation of
  the impulse sequence.
- `predict_target_state_secular_j2` — first-order doubly-averaged secular-J2 target
  predictor (osculating elements treated as mean; optional J2 mean-motion term disabled by
  default).

`propagate_discrete_guidance_j2(...)` returns a `DiscreteResult` with dense Cartesian SI
trajectories. The target is held fixed by default (static-target orbit transfer); pass
`propagate_target=True` to propagate it passively under two-body + J2. Propagation failures
stop active continuation without applying the failed impulse, report
`propagation_status`, and set `converged=False`. There are no separation or target-drift
diagnostics for the fixed-target orbit-transfer case.

`scripts/paper_j2_fixed_target.py` runs the lower-inclination `strong50` case (from the
shared `J2_RENDEZVOUS_CASES` preset in `ilf.rendezvous`) with a fixed target
(`propagate_target=False`), `gamma=100`, `max_steps=50`, and `conv_tol=1e-6`, comparing J2
off (`7` impulses, `2011.59 m/s`, `6.889 h`, CLF `2.514e-7`) and J2 on (`11` impulses,
`2043.38 m/s`, `11.113 h`, CLF `4.094e-7`). It writes a 2x3 Keplerian/CLF paper figure and
metrics CSV under `results/paper_assets/j2/`.

`propagate_continuous_guidance(...)` (`ilf.sim.continuous_sim`) integrates MEE dynamics
`x_dot = A(x) @ (u_thrust + u_j2) + b(x)` with diffrax and returns a `ContinuousResult`
(statuses `converged`, `max_time`, `max_steps`, `nonfinite`, `solver_failed`, integrated
delta-v, thrust duration, solver stats). `scripts/continuous_comparison.py` compares each
continuous law with its discrete counterpart (with optional `--j2`) and writes
`comparison_metrics.csv` plus headless PDFs.

### J2 rendezvous

`propagate_discrete_guidance_rendezvous_j2(...)` propagates both chaser and moving target
under J2 using adaptive diffrax propagation. Wait selection and pre-impulse CLF use the
step-start target (Naasz-augmented when `phasing_k > 0`); the impulse and post-impulse CLF
use the impulse-epoch target. `phase_tol=None` (default) is the IQLaw orbit-matching stage:
stopping is CLF-only and the phase gate is disabled. Direct phase-aware operation requires
a finite positive `phase_tol`: stopping then requires both `clf <= conv_tol` and
`|wrap(L_chaser - L_target)| <= phase_tol`. Results report CLF/phase convergence flags,
termination reason, final separation/phase/relative-velocity error, and an honest
`physical_converged` diagnostic.

`rendezvous_sim_j2.py` is exercised by `scripts/j2_rendezvous.py` on the `paper`,
`strong50`, and `high70` cases in `traditional`, `hybrid`, and `direct` modes. Traditional
and hybrid run the J2 IQLaw stage once and reuse it for two terminal Lambert strategies:
a two-body-target baseline and a secular-J2 aim-ahead plan. Aim-ahead is a first-order
approximation, not a guaranteed improvement: it improves target prediction for
`strong50`/`high70` but worsens it for `paper` in the verified matrix. `direct` mode runs
phase-aware J2 IQLaw with no Lambert terminal. The named case presets are shared through
`ilf.rendezvous.J2_RENDEZVOUS_CASES` and `get_j2_rendezvous_case(name)` (copied states;
all presets keep periapsis above `6878 km`). `scripts/iqlaw_rendezvous.py` provides the
two-body equivalent workflow (`RendezvousConfig`, `run_rendezvous`) for hybrid,
traditional, and direct modes. `RendezvousConfig` is Earth-only (`mu` must equal
`MU_EARTH`).

`scripts/paper_j2_rendezvous_assets.py` reads the current 15-row J2 rendezvous matrix CSV
and writes the compact E7 paper assets under `results/paper_assets/j2/`:
`j2_rendezvous_table.tex` (group-wrapped `\scriptsize` `tblr` fragment with the six
terminal baseline/aim rows and aim-minus-baseline deltas for separation, total delta-v,
and prediction error — direct rows and other columns stay in CSV),
`j2_rendezvous_compact.csv` (all matrix rows with a reduced column set including direct),
and the full merged-Lambert `j2_rendezvous_phase.pdf` sample plot for `paper`/`hybrid`
(merged IQLaw + terminal `dv1`/`dv2` impulse sequence propagated under J2 with
`sample_j2_trajectory`) plus `j2_rendezvous_phase_history.csv` and
`j2_rendezvous_phase_trajectory.npz`. `--skip-phase` regenerates only the table/CSV.

`evaluate_j2_terminal_rendezvous` evaluates a terminal Lambert leg with actual J2
propagation and reports separation, velocity error, phase difference, target prediction
error, chaser J2 deviation, and Lambert residuals; it requires `mu = 1.0` (ILF canonical
Earth scaling) for both `units="canonical"` and `units="si"`.

### Monte Carlo studies

Case generation (`scripts/generate_cases.py`, `ilf.studies.cases`) draws wide-baseline
low-Earth-orbit cases with a fixed draw order and seed (`--seed` default `20261231`). The CSV
has 13 columns: `case_id, ch_a, ch_e, ch_i, ch_raan, ch_argp, ch_nu, tg_a, tg_e, tg_i,
tg_raan, tg_argp, tg_nu` (metres and radians), with `a`, `e`, `i`, angles, and spawn-offset
bounds validated against `rp_min = 6878e3 m`. A sibling `<stem>.meta.json` sidecar records
seed, count, ranges, bounds, draw order, and columns. Generated cases/results live under
gitignored `results/`.

`scripts/monte_carlo.py` (`ilf.studies.mc`) runs ICCM, IQLaw, or ImpIlgen on a wide cases
CSV. The wide CSV schema is the legacy 16 columns (`ch_*`, `tg_*`, `total_dv` in m/s,
`total_tof` in s, `num_steps`, `initial_lyapunov_value`) plus
`converged, final_clf, case_id, law, gamma, status, failure_reason, max_impulse_dv,
final_rp` (`final_rp` in metres). `status` is one of `converged`, `max_steps`, `nonfinite`,
or `exception`; failure rows write NaN metrics and a reason without aborting the campaign.
`--resume` skips completed `(case_id, law, gamma)` keys and appends missing rows. Default
per-law gammas and `max_steps`:

| law | state type | default gamma | main MC `max_steps` |
|---|---|---:|---:|
| `iccm` | cartesian | 200 | 50 |
| `iqlaw` | mee | 100 | 50 |
| `impilgen` | mee | 50 | 50 |

`scripts/monte_carlo_postprocess.py` auto-detects the legacy 16/18-column format (preserving
finite/`total_dv < 4000 m/s`/`initial_lyapunov_value < 1` filters and `mc_results.pdf` /
`mc_est.pdf` outputs) versus the wide schema. Wide mode applies no legacy filters and
writes `summary.csv` (per-law status counts, unique problem-category counts, conditional
converged delta-v/ToF/step statistics), `summary.txt`, `problem_cases.csv` (all flagged rows
with categories), aggregate diagnostic PDFs, and bounded representative problem-case PDFs.
Taxonomy categories are `max_steps_near_tol`, `max_steps_stalled`, `nonfinite`, `exception`,
`clf_growth`, `huge_dv`, `huge_tof`, `near_singular`, and `final_rp_below_rp_min`
(thresholds configurable on the CLI). `summary.csv` column names are unique: status counts
cover `n_nonfinite`/`n_exception` once and category columns cover the remaining flags.
Wide-mode aggregate plots use robust percentile axis bounds (default 0.5–99.5,
configurable with `--plot-percentiles LOWER,UPPER`; the option applies to wide mode only
and legacy 16/18-column postprocessing keeps its fixed filters and legacy plots) so
extreme runs do not flatten trends. Log axes are used only for ToF ECDF/distributions
(ToF x-axis with geometric histogram bins and log box y-axis; Δv remains linear including
zero) and initial-CLF x-axes (`initial_clf_vs_dv.pdf` and the initial-CLF failure-rate
panel, which bins in log space). The `est_dv_vs_actual.pdf` ratio panel is a linear
histogram of `ln(ratio)`, not a log axis.
Per-law failure-rate curves use adaptive y-limits; clipped ranges/counts are annotated
on the figures (boxplot fliers hidden). `est_dv_vs_actual.pdf` pairs a linear-axis hexbin
with an ideal line and a `±1σ_ln` geometric wedge (labeled with GSD) with the linear
`ln(ratio)` histogram and scaled normal fit. Plot bounds/annotations do not alter computed
summary statistics or CSV data.

`scripts/mc_campaign_stats.py` (`ilf.studies.mc_paper`) summarizes a wide campaign
(e.g. the E2 `gamma=100`, `max_steps=200` run in `results/mc_wide_g100_s200/`) and
writes `summary.csv`/`summary.txt` (per-law status counts, success rate, and
conditional converged plus finite-all quantiles for delta-v, ToF, and impulse
count) and `estimator_stats.csv`. Estimator statistics evaluate the Q-law
`est_dv_go` estimate for every law (not only ICCM/IQLaw) via the shared
`estimate_dv_ms` helper using global `LU`/`TU` scaling, and report per-law
`N_converged`, `N_finite_all`, geometric mean ratio
`mu_g = exp(mean(ln(est/actual)))`, `GSD = exp(std(ln(est/actual)))`, median
and mean ratios, and mean/median actual and estimated delta-v; converged rows
are primary and finite-all rows (including finite non-converged metrics) are
included as a reference. `scripts/paper_mc_figures.py` writes the E2 3x3 paper
figure grid under `results/paper_assets/e2/`: per-law 3.5x2.5 in
`mc_<law>_clf_dv.pdf` (initial CLF vs total delta-v, log x),
`mc_<law>_est_vs_actual.pdf` (log-log estimated vs actual delta-v with identity
line and `+/-1 sigma_ln` geometric wedge around `mu_g`), and
`mc_<law>_logratio.pdf` (`ln(est/actual)` histogram with scaled normal fit and
mean line), plus `mc_grid.pdf` (3x3 grid with row/column labels). Panels use
converged rows, explicit law colors (IMCCM `tab:blue`, IQ-law `tab:orange`,
IM-Ilgen `tab:green`), no titles, and robust 0.5-99.5 percentile bounds with
clipped-count annotations.

`scripts/gamma_sweep.py` (`ilf.studies.gamma_sweep`) runs a shared geometric gamma grid
(default 15 points, `np.geomspace(5, 2000, 15)`) across laws on the first `--n-cases`
(default 500) rows of the cases CSV. **The gamma sweep defaults to `max_steps=200` while
the main wide Monte Carlo runners default to `50`**; `metadata.json`, `summary.txt`, and
the summary columns record this difference, so failure counts are not directly comparable
between the two campaigns. Per-law checkpoints `gamma_<law>.csv` use the wide schema, with
`--resume` keyed by `(case_id, law, gamma)`. On resume, existing metadata is merged
(laws/gammas/case ids preserved) and each run is appended to `runs`; a non-resume rerun
starts fresh metadata and truncates the per-law log. `summary.csv` has one row per
`(law, gamma)` and `metadata.json` derives `gamma_grid` min/max/count/spacing from the
supplied gammas. `--postprocess-only` regenerates summaries/plots from existing checkpoint
CSVs; explicitly supplied `--max-steps`/`--conv-tol` override metadata values, otherwise
metadata values are used. Plots are per-law `eta_tof`, `eta_dv`, `eta_ratios`,
`dv_tof_scatter`, `success`, and a combined `eta` PDF. Metric panels use robust percentile
y-bounds (default 0.5–99.5 via `--plot-percentiles`) with log y-axes for ToF/Δv/ratios and a
log–log ToF–Δv scatter; clipped ranges/counts are annotated, and success curves label
`converged/N` per gamma with the overall rate in the title. Plot bounds do not change
computed summary statistics.

### Optimal orbit-matching comparison (E9)

`ilf.studies.optimal` implements a phase-free impulsive orbit-element-matching
formulation adapted from the author's `miro` feasible-iterate optimizer
(`miro/optimization.py`; ported with attribution and no runtime dependency).
The target is the five modified equinoctial elements `(a, f, g, h, k)` from
the paper target orbit; the final true longitude `L_f` is a free optimization
variable, so terminal phase is not constrained. For `N` impulse slots the
optimization vector has length `4N - 5`:

```text
x = [dt_1, ..., dt_N, dv_1(3), ..., dv_{N-2}(3), L_f]
```

The first `N - 2` impulses are free variables; the last two are determined by
a Lambert transfer from the coast state at the `(N - 1)`-th impulse epoch to
the target position at `L_f` and a terminal velocity match. Invalid or
non-finite evaluations (including nonpositive final Lambert segments) return
the penalty `1e9`; the Lambert leg is validated by propagation and required to
have relative position residual `<= 1e-6`. Bounds are
`dt_i in [0, T_max]` (default `T_max` = the IQ-law time of flight), free
delta-v components in `[-max_dv_per_impulse, +max_dv_per_impulse]` (default
`1200 m/s` per component), and `L_f in [0, 2*pi]`, with the linear constraint
`sum(dt_i) <= T_max`. Internal math uses canonical units (times in `TU`,
delta-vs in `LU/TU`, `mu = 1`) and all reported metrics are SI.

`scripts/optimal_comparison.py` runs the paper test case (`KEP0`, `KEPT`,
`gamma=100`, `N=5`) and compares:

1. IQ-law baseline (`1811.17 m/s`, `3.3484 h`, final CLF `7.18e-7`, final max
   scaled MEE error `9.54e-4`);
2. IQ-law-projected feasible seed (first `N - 2` impulses and all wait times
   kept, last two replaced by Lambert/velocity match at the IQ-law final
   longitude; exact target match, seed delta-v `1825.41 m/s`);
3. SLSQP gradient optimization seeded with the projected IQ-law vector;
4. differential evolution with miro defaults (`popsize=64`, `maxiter=100`,
   `init="sobol"`, `updating="deferred"`, `workers=1`, fixed `rng` seed) —
   reported both raw and after explicit SLSQP polish with the same bounds and
   linear constraint.

The script defaults are `--gamma 100`, `--seed 0`, `--de-maxiter 100`,
`--de-popsize 64`, `--workers 1`, `--max-dv-per-impulse 1200`,
`--conv-tol 1e-6`, `--output-dir results/paper_assets/e9`, and `--quick` (a
reduced-cost smoke configuration for tests). It writes under `--output-dir`:

- `optimal_comparison_metrics.csv`: one row per method with `n_impulses`,
  `n_effective_impulses` (impulses above `1 m/s`), total delta-v (m/s), ToF
  (s/h), max impulse/component delta-v, final true longitude `final_L_rad`
  and free-target value `L_f_rad`, `max_scaled_mee_error`
  (`max(|da|/a_t, |df|, |dg|, |dh|, |dk|)`), minimum radius/altitude,
  Lambert residual, final CLF (baseline only), success, iterations, function
  evaluations, and runtime.
- `optimal_solutions.npz`: canonical problem data, optimization vectors,
  impulse times/delta-vs for every method, and the IQ-law CLF history.
- `optimal_comparison_results.json`: settings, metrics, solution dictionaries,
  and optimizer diagnostics/messages.
- `optimal_comparison.pdf`: 2x3 figure using `FIG_LARGE`, no titles, explicit
  colors (IQ-law `tab:orange`, DE-optimized `tab:blue`, IQ-law-seeded optimal
  `tab:green`): panels 231-235 show Keplerian `a`, `e`, `i`, `Omega`, `omega`
  vs time with black dashed target lines, and panel 236 shows impulse
  magnitudes as ball-and-stick stems, with one shared legend.

Notes and caveats: the optimization can find local optima; with fixed `N=5`
slots, optimized solutions can place near-zero impulses in some slots (see
`n_effective_impulses`); raw differential evolution can be worse than the
IQ-law baseline; target phase is free in the optimized formulation; and the
greedy IQ-law baseline does not enforce exact terminal element matching.
Optimizer wall time is dominated by differential evolution (single worker;
`workers=-1` must not be used with JAX); see the runtime column and the
progress log for measured values.

## Setup

Regular Python:

```bash
python -m venv venv
source venv/bin/activate  # Linux/macOS
venv\Scripts\activate     # Windows
pip install -e .
```

uv:

```bash
uv venv venv
source venv/bin/activate  # Linux/macOS
venv\Scripts\activate     # Windows
uv pip install -e .
```

Core pinned numerical stack (`pyproject.toml`): `jax==0.12.2`, `diffrax==0.7.2`,
`equinox==0.13.8`, `optimistix==0.1.0`, `lineax==0.1.1`, `jaxtyping==0.3.11`,
`wadler-lindig==0.1.8`, `typing-extensions==4.16.0`, plus `matplotlib` and `tqdm`.
`ilf/__init__.py` enables JAX x64 and configures logging.

## Command-line scripts

All scripts are standalone `argparse` CLIs with deterministic inputs and headless PDF
outputs. Examples (use `MPLBACKEND=Agg` or rely on each script setting Agg):

```bash
# Basic two-body demos (paper test case)
python scripts/impilgen.py --output-dir /tmp/ilf_demo
python scripts/iqlaw.py --output-dir /tmp/ilf_demo
python scripts/iccm.py --output-dir /tmp/ilf_demo
python scripts/hohmann_transfer.py --output-dir /tmp/ilf_demo

# Two-body rendezvous (paper test case; modes hybrid, traditional, direct)
python scripts/iqlaw_rendezvous.py --mode hybrid --n-rev 3 --phasing-k 0.005 --output-dir /tmp/ilf_rv

# J2 discrete orbit transfer (fixed target default; --moving-target opts in)
python scripts/j2_discrete_sim.py --law iqlaw --output /tmp/ilf_j2/j2.pdf
python scripts/j2_discrete_sim.py --law iqlaw --moving-target --output /tmp/ilf_j2/j2_moving.pdf

# J2 rendezvous matrix (paper, strong50, high70; traditional, hybrid, direct)
python scripts/j2_rendezvous.py --output-dir /tmp/ilf_j2rv
python scripts/j2_rendezvous.py --quick --output-dir /tmp/ilf_j2rv_quick

# Continuous vs impulsive comparison
python scripts/continuous_comparison.py --quick --output-dir /tmp/ilf_cmp
python scripts/continuous_comparison.py --quick --j2 --output-dir /tmp/ilf_cmp_j2

# Wide case generation and Monte Carlo campaigns
python scripts/generate_cases.py --n 10000 --seed 20261231 --output results/cases_wide_10000.csv
python scripts/monte_carlo.py --law iccm --cases results/cases_wide_10000.csv \
  --max-steps 50 --conv-tol 1e-6 --resume --output results/mc_wide/iccm_gamma200.csv
python scripts/monte_carlo.py --law iqlaw --limit 3 --cases results/cases_wide_10000.csv \
  --output /tmp/ilf_mc/iqlaw.csv
python scripts/monte_carlo_postprocess.py results/mc_wide/all_laws.csv \
  --output-dir results/mc_wide/post

# E2 paper campaign (all laws at gamma=100, max_steps=200), stats, and figures
python scripts/monte_carlo.py --law iccm --gamma 100 --max-steps 200 \
  --conv-tol 1e-6 --cases results/cases_wide_10000.csv --resume \
  --output results/mc_wide_g100_s200/iccm_gamma100.csv
python scripts/mc_campaign_stats.py --input-dir results/mc_wide_g100_s200
python scripts/paper_mc_figures.py --input-dir results/mc_wide_g100_s200 \
  --output-dir results/paper_assets/e2

# Gamma sweep and postprocess-only regeneration
python scripts/gamma_sweep.py --cases results/cases_wide_10000.csv --n-cases 500 \
  --max-steps 200 --conv-tol 1e-6 --output-dir results/mc_gamma --resume
python scripts/gamma_sweep.py --postprocess-only --law iccm \
  --output-dir results/mc_gamma

# E9 optimal orbit-matching comparison (IQ-law vs DE and SLSQP-seeded)
python scripts/optimal_comparison.py --gamma 100 --output-dir results/paper_assets/e9
python scripts/optimal_comparison.py --quick --output-dir /tmp/ilf_e9

# Paper assets: merged two-body rendezvous, J2 fixed target, J2 rendezvous table/phase
python scripts/paper_rendezvous_assets.py --output-dir results/paper_assets/rendezvous
python scripts/paper_j2_fixed_target.py --output-dir results/paper_assets/j2
python scripts/paper_j2_rendezvous_assets.py \
  --metrics-csv results/j2_rendezvous/current/j2_rendezvous_metrics.csv \
  --output-dir results/paper_assets/j2
```

Script outputs:

- `impilgen.py`: concise stdout metrics, a LaTeX impulse table
  (`impilgen_table.tex`; includes the CLF column), and, when impulses are produced,
  `impilgen_trajectory.pdf`, `impilgen_elements.pdf` (2×3 MEE grid, chaser vs target), and
  `impilgen_impulses.pdf` (ball-and-stick stem) in `--output-dir` (no blocking display).
- `iqlaw.py`, `iccm.py`: concise stdout metrics, a LaTeX impulse table
  (`iqlaw_table.tex`, `iccm_table.tex`; both include the CLF column), and headless
  `*_trajectory.pdf`, `*_elements.pdf` (2×3 MEE for IQLaw, Keplerian for ICCM, chaser vs
  target), and `*_impulses.pdf` (ball-and-stick stem) in `--output-dir` (no blocking
  display).
- `hohmann_transfer.py`: concise stdout metrics, `hohmann_table.tex`, and
  `hohmann_trajectory.pdf` in `--output-dir` (no blocking display).
- `iqlaw_rendezvous.py`: `rendezvous_<mode>_table.tex` and trajectory/elements/phase/impulses
  PDFs in `--output-dir`.
- `j2_discrete_sim.py`: 4-page `j2_results.pdf` (2×3 MEE elements, CLF, impulses, 3D
  trajectory) plus per-case and J2-on/off comparison metrics; default fixed target,
  `--moving-target` opt-in.
- `j2_rendezvous.py`: `j2_rendezvous_metrics.csv` (columns include `terminal_separation_km`,
  `final_phase_rad`, `final_velocity_error_ms`, `target_prediction_error_km`,
  `chaser_j2_deviation_km`, Lambert residuals, direct convergence flags, `status`, `error`),
  LaTeX `tblr` `j2_rendezvous_summary.tex`, and five PDFs per case/mode
  (`trajectory`, `elements` 2×3, `phase`, `impulses`, `comparison`).
- `continuous_comparison.py`: `comparison_metrics.csv` and per-pair trajectory, 2×3
  elements, CLF, control, and impulse PDFs.
- `paper_single_case.py`: E1 paper assets under `results/paper_assets/e1/` by default —
  `metrics.csv` (discrete gamma=100 and continuous max_accel=0.001 rows),
  `iccm_table.tex`/`iqlaw_table.tex`/`impilgen_table.tex` (CLF column via `\num{...}`),
  `base_cases.pdf` (2×3 Keplerian elements and impulse ball-and-stick), and
  `base_cases_cont.pdf` (continuous solid vs discrete dashed with a secondary top
  impulsive time axis and CLF panel).
- `paper_gamma_figures.py`: E3 paper figures under `results/paper_assets/e3/` by default,
  read from `results/mc_gamma/` — `gamma_tradeoff.pdf` (1×2 median + IQR ToF and delta-v
  vs gamma for IMCCM/IQ-law/IM-Ilgen) and `gamma_iqlaw_scatter.pdf` (log-log IQ-law
  converged ToF vs delta-v colored by `log10(gamma)` with colorcet rainbow, robust
  0.5–99.5 percentile bounds, and clipped-count annotation).
- `mc_campaign_stats.py`: campaign summary outputs (`summary.csv`,
  `summary.txt`, `estimator_stats.csv`) for a combined wide CSV or campaign
  directory (default `results/mc_wide_g100_s200/`).
- `paper_mc_figures.py`: E2 estimator/CLF paper figures under
  `results/paper_assets/e2/` by default, read from `results/mc_wide_g100_s200/` —
  per-law `mc_<law>_{clf_dv,est_vs_actual,logratio}.pdf` (3.5×2.5 in, no
  titles, explicit law colors, converged rows, robust 0.5–99.5 bounds with
  clipped-count annotations) and combined 3×3 `mc_grid.pdf`.
- `optimal_comparison.py`: E9 paper assets under `results/paper_assets/e9/` by default —
  `optimal_comparison_metrics.csv`, `optimal_solutions.npz`,
  `optimal_comparison_results.json`, and 2×3 `optimal_comparison.pdf`
  (Keplerian elements and impulse ball-and-stick for IQ-law baseline,
  DE-optimized, and IQ-law-seeded optimal solutions).
- `paper_rendezvous_assets.py`: merged two-body rendezvous paper assets under
  `results/paper_assets/rendezvous/` by default — 1×3 `rendezvous_phase.pdf` (wrapped
  phase difference, separation on log scale, augmented target-SMA offset vs time; hybrid
  `tab:blue`, traditional `tab:orange`, representative direct `k=0.05` `tab:green`;
  guardrail direct `k=0.005` excluded from the figure), `rendezvous_metrics.csv`
  (mode, `k`, impulses, delta-v, ToF, final separation/phase/velocity error, note, all
  four runs including the `k=0.005` guardrail), and
  `rendezvous_phase_histories.csv`/`.npz`.
- `paper_j2_fixed_target.py`: strong50 fixed-target J2 off/on paper assets under
  `results/paper_assets/j2/` by default — 2×3 `j2_fixed_target.pdf` (Keplerian
  `a/e/i/Omega/omega` with wrapped angles, target black dashed, semilog CLF, explicit
  `tab:blue`/`tab:orange`) and `j2_fixed_target_metrics.csv`.
- `paper_j2_rendezvous_assets.py`: E7 J2 rendezvous paper assets under
  `results/paper_assets/j2/` by default — `j2_rendezvous_table.tex`,
  `j2_rendezvous_compact.csv`, full merged-Lambert `j2_rendezvous_phase.pdf`,
  `j2_rendezvous_phase_history.csv`, and `j2_rendezvous_phase_trajectory.npz`.
- `generate_cases.py`: cases CSV plus sibling `.meta.json`; `monte_carlo.py`: wide CSV
  schema above; `monte_carlo_postprocess.py`: legacy `mc_results.pdf`/`mc_est.pdf` or wide
  `summary.csv`/`summary.txt`/`problem_cases.csv` plus aggregate and problem-case PDFs;
  `gamma_sweep.py`: `gamma_<law>.csv`/`.log`, `metadata.json`, `summary.csv`/`.txt`, and
  per-law PDFs.

## Development

```bash
source venv/bin/activate
pytest -q
ruff check src tests scripts
```

Known pre-existing test note: `tests/test_min_scalar.py` mixed int/float bound dtype test
may fail on some JAX/Python combinations (JAX 0.12 mixed int/float bounds while_loop dtype
error) and is not treated as a regression. Session scaffolding (`AGENTS.md`,
`SESSION_PLAN.*`, `SESSION_PROGRESS.md`, `COMPANION_WRITEUP.*`) and generated `results/` /
`outputs/` artifacts are not part of the library API.
