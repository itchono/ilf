"""Compare IQ-law with optimized impulsive orbit-element matching (E9).

Runs the paper test case with the impulsive Q-law (``gamma=100`` default,
five impulse slots) and constructs phase-free orbit-element-matching
solutions with the same number of impulse slots:

1. IQ-law baseline (``propagate_discrete_guidance``).
2. IQ-law-projected feasible seed (first ``N - 2`` impulses kept, last two
   replaced by Lambert/velocity match at the IQ-law final true longitude).
3. Gradient-based optimal solution (scipy SLSQP seeded with the projected
   IQ-law vector).
4. Differential-evolution raw solution (miro defaults: ``popsize=64``,
   ``maxiter=100``, ``init="sobol"``, ``updating="deferred"``, single worker,
   fixed seed).
5. Differential-evolution plus SLSQP polish (DE-optimized).

Target constraints are the five modified equinoctial elements
``(a, f, g, h, k)``; the final true longitude ``L_f`` is free.  The final
two impulses are solved by Lambert/velocity matching, and invalid Lambert
legs are penalized.  Bounds are ``Delta_t_i in [0, T_max]`` (default
``T_max`` = IQ-law ToF), free delta-v components in
``[-max_dv_per_impulse, +max_dv_per_impulse]`` (default 1200 m/s per
component), and ``L_f in [0, 2*pi]`` with a total-time constraint
``sum(Delta_t) <= T_max``.

Outputs under ``--output-dir`` (default ``results/paper_assets/e9``):

- ``optimal_comparison_metrics.csv``: one row per method (baseline, projected
  seed, gradient, raw DE, DE+polish).
- ``optimal_solutions.npz``: impulse times/delta-vs, optimization vectors,
  and canonical problem data.
- ``optimal_comparison_results.json``: settings, metrics, and optimizer
  diagnostics.
- ``optimal_comparison.pdf``: 2x3 Keplerian-element and impulse
  ball-and-stick figure for the IQ-law baseline, DE-optimized, and
  IQ-law-seeded optimal solutions.
"""

import argparse
import csv
import json
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import jax.numpy as jnp
import numpy as np
from matplotlib import pyplot as plt

from ilf.converters import (
    cartesian_to_mee,
    keplerian_to_cartesian,
    keplerian_to_mee,
)
from ilf.guidance import IQLaw
from ilf.nondim import MU_EARTH
from ilf.plotting import FIG_LARGE, apply_style, finish_figure
from ilf.sequence import ImpulseSequence
from ilf.sim import propagate_discrete_guidance
from ilf.studies import optimal

# Paper test-case dimensional Keplerian states [a(m), e, i, raan, argp, nu].
KEP0 = np.array([7164040.5518, 0.0019, 1.5079, 2.8765, 0.8909, 5.3923])
KEPT = np.array([6989199.3166, 0.0030, 1.5081, 2.6417, 2.1655, 1.8687])
RP_MIN = 6878e3
MAX_STEPS_DEFAULT = 50

GAMMA_DEFAULT = 100.0
CONV_TOL_DEFAULT = 1e-6
SEED_DEFAULT = 0
DE_MAXITER_DEFAULT = 100
DE_POPSIZE_DEFAULT = 64
WORKERS_DEFAULT = 1
MAX_DV_PER_IMPULSE_MS_DEFAULT = 1200.0
SLSQP_MAXITER_DEFAULT = 300
N_SAMPLES_DEFAULT = 600
DEFAULT_OUTPUT_DIR = Path("results/paper_assets/e9")

QUICK_DE_MAXITER = 2
QUICK_DE_POPSIZE = 4
QUICK_SLSQP_MAXITER = 20

# Explicit colors: the ILF plot style maps the default color cycle to black.
IQ_LAW_COLOR = "tab:orange"
DE_COLOR = "tab:blue"
SEEDED_COLOR = "tab:green"

METRICS_FILENAME = "optimal_comparison_metrics.csv"
SOLUTIONS_FILENAME = "optimal_solutions.npz"
RESULTS_FILENAME = "optimal_comparison_results.json"
FIGURE_FILENAME = "optimal_comparison.pdf"

METRICS_COLUMNS = [
    "method",
    "label",
    "n_impulses",
    "n_effective_impulses",
    "total_dv_ms",
    "total_tof_s",
    "total_tof_h",
    "max_impulse_dv_ms",
    "max_component_dv_ms",
    "final_L_rad",
    "L_f_rad",
    "max_scaled_mee_error",
    "min_radius_km",
    "min_altitude_km",
    "lambert_residual",
    "final_clf",
    "success",
    "iterations",
    "nfev",
    "runtime_s",
]

# Keplerian panels 231-235: (element key, y label, scale, is_angle).
_KEP_PANELS: tuple[tuple[str, str, float, bool], ...] = (
    ("a", "a (km)", 1e-3, False),
    ("e", "e", 1.0, False),
    ("i", "i (deg)", 180.0 / np.pi, False),
    ("raan", r"$\Omega$ (deg)", 1.0, True),
    ("argp", r"$\omega$ (deg)", 1.0, True),
)


@dataclass(frozen=True)
class ComparisonRun:
    """Sampled comparison solution and its precomputed display data."""

    key: str
    label: str
    color: str
    sequence: ImpulseSequence
    elements: dict[str, np.ndarray]
    times_h: np.ndarray


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse and validate command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Run the E9 comparison of IQ-law against optimized impulsive "
            "orbit-element-matching solutions on the paper test case."
        )
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=GAMMA_DEFAULT,
        help=f"IQ-law damping gamma (default: {GAMMA_DEFAULT:g}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED_DEFAULT,
        help=f"Deterministic DE RNG seed (default: {SEED_DEFAULT}).",
    )
    parser.add_argument(
        "--de-maxiter",
        type=int,
        default=DE_MAXITER_DEFAULT,
        help=(
            "Maximum differential-evolution generations "
            f"(default: {DE_MAXITER_DEFAULT})."
        ),
    )
    parser.add_argument(
        "--de-popsize",
        type=int,
        default=DE_POPSIZE_DEFAULT,
        help=(
            "Differential-evolution population multiplier "
            f"(default: {DE_POPSIZE_DEFAULT})."
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=WORKERS_DEFAULT,
        help=(
            "DE worker processes; keep positive for JAX safety "
            f"(default: {WORKERS_DEFAULT})."
        ),
    )
    parser.add_argument(
        "--max-dv-per-impulse",
        type=float,
        default=MAX_DV_PER_IMPULSE_MS_DEFAULT,
        help=(
            "Bound on each free delta-v component in m/s "
            f"(default: {MAX_DV_PER_IMPULSE_MS_DEFAULT:g})."
        ),
    )
    parser.add_argument(
        "--conv-tol",
        type=float,
        default=CONV_TOL_DEFAULT,
        help=f"IQ-law CLF convergence tolerance (default: {CONV_TOL_DEFAULT:g}).",
    )
    parser.add_argument(
        "--slsqp-maxiter",
        type=int,
        default=SLSQP_MAXITER_DEFAULT,
        help=(
            "Maximum SLSQP iterations for gradient optimization and polish "
            f"(default: {SLSQP_MAXITER_DEFAULT})."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for E9 assets (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help=(
            "Run a reduced-cost smoke configuration "
            f"(DE maxiter <= {QUICK_DE_MAXITER}, popsize <= "
            f"{QUICK_DE_POPSIZE}, SLSQP maxiter <= {QUICK_SLSQP_MAXITER})."
        ),
    )
    args = parser.parse_args(argv)
    if not math.isfinite(args.gamma) or args.gamma <= 0.0:
        parser.error("--gamma must be positive and finite")
    if not math.isfinite(args.conv_tol) or args.conv_tol <= 0.0:
        parser.error("--conv-tol must be positive and finite")
    if args.de_maxiter < 1:
        parser.error("--de-maxiter must be >= 1")
    if args.de_popsize < 1:
        parser.error("--de-popsize must be >= 1")
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    if (
        not math.isfinite(args.max_dv_per_impulse)
        or args.max_dv_per_impulse <= 0.0
    ):
        parser.error("--max-dv-per-impulse must be positive and finite")
    if args.slsqp_maxiter < 1:
        parser.error("--slsqp-maxiter must be >= 1")
    if args.quick:
        args.de_maxiter = min(args.de_maxiter, QUICK_DE_MAXITER)
        args.de_popsize = min(args.de_popsize, QUICK_DE_POPSIZE)
        args.slsqp_maxiter = min(args.slsqp_maxiter, QUICK_SLSQP_MAXITER)
    return args


def wrap_angle_deg(angle_rad: Any) -> np.ndarray:
    """Wrap angle(s) in radians to degrees in ``[0, 360)`` for display."""
    wrapped = np.mod(np.asarray(angle_rad, dtype=float), 2.0 * np.pi)
    degrees = np.degrees(wrapped)
    return np.where(degrees >= 360.0, 0.0, degrees)


def _target_display(key: str) -> float:
    """Return the target Keplerian element in display units."""
    if key == "a":
        return float(KEPT[0] * 1e-3)
    if key == "e":
        return float(KEPT[1])
    if key == "i":
        return float(np.degrees(KEPT[2]))
    if key == "raan":
        return float(wrap_angle_deg(KEPT[3]))
    if key == "argp":
        return float(wrap_angle_deg(KEPT[4]))
    raise ValueError(f"Unknown element key {key!r}")


def _display_element(
    elements: dict[str, np.ndarray],
    key: str,
    scale: float,
    is_angle: bool,
) -> np.ndarray:
    """Return scaled or wrapped display values for one element key."""
    values = np.asarray(elements[key], dtype=float)
    return wrap_angle_deg(values) if is_angle else values * scale


def initial_cart_si(problem: optimal.OrbitMatchingProblem) -> np.ndarray:
    """Convert the canonical problem initial state to SI Cartesian."""
    r_si = problem.initial_cart[:3] * optimal.LENGTH_UNIT
    v_si = problem.initial_cart[3:] * optimal.VELOCITY_UNIT
    return np.concatenate([r_si, v_si])


def build_problem_from_iqlaw(
    sequence: ImpulseSequence,
    *,
    max_dv_per_impulse_ms: float,
) -> tuple[optimal.OrbitMatchingProblem, np.ndarray, np.ndarray, np.ndarray]:
    """Build the canonical problem from an IQ-law sequence on the paper case.

    Returns
    -------
    problem : OrbitMatchingProblem
        Canonical phase-free matching problem with ``T_max`` equal to the
        IQ-law time of flight and ``N`` equal to the IQ-law impulse count.
    times_s, dvs_ms : numpy.ndarray
        IQ-law impulse times (s) and delta-vs (m/s).
    final_mee_iq : numpy.ndarray
        Canonical final MEE state of the IQ-law sequence (six elements).
    """
    times_s = np.asarray(sequence.impulse_times, dtype=float)
    dvs_ms = np.asarray(sequence.impulse_vals, dtype=float)
    if times_s.size < 2:
        raise ValueError(
            "IQ-law baseline produced fewer than 2 impulses; cannot build "
            "a Lambert terminal plan."
        )
    times_nd, _ = optimal.dimensional_to_canonical_impulses(
        times_s, dvs_ms
    )
    kep0_nd = KEP0.copy()
    kep0_nd[0] /= optimal.LENGTH_UNIT
    kept_nd = KEPT.copy()
    kept_nd[0] /= optimal.LENGTH_UNIT
    initial_cart = np.asarray(
        keplerian_to_cartesian(jnp.asarray(kep0_nd), 1.0), dtype=float
    )
    target_mee_full = np.asarray(
        keplerian_to_mee(jnp.asarray(kept_nd)), dtype=float
    )
    problem = optimal.OrbitMatchingProblem(
        initial_cart=initial_cart,
        target_mee=target_mee_full[:5],
        t_max=float(times_nd[-1]),
        n_impulses=int(times_s.size),
        max_dv_per_impulse=(
            float(max_dv_per_impulse_ms) / optimal.VELOCITY_UNIT
        ),
    )
    r_final, v_final = sequence.sample_trajectory(float(sequence.total_tof))
    cart_final_nd = np.concatenate(
        [
            np.asarray(r_final, dtype=float) / optimal.LENGTH_UNIT,
            np.asarray(v_final, dtype=float) / optimal.VELOCITY_UNIT,
        ]
    )
    final_mee_iq = np.asarray(
        cartesian_to_mee(jnp.asarray(cart_final_nd), 1.0), dtype=float
    )
    return problem, times_s, dvs_ms, final_mee_iq


def _baseline_metrics_row(
    problem: optimal.OrbitMatchingProblem,
    *,
    times_s: np.ndarray,
    dvs_ms: np.ndarray,
    final_mee: np.ndarray,
    final_clf: float,
    conv_tol: float,
    runtime_s: float,
) -> dict[str, Any]:
    """Assemble the metrics row for the IQ-law baseline."""
    times_nd, dvs_nd = optimal.dimensional_to_canonical_impulses(
        times_s, dvs_ms
    )
    magnitudes_ms = np.linalg.norm(dvs_ms, axis=1)
    min_radius_km = optimal.minimum_radius_km(
        problem.initial_cart, times_nd, dvs_nd
    )
    total_dv_ms = float(np.sum(magnitudes_ms))
    total_tof_s = float(times_s[-1])
    return {
        "method": "iqlaw_baseline",
        "label": "IQ-law baseline",
        "n_impulses": int(times_s.size),
        "n_effective_impulses": int(np.sum(magnitudes_ms > 1.0)),
        "total_dv_ms": total_dv_ms,
        "total_tof_s": total_tof_s,
        "total_tof_h": total_tof_s / 3600.0,
        "max_impulse_dv_ms": float(np.max(magnitudes_ms)),
        "max_component_dv_ms": float(np.max(np.abs(dvs_ms))),
        "final_L_rad": optimal.wrap_true_longitude(final_mee[5]),
        "L_f_rad": None,
        "max_scaled_mee_error": optimal.scaled_mee_error(
            final_mee, problem.target_mee
        ),
        "min_radius_km": min_radius_km,
        "min_altitude_km": min_radius_km - optimal.EARTH_RADIUS_KM,
        "lambert_residual": None,
        "final_clf": float(final_clf),
        "success": bool(final_clf <= conv_tol),
        "iterations": None,
        "nfev": None,
        "runtime_s": float(runtime_s),
    }


def _solution_metrics_row(
    method: str,
    label: str,
    solution: optimal.OrbitMatchingSolution,
    *,
    success: bool,
    iterations: int | None,
    nfev: int | None,
    runtime_s: float,
    final_clf: float | None = None,
) -> dict[str, Any]:
    """Assemble a metrics row from a reconstructed optimization solution."""
    return {
        "method": method,
        "label": label,
        "n_impulses": solution.n_impulses,
        "n_effective_impulses": solution.n_effective_impulses,
        "total_dv_ms": solution.total_dv_ms,
        "total_tof_s": solution.total_tof_s,
        "total_tof_h": solution.total_tof_h,
        "max_impulse_dv_ms": solution.max_impulse_dv_ms,
        "max_component_dv_ms": solution.max_component_dv_ms,
        "final_L_rad": solution.final_L_rad,
        "L_f_rad": solution.final_true_longitude,
        "max_scaled_mee_error": solution.max_scaled_mee_error,
        "min_radius_km": solution.min_radius_km,
        "min_altitude_km": solution.min_altitude_km,
        "lambert_residual": solution.lambert_residual,
        "final_clf": final_clf,
        "success": bool(success),
        "iterations": iterations,
        "nfev": nfev,
        "runtime_s": float(runtime_s),
    }


def _csv_value(value: Any) -> str:
    """Format a value for CSV output."""
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    if isinstance(value, (float, np.floating)):
        return repr(float(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return str(value)


def write_metrics_csv(
    rows: Sequence[dict[str, Any]], path: str | Path
) -> Path:
    """Write the E9 metrics CSV with a stable column order."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=METRICS_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {key: _csv_value(row.get(key)) for key in METRICS_COLUMNS}
            )
    return output_path


def _jsonable(value: Any) -> Any:
    """Recursively convert NumPy types and non-finite floats for JSON."""
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    return str(value)


def build_comparison_run(
    *,
    key: str,
    label: str,
    color: str,
    initial_cart_si_state: np.ndarray,
    impulse_times_s: np.ndarray,
    impulse_dvs_ms: np.ndarray,
    n_samples: int = N_SAMPLES_DEFAULT,
) -> ComparisonRun:
    """Build a sampled run object for the E9 comparison figure."""
    times = np.asarray(impulse_times_s, dtype=float)
    dvs = np.asarray(impulse_dvs_ms, dtype=float)
    initial = np.asarray(initial_cart_si_state, dtype=float)
    sequence = ImpulseSequence(
        r0=jnp.asarray(initial[:3]),
        v0=jnp.asarray(initial[3:]),
        impulse_times=jnp.asarray(times),
        impulse_vals=jnp.asarray(dvs),
        mu=MU_EARTH,
    )
    if len(sequence) > 0:
        trajectory = sequence.to_trajectory(n_samples=n_samples)
    else:
        trajectory = sequence.to_trajectory(times=np.array([0.0]))
    elements = trajectory.to_kep().element_history("kep")
    return ComparisonRun(
        key=key,
        label=label,
        color=color,
        sequence=sequence,
        elements=elements,
        times_h=trajectory.times / 3600.0,
    )


def build_optimal_comparison_figure(
    runs: Sequence[ComparisonRun],
    *,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Any:
    """Build the 2x3 E9 optimal-comparison figure.

    Panels 231-235 show Keplerian semi-major axis, eccentricity, inclination,
    RAAN, and argument of periapsis vs time for each run with black dashed
    target lines; panel 236 shows impulse magnitudes as ball-and-stick stems.
    There are no titles.
    """
    apply_style()
    fig, axes = plt.subplots(2, 3, figsize=FIG_LARGE, sharex=True)
    axes_flat = axes.ravel()

    for index, (key, ylabel, scale, is_angle) in enumerate(_KEP_PANELS):
        ax = axes_flat[index]
        for run in runs:
            values = _display_element(run.elements, key, scale, is_angle)
            ax.plot(
                run.times_h,
                values,
                color=run.color,
                linewidth=1.1,
                label=run.label if index == 0 else None,
            )
        ax.axhline(
            _target_display(key),
            color="black",
            linestyle="--",
            linewidth=0.9,
            label="Target" if index == 0 else None,
        )
        ax.set_ylabel(ylabel)
        if index >= 3:
            ax.set_xlabel("Time (h)")

    ax_imp = axes_flat[5]
    for run in runs:
        times_h = np.asarray(run.sequence.impulse_times, dtype=float) / 3600.0
        dvs = np.asarray(run.sequence.impulse_dvs, dtype=float)
        if times_h.size == 0:
            continue
        ax_imp.vlines(times_h, 0.0, dvs, color=run.color, linewidth=1.1)
        ax_imp.plot(
            times_h,
            dvs,
            linestyle="none",
            marker="o",
            markersize=4.0,
            color=run.color,
        )
    ax_imp.set_ylabel(r"Impulse $\Delta v$ (m/s)")
    ax_imp.set_xlabel("Time (h)")
    ax_imp.set_ylim(bottom=0.0)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles, strict=True))
    ordered = [*[run.label for run in runs], "Target"]
    fig.legend(
        [by_label[label] for label in ordered],
        ordered,
        loc="outside lower center",
        ncol=4,
        fontsize=8,
    )
    if save_path is not None or show:
        finish_figure(fig, save_path=save_path, show=show)
    return fig


def _format_metrics_line(row: dict[str, Any]) -> str:
    """Format one concise metrics line for stdout."""
    lf_text = (
        f"L_f={row['L_f_rad']:.4f} rad"
        if row.get("L_f_rad") is not None
        else "L_f=free"
    )
    residual = row.get("lambert_residual")
    residual_text = (
        f", lambert_res={residual:.2e}"
        if isinstance(residual, (int, float)) and math.isfinite(residual)
        else ""
    )
    clf = row.get("final_clf")
    clf_text = (
        f", CLF={clf:.3e}"
        if isinstance(clf, (int, float)) and math.isfinite(clf)
        else ""
    )
    success = "true" if row.get("success") else "false"
    iters = row.get("iterations")
    nfev = row.get("nfev")
    opt_text = ""
    if iters is not None or nfev is not None:
        opt_text = f", nit={iters}, nfev={nfev}"
    return (
        f"{row['label']}: N={row['n_impulses']}, "
        f"dv={row['total_dv_ms']:.2f} m/s, "
        f"tof={row['total_tof_h']:.4f} h, "
        f"e_max={row['max_scaled_mee_error']:.3e}, "
        f"final_L={row['final_L_rad']:.4f} rad, {lf_text}, "
        f"min_alt={row['min_altitude_km']:.1f} km{residual_text}{clf_text}, "
        f"success={success}{opt_text}, runtime={row['runtime_s']:.2f} s"
    )


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """Run the E9 comparison and write CSV, NPZ, JSON, and PDF outputs."""
    args = parse_args(argv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    iqlaw_params = {
        "woe": np.ones(5),
        "kp": 100.0,
        "wp": 1.0,
        "rp_min": RP_MIN,
        "deadband": np.zeros(5),
    }
    guidance = IQLaw(params=iqlaw_params, gamma=args.gamma)
    initial_mee = keplerian_to_mee(jnp.asarray(KEP0))
    target_mee_dim = keplerian_to_mee(jnp.asarray(KEPT))
    start = time.perf_counter()
    sequence_iq, clf_iq = propagate_discrete_guidance(
        guidance,
        initial_mee,
        target_mee_dim,
        conv_tol=args.conv_tol,
        max_steps=MAX_STEPS_DEFAULT,
    )
    runtime_iq = time.perf_counter() - start
    clf_iq = np.asarray(clf_iq, dtype=float)
    final_clf_iq = float(clf_iq[-1]) if clf_iq.size else float("nan")

    problem, times_s, dvs_ms, final_mee_iq = build_problem_from_iqlaw(
        sequence_iq,
        max_dv_per_impulse_ms=args.max_dv_per_impulse,
    )
    n_impulses = problem.n_impulses
    times_nd, dvs_nd = optimal.dimensional_to_canonical_impulses(
        times_s, dvs_ms
    )
    final_L_iq = optimal.wrap_true_longitude(final_mee_iq[5])

    baseline_row = _baseline_metrics_row(
        problem,
        times_s=times_s,
        dvs_ms=dvs_ms,
        final_mee=final_mee_iq,
        final_clf=final_clf_iq,
        conv_tol=args.conv_tol,
        runtime_s=runtime_iq,
    )

    seed_start = time.perf_counter()
    x_seed = optimal.project_iqlaw_seed(
        problem, times_nd, dvs_nd, final_L_iq
    )
    solution_seed = optimal.reconstruct_solution(problem, x_seed)
    seed_runtime = time.perf_counter() - seed_start
    seed_row = _solution_metrics_row(
        "iq_projected_seed",
        "IQ-law projected seed",
        solution_seed,
        success=True,
        iterations=None,
        nfev=None,
        runtime_s=seed_runtime,
    )

    gradient_start = time.perf_counter()
    gradient_result = optimal.optimize_orbit_matching_slsqp(
        problem,
        x_seed,
        maxiter=args.slsqp_maxiter,
    )
    gradient_runtime = time.perf_counter() - gradient_start
    solution_gradient = optimal.reconstruct_solution(
        problem, gradient_result.x
    )
    gradient_row = _solution_metrics_row(
        "slsqp_iq_seed",
        "IQ-law-seeded optimal",
        solution_gradient,
        success=bool(gradient_result.success),
        iterations=int(gradient_result.nit),
        nfev=int(gradient_result.nfev),
        runtime_s=gradient_runtime,
    )

    de_result = optimal.optimize_orbit_matching_de(
        problem,
        maxiter=args.de_maxiter,
        popsize=args.de_popsize,
        seed=args.seed,
        workers=args.workers,
        polish=True,
        polish_maxiter=args.slsqp_maxiter,
    )
    solution_de_raw = optimal.reconstruct_solution(
        problem, de_result.raw.x
    )
    de_raw_row = _solution_metrics_row(
        "de_raw",
        "DE raw",
        solution_de_raw,
        success=bool(de_result.raw.success),
        iterations=int(de_result.raw.nit),
        nfev=int(de_result.raw.nfev),
        runtime_s=de_result.de_runtime_s,
    )

    polish_accepted = de_result.polish_accepted
    de_best_result = de_result.best
    solution_de_polish = optimal.reconstruct_solution(
        problem, de_best_result.x
    )
    if polish_accepted:
        assert de_result.polished is not None
        polish_iterations = int(de_result.polished.nit)
        polish_nfev = int(de_result.polished.nfev)
        polish_runtime = de_result.total_runtime_s
    else:
        polish_iterations = int(de_result.raw.nit)
        polish_nfev = int(de_result.raw.nfev)
        polish_runtime = de_result.de_runtime_s
    de_polish_row = _solution_metrics_row(
        "de_polish",
        "DE-optimized",
        solution_de_polish,
        success=bool(de_best_result.success),
        iterations=polish_iterations,
        nfev=polish_nfev,
        runtime_s=polish_runtime,
    )

    rows = [
        baseline_row,
        seed_row,
        gradient_row,
        de_raw_row,
        de_polish_row,
    ]
    csv_path = write_metrics_csv(
        rows, output_dir / METRICS_FILENAME
    )

    npz_payload: dict[str, np.ndarray] = {
        "initial_cart_canonical": problem.initial_cart,
        "target_mee_canonical": problem.target_mee,
        "iqlaw_times_s": times_s,
        "iqlaw_dvs_ms": dvs_ms,
        "iqlaw_clf": clf_iq,
        "seed_x": x_seed,
        "seed_times_s": solution_seed.impulse_times_s,
        "seed_dvs_ms": solution_seed.impulse_dvs_ms,
        "slsqp_x": np.asarray(gradient_result.x, dtype=float),
        "slsqp_times_s": solution_gradient.impulse_times_s,
        "slsqp_dvs_ms": solution_gradient.impulse_dvs_ms,
        "de_raw_x": np.asarray(de_result.raw.x, dtype=float),
        "de_raw_times_s": solution_de_raw.impulse_times_s,
        "de_raw_dvs_ms": solution_de_raw.impulse_dvs_ms,
        "de_polish_x": np.asarray(de_best_result.x, dtype=float),
        "de_polish_times_s": solution_de_polish.impulse_times_s,
        "de_polish_dvs_ms": solution_de_polish.impulse_dvs_ms,
    }
    npz_path = output_dir / SOLUTIONS_FILENAME
    np.savez(npz_path, **npz_payload)

    results_payload = {
        "settings": {
            "gamma": float(args.gamma),
            "seed": int(args.seed),
            "n_impulses": int(n_impulses),
            "conv_tol": float(args.conv_tol),
            "max_dv_per_impulse_ms": float(args.max_dv_per_impulse),
            "t_max_s": float(problem.t_max * optimal.TIME_UNIT),
            "de_maxiter": int(args.de_maxiter),
            "de_popsize": int(args.de_popsize),
            "workers": int(args.workers),
            "slsqp_maxiter": int(args.slsqp_maxiter),
            "quick": bool(args.quick),
            "n_samples": N_SAMPLES_DEFAULT,
            "initial_kep": KEP0.tolist(),
            "target_kep": KEPT.tolist(),
            "target_mee": problem.target_mee.tolist(),
        },
        "rows": rows,
        "solutions": {
            "iq_projected_seed": optimal.solution_to_dict(solution_seed),
            "slsqp_iq_seed": optimal.solution_to_dict(solution_gradient),
            "de_raw": optimal.solution_to_dict(solution_de_raw),
            "de_polish": optimal.solution_to_dict(solution_de_polish),
        },
        "baseline": {
            "impulse_times_s": times_s.tolist(),
            "impulse_dvs_ms": dvs_ms.tolist(),
            "final_mee": final_mee_iq.tolist(),
            "clf_history": clf_iq.tolist(),
        },
        "optimizers": {
            "slsqp": {
                "success": bool(gradient_result.success),
                "message": str(gradient_result.message),
                "nit": int(gradient_result.nit),
                "nfev": int(gradient_result.nfev),
            },
            "de": {
                "raw_success": bool(de_result.raw.success),
                "raw_message": str(de_result.raw.message),
                "raw_nit": int(de_result.raw.nit),
                "raw_nfev": int(de_result.raw.nfev),
                "de_runtime_s": float(de_result.de_runtime_s),
                "polish_accepted": bool(polish_accepted),
                "polish_success": (
                    bool(de_result.polished.success)
                    if de_result.polished is not None
                    else None
                ),
                "polish_message": (
                    str(de_result.polished.message)
                    if de_result.polished is not None
                    else None
                ),
                "polish_nit": (
                    int(de_result.polished.nit)
                    if de_result.polished is not None
                    else None
                ),
                "polish_nfev": (
                    int(de_result.polished.nfev)
                    if de_result.polished is not None
                    else None
                ),
                "polish_runtime_s": float(de_result.polish_runtime_s),
                "total_runtime_s": float(de_result.total_runtime_s),
            },
        },
    }
    json_path = output_dir / RESULTS_FILENAME
    json_path.write_text(
        json.dumps(_jsonable(results_payload), indent=2) + "\n",
        encoding="utf-8",
    )

    initial_si = initial_cart_si(problem)
    figure_runs = [
        build_comparison_run(
            key="iqlaw",
            label="IQ-law",
            color=IQ_LAW_COLOR,
            initial_cart_si_state=initial_si,
            impulse_times_s=times_s,
            impulse_dvs_ms=dvs_ms,
        ),
        build_comparison_run(
            key="de_optimized",
            label="DE-optimized",
            color=DE_COLOR,
            initial_cart_si_state=initial_si,
            impulse_times_s=solution_de_polish.impulse_times_s,
            impulse_dvs_ms=solution_de_polish.impulse_dvs_ms,
        ),
        build_comparison_run(
            key="iq_seeded_optimal",
            label="IQ-law-seeded optimal",
            color=SEEDED_COLOR,
            initial_cart_si_state=initial_si,
            impulse_times_s=solution_gradient.impulse_times_s,
            impulse_dvs_ms=solution_gradient.impulse_dvs_ms,
        ),
    ]
    figure_path = output_dir / FIGURE_FILENAME
    build_optimal_comparison_figure(figure_runs, save_path=figure_path)

    for row in rows:
        print(_format_metrics_line(row))
    dv_iq = float(baseline_row["total_dv_ms"])
    for row in (gradient_row, de_polish_row):
        reduction = 100.0 * (1.0 - float(row["total_dv_ms"]) / dv_iq)
        print(
            f"{row['label']}: dv reduction vs IQ-law = {reduction:.2f}%"
        )
    print(f"Wrote {csv_path}")
    print(f"Wrote {npz_path}")
    print(f"Wrote {json_path}")
    print(f"Wrote {figure_path}")
    return {
        "output_dir": output_dir,
        "metrics_csv": csv_path,
        "solutions_npz": npz_path,
        "results_json": json_path,
        "figure_pdf": figure_path,
        "rows": rows,
    }


if __name__ == "__main__":
    main()
