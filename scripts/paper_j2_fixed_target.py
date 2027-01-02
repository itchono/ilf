"""Generate J2 fixed-target orbit-transfer paper assets on the strong50 case.

Runs impulsive IQLaw on the lower-inclination ``strong50`` J2 rendezvous case
(chaser ``[7200 km, 0.02, 49 deg, 0.9, 0.5, 5.0]`` and target
``[7000 km, 0.01, 50 deg, 0.6, 1.2, 1.5]``; angles in radians in code) with a
fixed target (``propagate_target=False``) twice: once with J2 disabled and
once with J2 enabled. Outputs under ``--output-dir``:

- ``j2_fixed_target.pdf``: 2x3 figure (``FIG_LARGE``) with no figure titles,
  Keplerian ``a`` (km), ``e``, ``i`` (deg), ``Omega`` (deg, wrapped), and
  ``omega`` (deg, wrapped) versus time (h) for J2 off (``tab:blue``), J2 on
  (``tab:orange``), and the fixed target (black dashed), plus a semilog CLF
  panel and one shared legend.
- ``j2_fixed_target_metrics.csv``: per-case metrics (impulses, delta-v, ToF,
  CLF, convergence/status, solver statistics, final element errors and
  osculating elements, wall time).
"""

import argparse
import csv
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import numpy as np
from matplotlib import pyplot as plt

from ilf.converters import keplerian_to_mee
from ilf.guidance import IQLaw
from ilf.plotting import FIG_LARGE, apply_style, finish_figure
from ilf.rendezvous import (
    J2_RENDEZVOUS_CASES,
    get_j2_rendezvous_case,
)
from ilf.sim import propagate_discrete_guidance_j2

DEFAULT_OUTPUT_DIR = Path("results/paper_assets/j2")
FIGURE_FILENAME = "j2_fixed_target.pdf"
METRICS_FILENAME = "j2_fixed_target_metrics.csv"
DEFAULT_CASE = "strong50"
LAW_NAME = "iqlaw"
PROPAGATE_TARGET = False

STRONG50_CHASER, STRONG50_TARGET = get_j2_rendezvous_case("strong50")

# (element key, y label, display scale, wrap angle). Panels 231-235.
_KEP_PANELS: tuple[tuple[str, str, float, bool], ...] = (
    ("a", "a (km)", 1e-3, False),
    ("e", "e", 1.0, False),
    ("i", "i (deg)", 180.0 / np.pi, False),
    ("raan", r"$\Omega$ (deg)", 1.0, True),
    ("argp", r"$\omega$ (deg)", 1.0, True),
)

METRICS_COLUMNS = [
    "case",
    "j2_enabled",
    "law",
    "gamma",
    "max_steps",
    "conv_tol",
    "propagate_target",
    "n_impulses",
    "total_dv_ms",
    "total_tof_s",
    "total_tof_h",
    "initial_clf",
    "final_clf",
    "converged",
    "propagation_status",
    "n_propagations",
    "total_solver_steps",
    "max_solver_steps",
    "total_rejected_steps",
    "j2_solver",
    "j2_rtol",
    "j2_atol",
    "j2_max_steps",
    "final_rel_sma_error",
    "final_max_abs_mee_error",
    "final_kep_a_km",
    "final_kep_e",
    "final_kep_i_deg",
    "final_kep_raan_deg",
    "final_kep_argp_deg",
    "wall_s",
]


@dataclass(frozen=True)
class J2FixedTargetRun:
    """Sampled element/CLF histories and metrics for one J2 on/off run."""

    key: str
    label: str
    color: str
    j2_enabled: bool
    times_h: np.ndarray
    elements: dict[str, np.ndarray]
    target_elements: dict[str, float]
    clf_values: np.ndarray
    clf_times_h: np.ndarray
    metrics: dict[str, Any]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse and validate command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Run fixed-target IQLaw with J2 off/on on the strong50 lower-"
            "inclination case and write the 2x3 paper figure and metrics CSV."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for generated assets (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--case",
        choices=tuple(J2_RENDEZVOUS_CASES),
        default=DEFAULT_CASE,
        help=f"J2 rendezvous case preset (default: {DEFAULT_CASE}).",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=100.0,
        help="Discrete IQLaw LM parameter gamma. Default: 100.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=50,
        help="Maximum number of impulses. Default: 50.",
    )
    parser.add_argument(
        "--conv-tol",
        type=float,
        default=1e-6,
        help="CLF convergence tolerance. Default: 1e-6.",
    )
    parser.add_argument(
        "--j2-rtol",
        type=float,
        default=1e-8,
        help="Relative tolerance of the adaptive J2 propagator. Default: 1e-8.",
    )
    parser.add_argument(
        "--j2-atol",
        type=float,
        default=1e-8,
        help="Absolute tolerance of the adaptive J2 propagator. Default: 1e-8.",
    )
    parser.add_argument(
        "--j2-max-steps",
        type=int,
        default=4096,
        help="Maximum solver steps per J2 propagation. Default: 4096.",
    )
    parser.add_argument(
        "--j2-solver",
        choices=("Tsit5", "Dopri5", "Dopri8", "Bosh3"),
        default="Tsit5",
        help="Diffrax explicit Runge-Kutta solver. Default: Tsit5.",
    )
    parser.add_argument(
        "--trajectory-samples",
        type=int,
        default=500,
        help="Dense chaser trajectory samples per run. Default: 500.",
    )
    args = parser.parse_args(argv)
    if not math.isfinite(args.gamma) or args.gamma <= 0.0:
        parser.error("--gamma must be positive and finite")
    if not math.isfinite(args.conv_tol) or args.conv_tol <= 0.0:
        parser.error("--conv-tol must be positive and finite")
    if args.max_steps < 1:
        parser.error("--max-steps must be >= 1")
    if not math.isfinite(args.j2_rtol) or args.j2_rtol <= 0.0:
        parser.error("--j2-rtol must be positive and finite")
    if not math.isfinite(args.j2_atol) or args.j2_atol <= 0.0:
        parser.error("--j2-atol must be positive and finite")
    if args.j2_max_steps < 1:
        parser.error("--j2-max-steps must be >= 1")
    if args.trajectory_samples < 2:
        parser.error("--trajectory-samples must be >= 2")
    return args


def build_guidance(gamma: float) -> IQLaw:
    """Build the IQLaw guidance law used for the fixed-target comparison."""
    return IQLaw(
        params={
            "woe": np.ones(5),
            "kp": 100.0,
            "wp": 1.0,
            "rp_min": 6878e3,
            "deadband": np.zeros(5),
        },
        gamma=float(gamma),
    )


def build_initial_states(case_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Return dimensional MEE chaser and target states for ``case_name``."""
    chaser_kep, target_kep = get_j2_rendezvous_case(case_name)
    return (
        np.asarray(keplerian_to_mee(chaser_kep), dtype=float),
        np.asarray(keplerian_to_mee(target_kep), dtype=float),
    )


def wrap_angle_deg(angle_rad: Any) -> np.ndarray:
    """Wrap angle(s) in radians to degrees in ``[0, 360)`` for display."""
    wrapped = np.mod(np.asarray(angle_rad, dtype=float), 2.0 * np.pi)
    degrees = np.degrees(wrapped)
    return np.where(degrees >= 360.0, 0.0, degrees)


def _element_display(
    elements: dict[str, np.ndarray],
    key: str,
    scale: float,
    is_angle: bool,
) -> np.ndarray:
    """Return scaled or wrapped display values for one element key."""
    values = np.asarray(elements[key], dtype=float)
    return wrap_angle_deg(values) if is_angle else values * scale


def _target_display(
    target_elements: dict[str, float],
    key: str,
    scale: float,
    is_angle: bool,
) -> float:
    """Return the fixed target element in display units."""
    value = float(target_elements[key])
    if is_angle:
        return float(wrap_angle_deg(value))
    return value * scale


def _keplerian_history(trajectory: Any) -> dict[str, np.ndarray]:
    """Return the five plotted Keplerian element histories in SI/radians."""
    history = trajectory.to_kep().element_history("kep")
    return {
        key: np.asarray(history[key], dtype=float)
        for key in ("a", "e", "i", "raan", "argp")
    }


def _target_elements(trajectory: Any) -> dict[str, float]:
    """Return constant target Keplerian elements in SI/radians."""
    states = np.asarray(trajectory.to_kep().states, dtype=float)
    row = states[0]
    return {
        key: float(row[index])
        for index, key in enumerate(("a", "e", "i", "raan", "argp"))
    }


def _clf_times_h(result: Any) -> np.ndarray:
    """Return CLF sample epochs in hours aligned with ``clf_values``."""
    clf_values = np.asarray(result.clf_values, dtype=float)
    impulse_times = np.asarray(result.sequence.impulse_times, dtype=float)
    return np.concatenate([[0.0], impulse_times])[: clf_values.size] / 3600.0


def _metrics_from_result(
    result: Any,
    *,
    case_name: str,
    j2_enabled: bool,
    args: argparse.Namespace,
    wall_s: float,
) -> dict[str, Any]:
    """Assemble one metrics CSV row from a fixed-target simulation result."""
    sequence = result.sequence
    extras = result.extras
    clf_values = np.asarray(result.clf_values, dtype=float)
    impulse_vals = np.asarray(sequence.impulse_vals, dtype=float)
    total_dv = (
        float(np.sum(np.linalg.norm(impulse_vals, axis=1)))
        if impulse_vals.size
        else 0.0
    )
    total_tof_s = float(result.trajectory.total_tof)
    tg_init = np.asarray(extras["target_mee_initial"], dtype=float)
    ch_final = np.asarray(extras["chaser_mee_final"], dtype=float)
    tg_final = np.asarray(extras["target_mee_final"], dtype=float)
    scale = np.array([tg_init[0], 1.0, 1.0, 1.0, 1.0])
    rel_err = (ch_final[:5] - tg_final[:5]) / scale
    kep_final = np.asarray(result.trajectory.to_kep().states[-1], dtype=float)
    return {
        "case": case_name,
        "j2_enabled": bool(j2_enabled),
        "law": LAW_NAME,
        "gamma": float(args.gamma),
        "max_steps": int(args.max_steps),
        "conv_tol": float(args.conv_tol),
        "propagate_target": PROPAGATE_TARGET,
        "n_impulses": len(sequence),
        "total_dv_ms": total_dv,
        "total_tof_s": total_tof_s,
        "total_tof_h": total_tof_s / 3600.0,
        "initial_clf": float(clf_values[0]),
        "final_clf": float(extras["final_clf"]),
        "converged": bool(extras["converged"]),
        "propagation_status": str(extras["propagation_status"]),
        "n_propagations": int(extras["n_propagations"]),
        "total_solver_steps": int(extras["total_solver_steps"]),
        "max_solver_steps": int(extras["max_solver_steps"]),
        "total_rejected_steps": int(extras["total_rejected_steps"]),
        "j2_solver": str(extras["j2_solver"]),
        "j2_rtol": float(extras["j2_rtol"]),
        "j2_atol": float(extras["j2_atol"]),
        "j2_max_steps": int(extras["j2_max_steps"]),
        "final_rel_sma_error": float(abs(rel_err[0])),
        "final_max_abs_mee_error": float(np.max(np.abs(rel_err[1:]))),
        "final_kep_a_km": float(kep_final[0] / 1e3),
        "final_kep_e": float(kep_final[1]),
        "final_kep_i_deg": float(np.degrees(kep_final[2])),
        "final_kep_raan_deg": float(wrap_angle_deg(kep_final[3])),
        "final_kep_argp_deg": float(wrap_angle_deg(kep_final[4])),
        "wall_s": float(wall_s),
    }


def run_fixed_target_case(
    case_name: str,
    j2_enabled: bool,
    args: argparse.Namespace,
) -> J2FixedTargetRun:
    """Run one J2 on/off fixed-target case and return figure data/metrics."""
    guidance = build_guidance(args.gamma)
    state0, target0 = build_initial_states(case_name)
    start = time.perf_counter()
    result = propagate_discrete_guidance_j2(
        guidance,
        state0,
        target0,
        conv_tol=float(args.conv_tol),
        max_steps=int(args.max_steps),
        j2_enabled=bool(j2_enabled),
        j2_rtol=float(args.j2_rtol),
        j2_atol=float(args.j2_atol),
        j2_max_steps=int(args.j2_max_steps),
        j2_solver=str(args.j2_solver),
        propagate_target=PROPAGATE_TARGET,
        trajectory_samples=int(args.trajectory_samples),
    )
    wall_s = time.perf_counter() - start
    key = "on" if j2_enabled else "off"
    label = "J2 on" if j2_enabled else "J2 off"
    color = "tab:orange" if j2_enabled else "tab:blue"
    metrics = _metrics_from_result(
        result,
        case_name=case_name,
        j2_enabled=j2_enabled,
        args=args,
        wall_s=wall_s,
    )
    return J2FixedTargetRun(
        key=key,
        label=label,
        color=color,
        j2_enabled=bool(j2_enabled),
        times_h=np.asarray(result.trajectory.times, dtype=float) / 3600.0,
        elements=_keplerian_history(result.trajectory),
        target_elements=_target_elements(result.target_trajectory),
        clf_values=np.asarray(result.clf_values, dtype=float),
        clf_times_h=_clf_times_h(result),
        metrics=metrics,
    )


def build_j2_fixed_target_figure(
    off_run: J2FixedTargetRun,
    on_run: J2FixedTargetRun,
    *,
    conv_tol: float = 1e-6,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Any:
    """Build the 2x3 fixed-target J2 on/off Keplerian/CLF figure."""
    apply_style()
    fig, axes = plt.subplots(2, 3, figsize=FIG_LARGE, sharex=True)
    axes_flat = axes.ravel()
    runs = (off_run, on_run)

    for index, (key, ylabel, scale, is_angle) in enumerate(_KEP_PANELS):
        ax = axes_flat[index]
        for run in runs:
            values = _element_display(run.elements, key, scale, is_angle)
            ax.plot(
                run.times_h,
                values,
                color=run.color,
                linewidth=1.1,
                label=run.label if index == 0 else None,
            )
        target_value = _target_display(
            on_run.target_elements, key, scale, is_angle
        )
        ax.axhline(
            target_value,
            color="black",
            linestyle="--",
            linewidth=0.9,
            label="Target" if index == 0 else None,
        )
        ax.set_ylabel(ylabel)
        if index >= 3:
            ax.set_xlabel("Time (h)")

    ax_clf = axes_flat[5]
    for run in runs:
        ax_clf.semilogy(
            run.clf_times_h,
            np.maximum(run.clf_values, 1e-12),
            color=run.color,
            linewidth=1.1,
        )
    ax_clf.axhline(
        float(conv_tol),
        color="0.5",
        linestyle=":",
        linewidth=0.9,
        label="Tolerance",
    )
    ax_clf.set_ylabel("CLF")
    ax_clf.set_xlabel("Time (h)")

    handles, labels = axes_flat[0].get_legend_handles_labels()
    tolerance_handles, tolerance_labels = (
        ax_clf.get_legend_handles_labels()
    )
    handles.extend(tolerance_handles)
    labels.extend(tolerance_labels)
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=len(labels),
        fontsize=8,
    )
    if save_path is not None or show:
        finish_figure(fig, save_path=save_path, show=show)
    return fig


def _csv_value(value: Any) -> str:
    """Format one CSV cell value."""
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return repr(float(value))
    return str(value)


def write_metrics_csv(
    rows: Sequence[dict[str, Any]], path: str | Path
) -> Path:
    """Write the J2 fixed-target metrics CSV."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=METRICS_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    column: _csv_value(row.get(column))
                    for column in METRICS_COLUMNS
                }
            )
    return output_path


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """Run J2 off/on fixed-target cases and write the figure and metrics."""
    args = parse_args(argv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    off_run = run_fixed_target_case(args.case, False, args)
    on_run = run_fixed_target_case(args.case, True, args)
    rows = [off_run.metrics, on_run.metrics]

    metrics_path = write_metrics_csv(
        rows, output_dir / METRICS_FILENAME
    )
    figure_path = output_dir / FIGURE_FILENAME
    build_j2_fixed_target_figure(
        off_run,
        on_run,
        conv_tol=args.conv_tol,
        save_path=figure_path,
    )

    for run in (off_run, on_run):
        metrics = run.metrics
        print(
            f"{run.label}: impulses={metrics['n_impulses']}, "
            f"dv={metrics['total_dv_ms']:.2f} m/s, "
            f"tof={metrics['total_tof_h']:.4f} h, "
            f"clf={metrics['final_clf']:.4e}, "
            f"converged={metrics['converged']}, "
            f"status={metrics['propagation_status']}"
        )
    dv_delta = (
        float(on_run.metrics["total_dv_ms"])
        - float(off_run.metrics["total_dv_ms"])
    )
    tof_delta = (
        float(on_run.metrics["total_tof_h"])
        - float(off_run.metrics["total_tof_h"])
    )
    print(
        f"J2 on - off: total_dv={dv_delta:+.2f} m/s, "
        f"tof={tof_delta:+.4f} h"
    )
    print(f"Wrote {figure_path}")
    print(f"Wrote {metrics_path}")
    return {
        "output_dir": output_dir,
        "figure_pdf": figure_path,
        "metrics_csv": metrics_path,
        "off_run": off_run,
        "on_run": on_run,
    }


if __name__ == "__main__":
    main()
