"""Generate the E1 paper assets for the single-case baseline comparison.

Reruns the paper test-case transfer for the three impulsive laws at
``gamma=100`` and for the three continuous counterparts at
``max_accel=0.001 m/s^2`` and writes, under ``--output-dir``:

- ``metrics.csv``: combined discrete and continuous run metrics.
- ``iccm_table.tex``, ``iqlaw_table.tex``, ``impilgen_table.tex``: LaTeX
  impulse tables including the CLF column.
- ``base_cases.pdf``: 2x3 Keplerian-element and impulse ball-and-stick figure
  for the impulsive laws.
- ``base_cases_cont.pdf``: 2x3 Keplerian-element and CLF figure comparing the
  continuous (solid) and impulsive (dashed, square markers) laws. A secondary
  top time axis shows the impulsive time scale without squeezing the discrete
  trajectory into the continuous time span.

Angular elements (RAAN and argument of periapsis) are wrapped to ``[0, 360)``
degrees for display only; curves may show wrap jumps that are display
artifacts, not physical discontinuities. Near-circular orbits make the
osculating argument of periapsis ill-conditioned, so those curves are noisy
even when the underlying trajectory is smooth.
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

import jax.numpy as jnp
import numpy as np
from matplotlib import pyplot as plt

from ilf.converters import keplerian_to_cartesian, keplerian_to_mee
from ilf.guidance import CCM, ICCM, Ilgen, ImpIlgen, IQLaw, QLaw
from ilf.nondim import MU_EARTH
from ilf.plotting import FIG_LARGE, apply_style, finish_figure
from ilf.sequence import ImpulseSequence
from ilf.sim import (
    ContinuousResult,
    propagate_continuous_guidance,
    propagate_discrete_guidance,
)
from ilf.trajectory import Trajectory

# Paper test-case dimensional Keplerian states [a(m), e, i, raan, argp, nu].
KEP0 = np.array([7164040.5518, 0.0019, 1.5079, 2.8765, 0.8909, 5.3923])
KEPT = np.array([6989199.3166, 0.0030, 1.5081, 2.6417, 2.1655, 1.8687])
RP_MIN = 6878e3

GAMMA_DEFAULT = 100.0
CONV_TOL_DEFAULT = 1e-6
MAX_STEPS_DEFAULT = 50
MAX_ACCEL_DEFAULT = 0.001
MAX_TIME_H_DEFAULT = 1200.0
N_SAMPLES_DEFAULT = 600
DEFAULT_OUTPUT_DIR = Path("results/paper_assets/e1")

# (key, paper label, color). Explicit colors are required because the ILF
# plot style maps the default color cycle to black.
DISCRETE_SPECS: tuple[tuple[str, str, str], ...] = (
    ("iccm", "IMCCM", "tab:blue"),
    ("iqlaw", "IQ-law", "tab:orange"),
    ("impilgen", "IM-Ilgen", "tab:green"),
)
# (key, continuous label, discrete counterpart label, color).
CONTINUOUS_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("ccm", "CCM", "IMCCM", "tab:blue"),
    ("qlaw", "Q-law", "IQ-law", "tab:orange"),
    ("ilgen", "M-Ilgen", "IM-Ilgen", "tab:green"),
)

METRICS_COLUMNS = [
    "family",
    "law",
    "label",
    "gamma",
    "max_accel_ms2",
    "conv_tol",
    "max_steps",
    "max_time_s",
    "converged",
    "status",
    "n_impulses",
    "n_steps",
    "total_dv_ms",
    "total_tof_s",
    "total_tof_h",
    "initial_clf",
    "final_clf",
    "wall_s",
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
class DiscreteRun:
    """Sampled impulsive law run and its precomputed display data."""

    key: str
    label: str
    color: str
    sequence: ImpulseSequence
    clf_values: np.ndarray
    times_h: np.ndarray
    clf_times_h: np.ndarray
    elements: dict[str, np.ndarray]
    wall_s: float

    @property
    def n_impulses(self) -> int:
        """Number of impulses in the sequence."""
        return len(self.sequence)

    @property
    def total_dv_ms(self) -> float:
        """Total impulsive delta-v in m/s."""
        return float(self.sequence.total_dv) if len(self.sequence) else 0.0

    @property
    def total_tof_s(self) -> float:
        """Total time of flight in seconds."""
        return float(self.sequence.total_tof) if len(self.sequence) else 0.0

    @property
    def total_tof_h(self) -> float:
        """Total time of flight in hours."""
        return self.total_tof_s / 3600.0

    @property
    def initial_clf(self) -> float:
        """Initial CLF value."""
        return float(self.clf_values[0])

    @property
    def final_clf(self) -> float:
        """Final CLF value."""
        return float(self.clf_values[-1])


@dataclass(frozen=True)
class ContinuousRun:
    """Continuous law result and its precomputed display data."""

    key: str
    label: str
    discrete_label: str
    color: str
    result: ContinuousResult
    clf_values: np.ndarray
    times_h: np.ndarray
    clf_times_h: np.ndarray
    elements: dict[str, np.ndarray]
    wall_s: float

    @property
    def n_steps(self) -> int:
        """Number of diffrax solver steps."""
        return int(self.result.n_steps)

    @property
    def total_dv_ms(self) -> float:
        """Integrated thrust delta-v in m/s."""
        return float(self.result.total_dv)

    @property
    def total_tof_s(self) -> float:
        """Total time of flight in seconds."""
        return float(self.result.total_tof)

    @property
    def total_tof_h(self) -> float:
        """Total time of flight in hours."""
        return self.total_tof_s / 3600.0

    @property
    def initial_clf(self) -> float:
        """Initial CLF value."""
        return float(self.result.initial_clf)

    @property
    def final_clf(self) -> float:
        """Final CLF value."""
        return float(self.result.final_clf)

    @property
    def converged(self) -> bool:
        """Whether the continuous simulation converged."""
        return bool(self.result.converged)

    @property
    def status(self) -> str:
        """Continuous simulation status string."""
        return str(self.result.status)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse and validate command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Generate E1 paper assets for the single paper test case "
            "(impulsive laws at gamma=100 and continuous counterparts)."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for E1 assets (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=GAMMA_DEFAULT,
        help=f"Discrete guidance damping gamma (default: {GAMMA_DEFAULT:g}).",
    )
    parser.add_argument(
        "--conv-tol",
        type=float,
        default=CONV_TOL_DEFAULT,
        help=f"CLF convergence tolerance (default: {CONV_TOL_DEFAULT:g}).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=MAX_STEPS_DEFAULT,
        help=f"Maximum impulses per discrete law (default: {MAX_STEPS_DEFAULT}).",
    )
    parser.add_argument(
        "--max-accel",
        type=float,
        default=MAX_ACCEL_DEFAULT,
        help=f"Continuous thrust acceleration in m/s^2 (default: {MAX_ACCEL_DEFAULT:g}).",
    )
    parser.add_argument(
        "--max-time-h",
        type=float,
        default=MAX_TIME_H_DEFAULT,
        help=(
            "Continuous simulation horizon in hours "
            f"(default: {MAX_TIME_H_DEFAULT:g})."
        ),
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=N_SAMPLES_DEFAULT,
        help=(
            "Dense trajectory samples per discrete law "
            f"(default: {N_SAMPLES_DEFAULT})."
        ),
    )
    args = parser.parse_args(argv)
    if not math.isfinite(args.gamma) or args.gamma <= 0.0:
        parser.error("--gamma must be positive and finite")
    if not math.isfinite(args.conv_tol) or args.conv_tol <= 0.0:
        parser.error("--conv-tol must be positive and finite")
    if args.max_steps < 1:
        parser.error("--max-steps must be >= 1")
    if not math.isfinite(args.max_accel) or args.max_accel <= 0.0:
        parser.error("--max-accel must be positive and finite")
    if not math.isfinite(args.max_time_h) or args.max_time_h <= 0.0:
        parser.error("--max-time-h must be positive and finite")
    if args.n_samples < 2:
        parser.error("--n-samples must be >= 2")
    return args


def wrap_angle_deg(angle_rad: Any) -> np.ndarray:
    """Wrap angle(s) in radians to degrees in ``[0, 360)`` for display."""
    wrapped = np.mod(np.asarray(angle_rad, dtype=float), 2.0 * np.pi)
    degrees = np.degrees(wrapped)
    return np.where(degrees >= 360.0, 0.0, degrees)


def _law_states(state_type: str) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Convert the paper chaser/target Keplerian states to ``state_type``."""
    kep0 = jnp.asarray(KEP0, dtype=float)
    kept = jnp.asarray(KEPT, dtype=float)
    if state_type == "cartesian":
        return (
            keplerian_to_cartesian(kep0, MU_EARTH),
            keplerian_to_cartesian(kept, MU_EARTH),
        )
    if state_type == "mee":
        return keplerian_to_mee(kep0), keplerian_to_mee(kept)
    if state_type == "kep":
        return kep0, kept
    raise ValueError(f"Unknown state_type {state_type!r}")


def build_discrete_guidance(key: str, gamma: float) -> Any:
    """Construct a fresh impulsive guidance law for ``key``."""
    if key == "iccm":
        return ICCM(
            params={"k": 10.0, "kp": 100.0, "wp": 1.0, "rp_min": RP_MIN},
            gamma=gamma,
        )
    if key == "iqlaw":
        return IQLaw(
            params={
                "woe": np.ones(5),
                "kp": 100.0,
                "wp": 1.0,
                "rp_min": RP_MIN,
                "deadband": np.zeros(5),
            },
            gamma=gamma,
        )
    if key == "impilgen":
        return ImpIlgen(
            params={
                "W": np.diag([1.0, 1.0, 1.0, 1.0, 1.0]),
                "kp": 100.0,
                "wp": 1.0,
                "rp_min": RP_MIN,
            },
            gamma=gamma,
        )
    raise ValueError(f"Unknown discrete law key {key!r}")


def build_continuous_guidance(key: str) -> Any:
    """Construct a fresh continuous guidance law for ``key``."""
    if key == "ccm":
        return CCM(params={"k": 10.0, "kp": 100.0, "wp": 1.0, "rp_min": RP_MIN})
    if key == "qlaw":
        return QLaw(
            params={
                "woe": np.ones(5),
                "kp": 100.0,
                "wp": 1.0,
                "rp_min": RP_MIN,
                "deadband": np.zeros(5),
            }
        )
    if key == "ilgen":
        return Ilgen(
            params={
                "W": np.diag([1.0, 1.0, 1.0, 1.0, 1.0]),
                "kp": 100.0,
                "wp": 1.0,
                "rp_min": RP_MIN,
            }
        )
    raise ValueError(f"Unknown continuous law key {key!r}")


def run_discrete_law(
    key: str,
    *,
    gamma: float,
    conv_tol: float,
    max_steps: int,
    n_samples: int,
) -> DiscreteRun:
    """Run one impulsive law on the paper case and sample its trajectory."""
    spec = next(item for item in DISCRETE_SPECS if item[0] == key)
    label, color = spec[1], spec[2]
    guidance = build_discrete_guidance(key, gamma)
    initial, target = _law_states(guidance.state_type)

    start = time.perf_counter()
    sequence, clf_values = propagate_discrete_guidance(
        guidance,
        initial,
        target,
        conv_tol=conv_tol,
        max_steps=max_steps,
    )
    wall_s = time.perf_counter() - start

    clf_np = np.asarray(clf_values, dtype=float)
    if len(sequence) > 0:
        trajectory = sequence.to_trajectory(n_samples=n_samples)
    else:
        trajectory = sequence.to_trajectory(times=np.array([0.0]))
    elements = _keplerian_elements(trajectory)
    times_h = trajectory.times / 3600.0
    impulse_times = np.asarray(sequence.impulse_times, dtype=float)
    clf_times_h = np.concatenate([[0.0], impulse_times])[: len(clf_np)] / 3600.0
    return DiscreteRun(
        key=key,
        label=label,
        color=color,
        sequence=sequence,
        clf_values=clf_np,
        times_h=times_h,
        clf_times_h=clf_times_h,
        elements=elements,
        wall_s=float(wall_s),
    )


def run_continuous_law(
    key: str,
    *,
    max_accel: float,
    max_time_s: float,
    conv_tol: float,
) -> ContinuousRun:
    """Run one continuous law on the paper case."""
    spec = next(item for item in CONTINUOUS_SPECS if item[0] == key)
    _, label, discrete_label, color = spec
    guidance = build_continuous_guidance(key)
    initial, target = _law_states(guidance.state_type)

    start = time.perf_counter()
    result = propagate_continuous_guidance(
        guidance,
        initial,
        target,
        conv_tol=conv_tol,
        max_accel=max_accel,
        max_time=max_time_s,
    )
    wall_s = time.perf_counter() - start

    trajectory = result.trajectory
    elements = _keplerian_elements(trajectory)
    times_h = trajectory.times / 3600.0
    clf_values = np.asarray(result.clf_values, dtype=float)
    return ContinuousRun(
        key=key,
        label=label,
        discrete_label=discrete_label,
        color=color,
        result=result,
        clf_values=clf_values,
        times_h=times_h,
        clf_times_h=times_h.copy(),
        elements=elements,
        wall_s=float(wall_s),
    )


def _keplerian_elements(trajectory: Trajectory) -> dict[str, np.ndarray]:
    """Return Keplerian element histories in SI units and radians."""
    kep_trajectory = trajectory.to_kep()
    return kep_trajectory.element_history("kep")


def _display_element(
    elements: dict[str, np.ndarray],
    key: str,
    scale: float,
    is_angle: bool,
) -> np.ndarray:
    """Return scaled or wrapped display values for one element key."""
    values = np.asarray(elements[key], dtype=float)
    return wrap_angle_deg(values) if is_angle else values * scale


def _target_display(key: str) -> float:
    """Return the target element in display units."""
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


def build_base_cases_figure(
    discrete_runs: Sequence[DiscreteRun],
    *,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Any:
    """Build the 2x3 impulsive baseline figure (``base_cases.pdf``)."""
    apply_style()
    fig, axes = plt.subplots(2, 3, figsize=FIG_LARGE, sharex=True)
    axes_flat = axes.ravel()

    for index, (key, ylabel, scale, is_angle) in enumerate(_KEP_PANELS):
        ax = axes_flat[index]
        for run in discrete_runs:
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
    for run in discrete_runs:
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
    ordered = [
        *[run.label for run in discrete_runs],
        "Target",
    ]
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


def build_base_cases_cont_figure(
    continuous_runs: Sequence[ContinuousRun],
    discrete_runs: Sequence[DiscreteRun],
    *,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Any:
    """Build the 2x3 continuous-vs-impulsive baseline figure."""
    apply_style()
    t_cont_max_h = max(float(run.times_h[-1]) for run in continuous_runs)
    t_disc_max_h = max(float(run.times_h[-1]) for run in discrete_runs)
    if t_cont_max_h <= 0.0 or t_disc_max_h <= 0.0:
        raise ValueError("Trajectory time spans must be positive.")
    scale = t_cont_max_h / t_disc_max_h

    fig, axes = plt.subplots(2, 3, figsize=FIG_LARGE, sharex=True)
    axes_flat = axes.ravel()

    for index, (key, ylabel, elem_scale, is_angle) in enumerate(_KEP_PANELS):
        ax = axes_flat[index]
        noisy_angle = key == "argp"
        for run in continuous_runs:
            values = _display_element(
                run.elements, key, elem_scale, is_angle
            )
            ax.plot(
                run.times_h,
                values,
                color=run.color,
                linestyle="-",
                linewidth=0.5 if noisy_angle else 1.1,
                alpha=0.75 if noisy_angle else 1.0,
                zorder=2,
                label=run.label if index == 0 else None,
            )
        for run in discrete_runs:
            values = _display_element(
                run.elements, key, elem_scale, is_angle
            )
            ax.plot(
                np.asarray(run.times_h) * scale,
                values,
                color=run.color,
                linestyle="--",
                linewidth=0.8 if noisy_angle else 0.9,
                marker="s",
                markersize=2.2,
                markevery=25,
                zorder=4,
                label=run.label if index == 0 else None,
            )
        ax.axhline(
            _target_display(key),
            color="black",
            linestyle="--",
            linewidth=0.9,
            zorder=5,
            label="Target" if index == 0 else None,
        )
        ax.set_ylabel(ylabel)
        if index >= 3:
            ax.set_xlabel("Time (h)")

    ax_clf = axes_flat[5]
    for run in continuous_runs:
        clf = np.maximum(np.asarray(run.clf_values, dtype=float), 1e-12)
        ax_clf.semilogy(
            run.times_h,
            clf,
            color=run.color,
            linestyle="-",
            linewidth=1.1,
            label=run.label,
        )
    for run in discrete_runs:
        clf = np.maximum(np.asarray(run.clf_values, dtype=float), 1e-12)
        ax_clf.semilogy(
            np.asarray(run.clf_times_h, dtype=float) * scale,
            clf,
            color=run.color,
            linestyle="--",
            linewidth=0.9,
            marker="s",
            markersize=3.0,
            label=run.label,
        )
    ax_clf.set_ylabel("CLF")
    ax_clf.set_xlabel("Time (h)")

    x_max = t_cont_max_h * 1.02
    axes_flat[0].set_xlim(0.0, x_max)

    disc_ticks = np.arange(0.0, np.floor(t_disc_max_h) + 1.0, 1.0)
    for column in range(3):
        ax = axes[0, column]
        secax = ax.secondary_xaxis(
            "top",
            functions=(lambda x, s=scale: x / s, lambda x, s=scale: x * s),
        )
        secax.set_xticks(disc_ticks)
        if column == 1:
            secax.set_xlabel("Discrete time (h)")

    handles, labels = axes_flat[0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles, strict=True))
    discrete_by_color = {run.color: run for run in discrete_runs}
    ordered = []
    paired_colors = set()
    for run in continuous_runs:
        ordered.append(run.label)
        discrete_run = discrete_by_color.get(run.color)
        if discrete_run is not None:
            ordered.append(discrete_run.label)
            paired_colors.add(run.color)
    for run in discrete_runs:
        if run.color not in paired_colors:
            ordered.append(run.label)
    ordered.append("Target")
    fig.legend(
        [by_label[label] for label in ordered],
        ordered,
        loc="outside lower center",
        ncol=4,
        fontsize=7.5,
    )
    if save_path is not None or show:
        finish_figure(fig, save_path=save_path, show=show)
    return fig


def write_metrics_csv(
    rows: Sequence[dict[str, Any]], path: str | Path
) -> Path:
    """Write the E1 metrics CSV with a stable column order."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=METRICS_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: _csv_value(row.get(key))
                    for key in METRICS_COLUMNS
                }
            )
    return output_path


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


def _discrete_metric_row(
    run: DiscreteRun,
    *,
    gamma: float,
    conv_tol: float,
    max_steps: int,
) -> dict[str, Any]:
    """Assemble the metrics CSV row for one impulsive run."""
    converged = bool(run.final_clf <= conv_tol)
    return {
        "family": "discrete",
        "law": run.key,
        "label": run.label,
        "gamma": float(gamma),
        "max_accel_ms2": None,
        "conv_tol": float(conv_tol),
        "max_steps": int(max_steps),
        "max_time_s": None,
        "converged": converged,
        "status": "converged" if converged else "max_steps",
        "n_impulses": run.n_impulses,
        "n_steps": None,
        "total_dv_ms": run.total_dv_ms,
        "total_tof_s": run.total_tof_s,
        "total_tof_h": run.total_tof_h,
        "initial_clf": run.initial_clf,
        "final_clf": run.final_clf,
        "wall_s": run.wall_s,
    }


def _continuous_metric_row(
    run: ContinuousRun,
    *,
    max_accel: float,
    conv_tol: float,
    max_time_s: float,
) -> dict[str, Any]:
    """Assemble the metrics CSV row for one continuous run."""
    return {
        "family": "continuous",
        "law": run.key,
        "label": run.label,
        "gamma": None,
        "max_accel_ms2": float(max_accel),
        "conv_tol": float(conv_tol),
        "max_steps": None,
        "max_time_s": float(max_time_s),
        "converged": run.converged,
        "status": run.status,
        "n_impulses": None,
        "n_steps": run.n_steps,
        "total_dv_ms": run.total_dv_ms,
        "total_tof_s": run.total_tof_s,
        "total_tof_h": run.total_tof_h,
        "initial_clf": run.initial_clf,
        "final_clf": run.final_clf,
        "wall_s": run.wall_s,
    }


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """Run all E1 cases and write metrics, LaTeX tables, and PDF figures."""
    args = parse_args(argv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    discrete_runs: list[DiscreteRun] = []
    metrics_rows: list[dict[str, Any]] = []
    for key, _label, _color in DISCRETE_SPECS:
        run = run_discrete_law(
            key,
            gamma=args.gamma,
            conv_tol=args.conv_tol,
            max_steps=args.max_steps,
            n_samples=args.n_samples,
        )
        discrete_runs.append(run)
        table_path = output_dir / f"{key}_table.tex"
        table_path.write_text(
            run.sequence.as_latex_table(run.clf_values) + "\n",
            encoding="utf-8",
        )
        metrics_rows.append(
            _discrete_metric_row(
                run,
                gamma=args.gamma,
                conv_tol=args.conv_tol,
                max_steps=args.max_steps,
            )
        )
        verdict = "converged" if run.final_clf <= args.conv_tol else "max_steps"
        print(
            f"{run.label}: impulses={run.n_impulses}, "
            f"dv={run.total_dv_ms:.2f} m/s, tof={run.total_tof_h:.4f} h, "
            f"clf={run.final_clf:.4e} ({verdict})"
        )

    max_time_s = float(args.max_time_h) * 3600.0
    continuous_runs: list[ContinuousRun] = []
    for key, _label, _disc_label, _color in CONTINUOUS_SPECS:
        run = run_continuous_law(
            key,
            max_accel=args.max_accel,
            max_time_s=max_time_s,
            conv_tol=args.conv_tol,
        )
        continuous_runs.append(run)
        metrics_rows.append(
            _continuous_metric_row(
                run,
                max_accel=args.max_accel,
                conv_tol=args.conv_tol,
                max_time_s=max_time_s,
            )
        )
        print(
            f"{run.label}: status={run.status}, dv={run.total_dv_ms:.2f} m/s, "
            f"tof={run.total_tof_h:.3f} h, steps={run.n_steps}, "
            f"clf={run.final_clf:.4e}"
        )

    metrics_path = write_metrics_csv(
        metrics_rows, output_dir / "metrics.csv"
    )
    print(f"Wrote {metrics_path}")

    base_path = output_dir / "base_cases.pdf"
    build_base_cases_figure(discrete_runs, save_path=base_path)
    print(f"Wrote {base_path}")

    cont_path = output_dir / "base_cases_cont.pdf"
    build_base_cases_cont_figure(
        continuous_runs, discrete_runs, save_path=cont_path
    )
    print(f"Wrote {cont_path}")

    return {
        "output_dir": output_dir,
        "metrics": metrics_path,
        "tables": [
            output_dir / f"{key}_table.tex"
            for key, _label, _color in DISCRETE_SPECS
        ],
        "base_cases": base_path,
        "base_cases_cont": cont_path,
        "discrete_runs": discrete_runs,
        "continuous_runs": continuous_runs,
    }


if __name__ == "__main__":
    main()
