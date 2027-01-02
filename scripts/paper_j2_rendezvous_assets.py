"""Generate J2 rendezvous (E7) paper assets from the existing matrix CSV.

Reads the 15-row J2 rendezvous matrix CSV (default
``results/j2_rendezvous/current/j2_rendezvous_metrics.csv``) and writes under
``--output-dir`` (default ``results/paper_assets/j2``):

- ``j2_rendezvous_table.tex``: compact group-wrapped ``tblr`` fragment with the
  six terminal ``baseline``/``aim`` rows (``paper``, ``strong50``, ``high70``
  times ``traditional``, ``hybrid``). Columns report baseline, aim, and
  aim-minus-baseline deltas for terminal separation (km), total delta-v (m/s),
  and target prediction error (km). Direct rows and other matrix columns are
  omitted from the table but retained in the source and compact CSVs.
- ``j2_rendezvous_compact.csv``: reduced-column CSV keeping all matrix rows
  (including direct) for manuscript prose.
- ``j2_rendezvous_phase.pdf``: sample full-rendezvous phasing strip for the
  selected case/mode (default ``paper``/``hybrid``), reconstructing the merged
  IQLaw + Lambert terminal impulse sequence (``dv1`` merged into the last
  IQLaw impulse, ``dv2`` appended after the terminal time of flight),
  propagating chaser and target under two-body + J2, and marking the terminal
  epoch and arrival. No element panels and no figure titles.
- ``j2_rendezvous_phase_history.csv`` and
  ``j2_rendezvous_phase_trajectory.npz``: sampled phase/separation history and
  underlying chaser/target SI trajectories, impulses, and terminal metrics.

Use ``--skip-phase`` to regenerate only the table and compact CSV (used by
focused tests that do not rerun the J2 simulation).
"""

import argparse
import csv
import math
import sys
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
from ilf.guidance.phasing import wrap_to_pi
from ilf.j2 import J2_EARTH, sample_j2_trajectory
from ilf.maneuvers import (
    apply_lambert_terminal,
    plan_lambert_rendezvous,
)
from ilf.nondim import LU, MU_EARTH, TU, nondimensionalize_cartesian
from ilf.plotting import apply_style, finish_figure
from ilf.rendezvous import J2_RENDEZVOUS_CASES, get_j2_rendezvous_case
from ilf.sim import propagate_discrete_guidance_rendezvous_j2
from ilf.trajectory import Trajectory

DEFAULT_METRICS_CSV = Path(
    "results/j2_rendezvous/current/j2_rendezvous_metrics.csv"
)
DEFAULT_OUTPUT_DIR = Path("results/paper_assets/j2")
TABLE_FILENAME = "j2_rendezvous_table.tex"
COMPACT_CSV_FILENAME = "j2_rendezvous_compact.csv"
PHASE_FIGURE_FILENAME = "j2_rendezvous_phase.pdf"
PHASE_HISTORY_CSV_FILENAME = "j2_rendezvous_phase_history.csv"
PHASE_TRAJECTORY_NPZ_FILENAME = "j2_rendezvous_phase_trajectory.npz"
FIG_STRIP = (7.0, 2.7)

TABLE_CASES = ("paper", "strong50", "high70")
TABLE_MODES = ("traditional", "hybrid")
TERMINAL_STRATEGIES = ("baseline", "aim")

COMPACT_COLUMNS = [
    "case",
    "mode",
    "strategy",
    "iqlaw_impulses",
    "total_impulses",
    "stage_dv_ms",
    "stage_tof_h",
    "total_dv_ms",
    "total_tof_h",
    "terminal_separation_km",
    "final_phase_rad",
    "final_phase_deg",
    "final_velocity_error_ms",
    "target_prediction_error_km",
    "chaser_j2_deviation_km",
    "lambert_revs",
    "lambert_is_low_path",
    "direct_clf_converged",
    "direct_phase_converged",
    "direct_physical_converged",
    "status",
]
REQUIRED_METRICS_COLUMNS = (
    "case",
    "mode",
    "strategy",
    "terminal_separation_km",
    "total_dv_ms",
    "target_prediction_error_km",
)
PHASE_HISTORY_COLUMNS = [
    "time_s",
    "time_h",
    "phase_rad",
    "phase_deg",
    "separation_km",
]


@dataclass(frozen=True)
class PhaseHistory:
    """Sampled full-rendezvous J2 trajectory and terminal metadata."""

    case_name: str
    mode: str
    times_s: np.ndarray
    phase_rad: np.ndarray
    phase_deg: np.ndarray
    separation_km: np.ndarray
    chaser_states_si: np.ndarray
    target_states_si: np.ndarray
    impulse_times_s: np.ndarray
    impulse_vals_ms: np.ndarray
    stage_impulse_times_s: np.ndarray
    stage_impulse_vals_ms: np.ndarray
    terminal_epoch_s: float
    arrival_epoch_s: float
    lambert_dv1_ms: np.ndarray
    lambert_dv2_ms: np.ndarray
    lambert_tof_s: float
    metrics: dict[str, Any]

    @property
    def times_h(self) -> np.ndarray:
        """Sample times in hours."""
        return np.asarray(self.times_s, dtype=float) / 3600.0

    @property
    def terminal_epoch_h(self) -> float:
        """Terminal (Lambert departure) epoch in hours."""
        return float(self.terminal_epoch_s) / 3600.0

    @property
    def arrival_epoch_h(self) -> float:
        """Arrival (final velocity-match impulse) epoch in hours."""
        return float(self.arrival_epoch_s) / 3600.0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse and validate command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Generate the compact J2 rendezvous table/CSV and the full "
            "merged-Lambert J2 phase plot for the paper case."
        )
    )
    parser.add_argument(
        "--metrics-csv",
        type=Path,
        default=DEFAULT_METRICS_CSV,
        help=(
            "Source J2 rendezvous matrix CSV "
            f"(default: {DEFAULT_METRICS_CSV})."
        ),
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
        default="paper",
        help="Case for the full J2 phase reconstruction. Default: paper.",
    )
    parser.add_argument(
        "--mode",
        choices=("hybrid", "traditional"),
        default="hybrid",
        help="Lambert-terminal mode for the full J2 phase plot. Default: hybrid.",
    )
    parser.add_argument(
        "--n-rev",
        type=int,
        default=3,
        help="Target revolutions spanned by the Lambert terminal. Default: 3.",
    )
    parser.add_argument(
        "--phasing-k",
        type=float,
        default=0.005,
        help="Naasz phasing gain for hybrid mode. Default: 0.005.",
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
        help="Maximum impulses per J2 IQLaw stage. Default: 50.",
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
        help="Adaptive J2 relative tolerance. Default: 1e-8.",
    )
    parser.add_argument(
        "--j2-atol",
        type=float,
        default=1e-8,
        help="Adaptive J2 absolute tolerance. Default: 1e-8.",
    )
    parser.add_argument(
        "--j2-max-steps",
        type=int,
        default=4096,
        help="Maximum adaptive solver steps per propagation. Default: 4096.",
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
        help="Full-trajectory sample count for the phase plot. Default: 500.",
    )
    parser.add_argument(
        "--skip-phase",
        action="store_true",
        help="Write only the compact table and CSV; skip J2 phase reconstruction.",
    )
    args = parser.parse_args(argv)
    if args.n_rev < 1:
        parser.error("--n-rev must be >= 1")
    if not math.isfinite(args.phasing_k) or args.phasing_k < 0.0:
        parser.error("--phasing-k must be finite and >= 0")
    if not math.isfinite(args.gamma) or args.gamma <= 0.0:
        parser.error("--gamma must be positive and finite")
    if args.max_steps < 1:
        parser.error("--max-steps must be >= 1")
    if not math.isfinite(args.conv_tol) or args.conv_tol <= 0.0:
        parser.error("--conv-tol must be positive and finite")
    if not math.isfinite(args.j2_rtol) or args.j2_rtol <= 0.0:
        parser.error("--j2-rtol must be positive and finite")
    if not math.isfinite(args.j2_atol) or args.j2_atol <= 0.0:
        parser.error("--j2-atol must be positive and finite")
    if args.j2_max_steps < 1:
        parser.error("--j2-max-steps must be >= 1")
    if args.trajectory_samples < 2:
        parser.error("--trajectory-samples must be >= 2")
    return args


def load_metrics(path: str | Path) -> list[dict[str, str]]:
    """Load the J2 rendezvous matrix CSV and validate required columns."""
    input_path = Path(path)
    with input_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        missing = [
            column
            for column in REQUIRED_METRICS_COLUMNS
            if column not in fieldnames
        ]
        if missing:
            raise ValueError(
                f"Metrics CSV {input_path} is missing columns: {missing}."
            )
        return [dict(row) for row in reader]


def write_compact_csv(
    rows: Sequence[dict[str, str]], path: str | Path
) -> Path:
    """Write the reduced-column CSV preserving all matrix rows."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COMPACT_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    column: row.get(column, "")
                    for column in COMPACT_COLUMNS
                }
            )
    return output_path


def _metric_value(row: dict[str, str] | None, column: str) -> float:
    """Parse a finite float metric or return NaN when unavailable."""
    if row is None:
        return float("nan")
    raw = row.get(column)
    if raw is None or str(raw).strip() == "":
        return float("nan")
    try:
        value = float(raw)
    except ValueError:
        return float("nan")
    return value if math.isfinite(value) else float("nan")


def _fmt_table_value(value: float) -> str:
    """Format a table value, or ``--`` when non-finite."""
    return f"{value:.2f}" if math.isfinite(value) else "--"


def _fmt_table_delta(base: float, aim: float) -> str:
    """Format an aim-minus-baseline delta, or ``--`` when non-finite."""
    if not (math.isfinite(base) and math.isfinite(aim)):
        return "--"
    return f"{aim - base:+.2f}"


def _terminal_rows(
    rows: Sequence[dict[str, str]],
) -> dict[tuple[str, str, str], dict[str, str]]:
    """Index terminal baseline/aim rows by ``(case, mode, strategy)``."""
    by_key: dict[tuple[str, str, str], dict[str, str]] = {}
    for row in rows:
        key = (
            str(row.get("case", "")),
            str(row.get("mode", "")),
            str(row.get("strategy", "")),
        )
        if key[1] in TABLE_MODES and key[2] in TERMINAL_STRATEGIES:
            by_key[key] = row
    for case_name in TABLE_CASES:
        for mode in TABLE_MODES:
            for strategy in TERMINAL_STRATEGIES:
                if (case_name, mode, strategy) not in by_key:
                    raise ValueError(
                        "Missing terminal row for "
                        f"{case_name}/{mode}/{strategy}."
                    )
    return by_key


def build_compact_table(rows: Sequence[dict[str, str]]) -> str:
    """Build the compact LaTeX ``tblr`` fragment for the six terminal rows."""
    by_key = _terminal_rows(rows)
    lines = [
        "{",
        r"\scriptsize",
        r"\begin{tblr}{",
        r"  colspec={llrrrrrrrrr},",
        r"  row{1,2}={font=\bfseries},",
        r"  colsep=2pt,",
        r"}",
        r"\toprule",
        (
            r" & & \SetCell[c=3]{c} Separation (km) & & & "
            r"\SetCell[c=3]{c} Total $\Delta v$ (m/s) & & & "
            r"\SetCell[c=3]{c} Pred.\ err.\ (km) & & \\"
        ),
        r"\cmidrule[lr]{3-5} \cmidrule[lr]{6-8} \cmidrule[lr]{9-11}",
        (
            r"Case & Mode & base & aim & $\Delta$ & base & aim & $\Delta$ "
            r"& base & aim & $\Delta$ \\"
        ),
        r"\midrule",
    ]
    for case_name in TABLE_CASES:
        for mode in TABLE_MODES:
            baseline = by_key[(case_name, mode, "baseline")]
            aim = by_key[(case_name, mode, "aim")]
            sep_base = _metric_value(baseline, "terminal_separation_km")
            sep_aim = _metric_value(aim, "terminal_separation_km")
            dv_base = _metric_value(baseline, "total_dv_ms")
            dv_aim = _metric_value(aim, "total_dv_ms")
            pred_base = _metric_value(
                baseline, "target_prediction_error_km"
            )
            pred_aim = _metric_value(aim, "target_prediction_error_km")
            cells = [
                case_name,
                mode,
                _fmt_table_value(sep_base),
                _fmt_table_value(sep_aim),
                _fmt_table_delta(sep_base, sep_aim),
                _fmt_table_value(dv_base),
                _fmt_table_value(dv_aim),
                _fmt_table_delta(dv_base, dv_aim),
                _fmt_table_value(pred_base),
                _fmt_table_value(pred_aim),
                _fmt_table_delta(pred_base, pred_aim),
            ]
            lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tblr}", "}"])
    return "\n".join(lines) + "\n"


def _sample_times(
    total_tof_s: float, terminal_epoch_s: float, n_samples: int
) -> np.ndarray:
    """Return sorted full-span sample epochs including key terminal epochs."""
    base = np.linspace(0.0, total_tof_s, int(n_samples))
    times = np.concatenate(
        [base, [float(terminal_epoch_s), float(total_tof_s)]]
    )
    times = np.unique(times)
    if times.size < 2 or times[0] != 0.0:
        raise ValueError("Invalid reconstructed trajectory sample times.")
    return times


def _phase_and_separation(
    times_s: np.ndarray,
    chaser_states_si: np.ndarray,
    target_states_si: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute wrapped phase difference (rad/deg) and separation (km)."""
    ch_mee = Trajectory(
        times=times_s, states=chaser_states_si, state_type="cartesian"
    ).to_mee()
    tg_mee = Trajectory(
        times=times_s, states=target_states_si, state_type="cartesian"
    ).to_mee()
    phase_rad = np.asarray(
        wrap_to_pi(
            np.asarray(ch_mee.states[:, 5], dtype=float)
            - np.asarray(tg_mee.states[:, 5], dtype=float)
        ),
        dtype=float,
    )
    separation_km = (
        np.linalg.norm(
            chaser_states_si[:, :3] - target_states_si[:, :3], axis=1
        )
        / 1e3
    )
    return phase_rad, np.degrees(phase_rad), separation_km


def run_phase_case(
    case_name: str, mode: str, args: argparse.Namespace
) -> PhaseHistory:
    """Reconstruct and sample the full merged Lambert J2 rendezvous."""
    if mode not in TABLE_MODES:
        raise ValueError(
            "Full phase reconstruction supports hybrid or traditional modes, "
            f"got {mode!r}."
        )
    if args.n_rev < 1:
        raise ValueError("n_rev must be >= 1")

    chaser_kep, target_kep = get_j2_rendezvous_case(case_name)
    mee_chaser = np.asarray(keplerian_to_mee(chaser_kep), dtype=float)
    mee_target = np.asarray(keplerian_to_mee(target_kep), dtype=float)
    guidance = IQLaw(
        params={
            "woe": np.ones(5),
            "kp": 100.0,
            "wp": 1.0,
            "rp_min": 6878e3,
            "deadband": np.zeros(5),
        },
        gamma=float(args.gamma),
    )
    phasing_k = float(args.phasing_k) if mode == "hybrid" else 0.0
    stage = propagate_discrete_guidance_rendezvous_j2(
        guidance,
        initial_state=mee_chaser,
        target_state=mee_target,
        conv_tol=float(args.conv_tol),
        max_steps=int(args.max_steps),
        phasing_k=phasing_k,
        j2_enabled=True,
        phase_tol=None,
        j2_rtol=float(args.j2_rtol),
        j2_atol=float(args.j2_atol),
        j2_max_steps=int(args.j2_max_steps),
        j2_solver=str(args.j2_solver),
        trajectory_samples=int(args.trajectory_samples),
    )
    if len(stage.sequence) == 0:
        raise RuntimeError(
            "J2 IQLaw stage produced no impulses; cannot reconstruct phase."
        )

    extras = stage.extras
    chaser_last = np.asarray(
        extras["chaser_cart_post_impulse"], dtype=float
    )[-1]
    target_last = np.asarray(
        extras["target_cart_at_impulse"], dtype=float
    )[-1]
    target_mee_last = np.asarray(
        extras["target_mee_at_impulse"], dtype=float
    )[-1]
    target_sma = float(target_mee_last[0])
    if not math.isfinite(target_sma) or target_sma <= 0.0:
        raise ValueError(f"Invalid terminal target SMA {target_sma!r}.")
    period_s = 2.0 * math.pi * math.sqrt(target_sma**3 / MU_EARTH)
    tof_s = float(args.n_rev) * period_s
    chaser_nd = np.asarray(
        nondimensionalize_cartesian(chaser_last), dtype=float
    )
    target_nd = np.asarray(
        nondimensionalize_cartesian(target_last), dtype=float
    )
    revs_candidates = tuple(
        sorted({max(int(args.n_rev) - 1, 0), int(args.n_rev)})
    )
    plan = plan_lambert_rendezvous(
        chaser_nd[:3],
        chaser_nd[3:],
        target_nd[:3],
        target_nd[3:],
        tof_s / float(TU),
        mu=1.0,
        revs_candidates=revs_candidates,
        is_low_paths=(True, False),
    )
    dv1_si = np.asarray(plan.dv1, dtype=float) * float(LU) / float(TU)
    dv2_si = np.asarray(plan.dv2, dtype=float) * float(LU) / float(TU)
    plan_tof_s = float(plan.tof) * float(TU)
    merged_sequence, _ = apply_lambert_terminal(
        stage.sequence,
        stage.clf_values,
        dv1_si,
        dv2_si,
        plan_tof_s,
    )
    impulse_times_s = np.asarray(
        merged_sequence.impulse_times, dtype=float
    )
    impulse_vals_ms = np.asarray(merged_sequence.impulse_vals, dtype=float)
    total_tof_s = float(impulse_times_s[-1])
    stage_impulse_times_s = np.asarray(
        stage.sequence.impulse_times, dtype=float
    )
    stage_impulse_vals_ms = np.asarray(
        stage.sequence.impulse_vals, dtype=float
    )
    terminal_epoch_s = float(stage_impulse_times_s[-1])

    times_s = _sample_times(
        total_tof_s, terminal_epoch_s, args.trajectory_samples
    )
    chaser_cart0 = np.asarray(
        extras["chaser_cart_initial"], dtype=float
    )
    target_cart0 = np.asarray(
        extras["target_cart_initial"], dtype=float
    )
    chaser_traj = sample_j2_trajectory(
        chaser_cart0,
        times_s,
        impulse_times=impulse_times_s,
        impulse_vals=impulse_vals_ms,
        j2=J2_EARTH,
        rtol=float(args.j2_rtol),
        atol=float(args.j2_atol),
        max_steps=int(args.j2_max_steps),
        solver=str(args.j2_solver),
        metadata={"case": case_name, "mode": mode},
    )
    target_traj = sample_j2_trajectory(
        target_cart0,
        times_s,
        j2=J2_EARTH,
        rtol=float(args.j2_rtol),
        atol=float(args.j2_atol),
        max_steps=int(args.j2_max_steps),
        solver=str(args.j2_solver),
        metadata={"case": case_name, "mode": mode},
    )
    phase_rad, phase_deg, separation_km = _phase_and_separation(
        times_s, chaser_traj.states, target_traj.states
    )
    final_vel_err_ms = float(
        np.linalg.norm(chaser_traj.states[-1, 3:] - target_traj.states[-1, 3:])
    )
    total_dv_ms = float(
        np.sum(np.linalg.norm(impulse_vals_ms, axis=1))
    )
    metrics = {
        "case": case_name,
        "mode": mode,
        "n_impulses": len(merged_sequence),
        "n_iqlaw": len(stage.sequence),
        "total_dv_ms": total_dv_ms,
        "total_tof_s": total_tof_s,
        "total_tof_h": total_tof_s / 3600.0,
        "terminal_dv1_ms": float(np.linalg.norm(dv1_si)),
        "terminal_dv2_ms": float(np.linalg.norm(dv2_si)),
        "lambert_tof_s": plan_tof_s,
        "lambert_revs": int(plan.revs),
        "lambert_is_low_path": bool(plan.is_low_path),
        "final_separation_km": float(separation_km[-1]),
        "final_phase_rad": float(phase_rad[-1]),
        "final_phase_deg": float(phase_deg[-1]),
        "final_velocity_error_ms": final_vel_err_ms,
    }
    return PhaseHistory(
        case_name=case_name,
        mode=mode,
        times_s=times_s,
        phase_rad=phase_rad,
        phase_deg=phase_deg,
        separation_km=separation_km,
        chaser_states_si=np.array(chaser_traj.states, dtype=float, copy=True),
        target_states_si=np.array(target_traj.states, dtype=float, copy=True),
        impulse_times_s=impulse_times_s,
        impulse_vals_ms=impulse_vals_ms,
        stage_impulse_times_s=stage_impulse_times_s,
        stage_impulse_vals_ms=stage_impulse_vals_ms,
        terminal_epoch_s=terminal_epoch_s,
        arrival_epoch_s=total_tof_s,
        lambert_dv1_ms=dv1_si,
        lambert_dv2_ms=dv2_si,
        lambert_tof_s=plan_tof_s,
        metrics=metrics,
    )


def build_j2_rendezvous_phase_figure(
    history: PhaseHistory,
    *,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Any:
    """Build the 1x2 full-rendezvous J2 phase/separation strip."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=FIG_STRIP)
    ax_phase, ax_sep = axes
    times_h = history.times_h
    terminal_h = history.terminal_epoch_h
    arrival_h = history.arrival_epoch_h

    (phase_line,) = ax_phase.plot(
        times_h,
        history.phase_deg,
        color="tab:blue",
        linewidth=1.2,
        label="Phase difference",
    )
    ax_phase.axhline(0.0, color="0.5", linestyle=":", linewidth=0.8)
    terminal_line = ax_phase.axvline(
        terminal_h,
        color="tab:red",
        linestyle="--",
        linewidth=1.0,
        label="Terminal epoch (dv1)",
    )
    arrival_line = ax_phase.axvline(
        arrival_h,
        color="tab:green",
        linestyle=":",
        linewidth=1.0,
        label="Arrival (dv2)",
    )
    ax_phase.set_ylabel(r"$\Delta L$ (deg)")
    ax_phase.set_xlabel("Time (h)")

    (sep_line,) = ax_sep.semilogy(
        times_h,
        np.maximum(history.separation_km, 1e-12),
        color="tab:orange",
        linewidth=1.2,
        label="Separation",
    )
    ax_sep.axvline(
        terminal_h,
        color="tab:red",
        linestyle="--",
        linewidth=1.0,
    )
    ax_sep.axvline(
        arrival_h,
        color="tab:green",
        linestyle=":",
        linewidth=1.0,
    )
    ax_sep.set_ylabel("Separation (km)")
    ax_sep.set_xlabel("Time (h)")

    xmax = max(float(arrival_h), float(np.max(times_h))) * 1.01
    for ax in axes:
        ax.set_xlim(0.0, xmax)

    fig.legend(
        [phase_line, sep_line, terminal_line, arrival_line],
        [
            "Phase difference",
            "Separation",
            "Terminal epoch (dv1)",
            "Arrival (dv2)",
        ],
        loc="outside lower center",
        ncol=4,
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


def write_phase_history_csv(history: PhaseHistory, path: str | Path) -> Path:
    """Write the sampled phase/separation history CSV."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    times_h = history.times_h
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PHASE_HISTORY_COLUMNS)
        writer.writeheader()
        for index in range(history.times_s.size):
            writer.writerow(
                {
                    "time_s": _csv_value(float(history.times_s[index])),
                    "time_h": _csv_value(float(times_h[index])),
                    "phase_rad": _csv_value(float(history.phase_rad[index])),
                    "phase_deg": _csv_value(float(history.phase_deg[index])),
                    "separation_km": _csv_value(
                        float(history.separation_km[index])
                    ),
                }
            )
    return output_path


def write_phase_trajectory_npz(
    history: PhaseHistory, path: str | Path
) -> Path:
    """Write full chaser/target trajectories, impulses, and metrics to NPZ."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = {
        "case_name": np.asarray([history.case_name], dtype="U"),
        "mode": np.asarray([history.mode], dtype="U"),
        "time_s": np.asarray(history.times_s, dtype=float),
        "time_h": np.asarray(history.times_h, dtype=float),
        "phase_rad": np.asarray(history.phase_rad, dtype=float),
        "phase_deg": np.asarray(history.phase_deg, dtype=float),
        "separation_km": np.asarray(history.separation_km, dtype=float),
        "chaser_states_si": np.asarray(history.chaser_states_si, dtype=float),
        "target_states_si": np.asarray(history.target_states_si, dtype=float),
        "impulse_times_s": np.asarray(history.impulse_times_s, dtype=float),
        "impulse_vals_ms": np.asarray(history.impulse_vals_ms, dtype=float),
        "stage_impulse_times_s": np.asarray(
            history.stage_impulse_times_s, dtype=float
        ),
        "stage_impulse_vals_ms": np.asarray(
            history.stage_impulse_vals_ms, dtype=float
        ),
        "terminal_epoch_s": np.asarray(history.terminal_epoch_s, dtype=float),
        "arrival_epoch_s": np.asarray(history.arrival_epoch_s, dtype=float),
        "lambert_dv1_ms": np.asarray(history.lambert_dv1_ms, dtype=float),
        "lambert_dv2_ms": np.asarray(history.lambert_dv2_ms, dtype=float),
        "lambert_tof_s": np.asarray(history.lambert_tof_s, dtype=float),
    }
    for key, value in history.metrics.items():
        if isinstance(value, (bool, int, float, np.bool_, np.integer, np.floating)):
            arrays[f"metric_{key}"] = np.asarray(value)
    np.savez_compressed(output_path, **arrays)
    return output_path


def _find_row(
    rows: Sequence[dict[str, str]], case_name: str, mode: str, strategy: str
) -> dict[str, str] | None:
    """Find a matrix row by its identifying fields."""
    for row in rows:
        if (
            row.get("case") == case_name
            and row.get("mode") == mode
            and row.get("strategy") == strategy
        ):
            return row
    return None


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """Generate the compact table/CSV and (unless skipped) the phase asset."""
    args = parse_args(argv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_csv = Path(args.metrics_csv)
    if not metrics_csv.exists():
        print(f"Missing input metrics CSV: {metrics_csv}", file=sys.stderr)
        raise SystemExit(2)
    rows = load_metrics(metrics_csv)

    compact_path = write_compact_csv(
        rows, output_dir / COMPACT_CSV_FILENAME
    )
    table_path = output_dir / TABLE_FILENAME
    table_path.write_text(build_compact_table(rows), encoding="utf-8")
    print(f"Wrote {table_path} ({len(rows)} source rows, 6 table rows)")
    print(f"Wrote {compact_path}")

    result: dict[str, Any] = {
        "output_dir": output_dir,
        "table_tex": table_path,
        "compact_csv": compact_path,
        "phase_pdf": None,
        "phase_history_csv": None,
        "phase_trajectory_npz": None,
    }
    if args.skip_phase:
        return result

    history = run_phase_case(args.case, args.mode, args)
    phase_pdf = output_dir / PHASE_FIGURE_FILENAME
    build_j2_rendezvous_phase_figure(history, save_path=phase_pdf)
    history_csv = write_phase_history_csv(
        history, output_dir / PHASE_HISTORY_CSV_FILENAME
    )
    trajectory_npz = write_phase_trajectory_npz(
        history, output_dir / PHASE_TRAJECTORY_NPZ_FILENAME
    )
    metrics = history.metrics
    print(
        f"{args.case}/{args.mode} full rendezvous: "
        f"impulses={metrics['n_impulses']} (IQLaw {metrics['n_iqlaw']}), "
        f"dv={metrics['total_dv_ms']:.2f} m/s, "
        f"tof={metrics['total_tof_h']:.4f} h, "
        f"final_sep={metrics['final_separation_km']:.3f} km, "
        f"final_phase={metrics['final_phase_deg']:.4f} deg, "
        f"vel_err={metrics['final_velocity_error_ms']:.2f} m/s"
    )
    source_row = _find_row(rows, args.case, args.mode, "baseline")
    if source_row is not None:
        source_sep = _metric_value(source_row, "terminal_separation_km")
        if math.isfinite(source_sep):
            print(
                "Source CSV baseline terminal_separation_km="
                f"{source_sep:.3f} km "
                f"(reconstructed delta "
                f"{metrics['final_separation_km'] - source_sep:+.3f} km)"
            )
    print(f"Wrote {phase_pdf}")
    print(f"Wrote {history_csv}")
    print(f"Wrote {trajectory_npz}")
    result.update(
        {
            "phase_pdf": phase_pdf,
            "phase_history_csv": history_csv,
            "phase_trajectory_npz": trajectory_npz,
            "phase_history": history,
        }
    )
    return result


if __name__ == "__main__":
    main()
