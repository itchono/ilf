"""Generate merged two-body rendezvous paper assets.

Reruns the paper test case in the three representative rendezvous strategies
plus one direct-mode guardrail configuration:

- ``hybrid`` (``k=0.005``): Naasz phasing during IQLaw followed by a
  multi-revolution Lambert terminal (figure curve).
- ``traditional`` (``k=0``): IQLaw orbit matching followed by the Lambert
  terminal (figure curve).
- ``direct`` (``k=0.05``): representative direct phasing strategy without a
  Lambert terminal (figure curve).
- ``direct`` (``k=0.005``): weak-phasing guardrail that fails to rendezvous;
  included in metrics/history files but excluded from the figure.

The script writes under ``--output-dir``:

- ``rendezvous_phase.pdf``: 1x3 strip with wrapped phase difference (deg),
  separation (km, log scale), and augmented target-SMA offset (km) versus
  time (h), with one shared legend and no figure titles.
- ``rendezvous_metrics.csv``: compact guardrail metrics for manuscript prose.
- ``rendezvous_phase_histories.npz`` / ``rendezvous_phase_histories.csv``:
  phase/separation histories, augmented target-SMA step histories, impulse
  times/delta-vs, and scalar metrics for every run.
"""

import argparse
import csv
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import numpy as np
from matplotlib import pyplot as plt

from ilf.guidance.phasing import wrap_to_pi
from ilf.plotting import apply_style, finish_figure
from ilf.rendezvous import RendezvousConfig, RendezvousResult, run_rendezvous

DEFAULT_OUTPUT_DIR = Path("results/paper_assets/rendezvous")
PHASE_FILENAME = "rendezvous_phase.pdf"
METRICS_FILENAME = "rendezvous_metrics.csv"
HISTORIES_NPZ_FILENAME = "rendezvous_phase_histories.npz"
HISTORIES_CSV_FILENAME = "rendezvous_phase_histories.csv"
FIG_STRIP = (7.0, 2.6)

METRICS_COLUMNS = [
    "mode",
    "k",
    "impulses",
    "n_iqlaw",
    "total_dv_ms",
    "tof_h",
    "final_sep_m",
    "final_sep_km",
    "final_phase_rad",
    "final_phase_deg",
    "final_vel_err_ms",
    "note",
]
HISTORY_COLUMNS = [
    "series",
    "mode",
    "k",
    "in_figure",
    "time_h",
    "phase_deg",
    "separation_km",
    "augmented_target_sma_offset_km",
]


@dataclass(frozen=True)
class SeriesSpec:
    """Configuration and display metadata for one rendezvous series."""

    series: str
    mode: str
    phasing_k: float
    label: str
    color: str
    in_figure: bool
    note: str


# Explicit colors avoid the plot style's monochrome default cycle.
SERIES_SPECS: tuple[SeriesSpec, ...] = (
    SeriesSpec(
        series="hybrid",
        mode="hybrid",
        phasing_k=0.005,
        label="Hybrid (k=0.005)",
        color="tab:blue",
        in_figure=True,
        note=(
            "Lambert terminal (n_revs=3) with Naasz phasing during IQLaw; "
            "figure curve"
        ),
    ),
    SeriesSpec(
        series="traditional",
        mode="traditional",
        phasing_k=0.0,
        label="Traditional",
        color="tab:orange",
        in_figure=True,
        note="No phasing; Lambert terminal (n_revs=3); figure curve",
    ),
    SeriesSpec(
        series="direct_k0p05",
        mode="direct",
        phasing_k=0.05,
        label="Direct (k=0.05)",
        color="tab:green",
        in_figure=True,
        note=(
            "Representative direct strategy without Lambert terminal; "
            "figure curve"
        ),
    ),
    SeriesSpec(
        series="direct_k0p005",
        mode="direct",
        phasing_k=0.005,
        label="Direct (k=0.005)",
        color="tab:red",
        in_figure=False,
        note=(
            "Guardrail: weak phasing does not rendezvous; excluded from figure; "
            "no Lambert terminal"
        ),
    ),
)


@dataclass(frozen=True)
class RendezvousSeries:
    """Sampled histories and scalar metrics for one rendezvous run."""

    spec: SeriesSpec
    times_h: np.ndarray
    phase_deg: np.ndarray
    separation_km: np.ndarray
    aug_offset_km: np.ndarray
    aug_step_times_h: np.ndarray
    aug_step_values_km: np.ndarray
    impulse_times_h: np.ndarray
    impulse_vals_ms: np.ndarray
    metrics: dict[str, Any]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse and validate command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Run the paper two-body rendezvous modes and generate the merged "
            "phase/separation/SMA-offset paper figure, histories, and compact "
            "guardrail metrics."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for generated assets (default: {DEFAULT_OUTPUT_DIR}).",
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
        help="Maximum IQLaw impulses. Default: 50.",
    )
    parser.add_argument(
        "--conv-tol",
        type=float,
        default=1e-6,
        help="CLF convergence tolerance. Default: 1e-6.",
    )
    parser.add_argument(
        "--n-rev",
        type=int,
        default=3,
        help="Target revolutions spanned by the Lambert terminal. Default: 3.",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=500,
        help="Trajectory samples per run for phase/separation histories. Default: 500.",
    )
    args = parser.parse_args(argv)
    if not math.isfinite(args.gamma) or args.gamma <= 0.0:
        parser.error("--gamma must be positive and finite")
    if not math.isfinite(args.conv_tol) or args.conv_tol <= 0.0:
        parser.error("--conv-tol must be positive and finite")
    if args.max_steps < 1:
        parser.error("--max-steps must be >= 1")
    if args.n_rev < 1:
        parser.error("--n-rev must be >= 1")
    if args.n_samples < 2:
        parser.error("--n-samples must be >= 2")
    return args


def _augmented_stage_history(
    result: RendezvousResult,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return step-start/offset arrays and IQLaw impulse metadata."""
    n_iqlaw = int(
        result.metadata.get(
            "n_iqlaw", result.extras.get("steps_executed", 0)
        )
    )
    impulse_times_s = np.asarray(result.sequence.impulse_times, dtype=float)
    if n_iqlaw <= 0:
        return (
            np.zeros((1,), dtype=float),
            np.zeros((1,), dtype=float),
            np.zeros((0,), dtype=float),
            np.zeros((0,), dtype=float),
            np.zeros((0,), dtype=float),
        )
    t_iqlaw_s = impulse_times_s[:n_iqlaw]
    aug_sma = np.asarray(result.extras["augmented_target_sma"], dtype=float)
    actual_sma = np.asarray(result.extras["actual_target_sma"], dtype=float)
    if aug_sma.size < n_iqlaw or actual_sma.size < n_iqlaw:
        raise ValueError(
            "Rendezvous result is missing per-step augmented/actual target SMA."
        )
    offset_km = (aug_sma[:n_iqlaw] - actual_sma[:n_iqlaw]) / 1e3
    step_start_s = np.concatenate([[0.0], t_iqlaw_s[:-1]])
    total_tof_s = float(result.trajectory.total_tof)
    has_later_leg = total_tof_s > float(t_iqlaw_s[-1]) + 1e-6
    if has_later_leg:
        # After the IQLaw stage ends (e.g. Lambert terminal), no augmented
        # target is active, so the offset drops to zero.
        step_times_h = np.concatenate(
            [step_start_s, [t_iqlaw_s[-1], total_tof_s]]
        ) / 3600.0
        step_values_km = np.concatenate([offset_km, [0.0, 0.0]])
    else:
        step_times_h = np.concatenate(
            [step_start_s, [t_iqlaw_s[-1]]]
        ) / 3600.0
        step_values_km = np.concatenate([offset_km, [offset_km[-1]]])
    return step_times_h, step_values_km, step_start_s, offset_km, t_iqlaw_s


def _offset_at_times(
    times_s: np.ndarray,
    total_tof_s: float,
    step_start_s: np.ndarray,
    offset_km: np.ndarray,
    t_iqlaw_s: np.ndarray,
) -> np.ndarray:
    """Evaluate the piecewise-constant augmented target-SMA offset at times."""
    if offset_km.size == 0:
        return np.zeros_like(times_s, dtype=float)
    idx = np.searchsorted(step_start_s, times_s, side="right") - 1
    idx = np.clip(idx, 0, offset_km.size - 1)
    values = offset_km[idx]
    if total_tof_s > float(t_iqlaw_s[-1]) + 1e-6:
        values = np.where(times_s > float(t_iqlaw_s[-1]) + 1e-6, 0.0, values)
    return values


def extract_series(
    spec: SeriesSpec,
    result: RendezvousResult,
) -> RendezvousSeries:
    """Extract plot/history arrays and metrics from a rendezvous result."""
    target = result.target_trajectory
    if target is None:
        raise ValueError("Rendezvous result has no target trajectory.")
    trajectory = result.trajectory
    ch_mee = trajectory.to_mee()
    tg_mee = target.to_mee()
    phase_rad = np.asarray(
        wrap_to_pi(
            np.asarray(ch_mee.states[:, 5], dtype=float)
            - np.asarray(tg_mee.states[:, 5], dtype=float)
        ),
        dtype=float,
    )
    phase_deg = np.degrees(phase_rad)
    ch_cart = trajectory.to_cartesian()
    tg_cart = target.to_cartesian()
    separation_km = (
        np.linalg.norm(
            ch_cart.states[:, :3] - tg_cart.states[:, :3], axis=1
        )
        / 1e3
    )
    times_s = np.asarray(trajectory.times, dtype=float)
    times_h = times_s / 3600.0

    (
        step_times_h,
        step_values_km,
        step_start_s,
        offset_km,
        t_iqlaw_s,
    ) = _augmented_stage_history(result)
    total_tof_s = float(trajectory.total_tof)
    if t_iqlaw_s.size > 0:
        aug_offset = _offset_at_times(
            times_s, total_tof_s, step_start_s, offset_km, t_iqlaw_s
        )
    else:
        aug_offset = np.zeros_like(times_s, dtype=float)

    metrics = result.metrics
    final_phase_rad = float(result.final_phase_diff_rad)
    n_iqlaw = int(
        result.metadata.get(
            "n_iqlaw", result.extras.get("steps_executed", metrics.n_impulses)
        )
    )
    metrics_row: dict[str, Any] = {
        "mode": spec.mode,
        "k": float(spec.phasing_k),
        "impulses": int(metrics.n_impulses),
        "n_iqlaw": n_iqlaw,
        "total_dv_ms": float(metrics.total_dv),
        "tof_h": float(metrics.total_tof) / 3600.0,
        "final_sep_m": float(result.final_separation_m),
        "final_sep_km": float(result.final_separation_m) / 1e3,
        "final_phase_rad": final_phase_rad,
        "final_phase_deg": float(np.degrees(final_phase_rad)),
        "final_vel_err_ms": float(result.final_velocity_error),
        "note": spec.note,
    }

    impulse_times_s = np.asarray(result.sequence.impulse_times, dtype=float)
    impulse_vals_ms = np.array(
        np.asarray(result.sequence.impulse_vals, dtype=float), copy=True
    )
    if impulse_vals_ms.size == 0:
        impulse_vals_ms = np.zeros((0, 3), dtype=float)
    return RendezvousSeries(
        spec=spec,
        times_h=times_h,
        phase_deg=phase_deg,
        separation_km=separation_km,
        aug_offset_km=aug_offset,
        aug_step_times_h=step_times_h,
        aug_step_values_km=step_values_km,
        impulse_times_h=impulse_times_s / 3600.0,
        impulse_vals_ms=impulse_vals_ms,
        metrics=metrics_row,
    )


def run_series(spec: SeriesSpec, args: argparse.Namespace) -> RendezvousSeries:
    """Run one rendezvous series and extract its paper asset data."""
    config = RendezvousConfig.from_mode(
        spec.mode,
        phasing_k=spec.phasing_k,
        n_revs=args.n_rev,
        gamma=args.gamma,
        max_steps=args.max_steps,
        conv_tol=args.conv_tol,
        trajectory_samples=args.n_samples,
    )
    result = run_rendezvous(config)
    return extract_series(spec, result)


def build_rendezvous_phase_figure(
    series_list: Sequence[RendezvousSeries],
    *,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Any:
    """Build the merged 1x3 two-body rendezvous phasing strip."""
    apply_style()
    figure_series = [series for series in series_list if series.spec.in_figure]
    if not figure_series:
        raise ValueError("No figure-enabled rendezvous series supplied.")
    fig, axes = plt.subplots(1, 3, figsize=FIG_STRIP)
    ax_phase, ax_sep, ax_aug = axes
    ax_phase.axhline(
        0.0, color="0.5", linestyle=":", linewidth=0.8, zorder=1
    )
    ax_aug.axhline(
        0.0, color="0.5", linestyle=":", linewidth=0.8, zorder=1
    )

    for series in figure_series:
        color = series.spec.color
        label = series.spec.label
        ax_phase.plot(
            series.times_h,
            series.phase_deg,
            color=color,
            linewidth=1.1,
            label=label,
            zorder=3,
        )
        ax_sep.semilogy(
            series.times_h,
            np.maximum(series.separation_km, 1e-12),
            color=color,
            linewidth=1.1,
            label=label,
            zorder=3,
        )
        ax_aug.step(
            series.aug_step_times_h,
            series.aug_step_values_km,
            where="post",
            color=color,
            linewidth=1.1,
            label=label,
            zorder=3,
        )

    ax_phase.set_ylabel(r"$\Delta L$ (deg)")
    ax_phase.set_xlabel("Time (h)")

    ax_sep.set_ylabel("Separation (km)")
    ax_sep.set_xlabel("Time (h)")

    ax_aug.set_ylabel(r"$a_t^* - a_t$ (km)")
    ax_aug.set_xlabel("Time (h)")

    xmax = max(float(np.max(series.times_h)) for series in figure_series)
    for ax in axes:
        ax.set_xlim(0.0, xmax * 1.01)

    handles, labels = ax_phase.get_legend_handles_labels()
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
    series_list: Sequence[RendezvousSeries], path: str | Path
) -> Path:
    """Write the compact guardrail metrics CSV."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=METRICS_COLUMNS)
        writer.writeheader()
        for series in series_list:
            writer.writerow(
                {
                    column: _csv_value(series.metrics.get(column))
                    for column in METRICS_COLUMNS
                }
            )
    return output_path


def write_histories_csv(
    series_list: Sequence[RendezvousSeries], path: str | Path
) -> Path:
    """Write tidy sampled phase/separation/offset histories."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=HISTORY_COLUMNS)
        writer.writeheader()
        for series in series_list:
            spec = series.spec
            for index in range(series.times_h.size):
                writer.writerow(
                    {
                        "series": spec.series,
                        "mode": spec.mode,
                        "k": _csv_value(float(spec.phasing_k)),
                        "in_figure": _csv_value(bool(spec.in_figure)),
                        "time_h": _csv_value(float(series.times_h[index])),
                        "phase_deg": _csv_value(float(series.phase_deg[index])),
                        "separation_km": _csv_value(
                            float(series.separation_km[index])
                        ),
                        "augmented_target_sma_offset_km": _csv_value(
                            float(series.aug_offset_km[index])
                        ),
                    }
                )
    return output_path


def write_histories_npz(
    series_list: Sequence[RendezvousSeries], path: str | Path
) -> Path:
    """Write sampled histories and impulse data to a compressed NPZ file."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        "series_names": np.asarray(
            [series.spec.series for series in series_list], dtype="U"
        ),
        "figure_series": np.asarray(
            [
                series.spec.series
                for series in series_list
                if series.spec.in_figure
            ],
            dtype="U",
        ),
    }
    for series in series_list:
        key = series.spec.series
        arrays[f"{key}_time_h"] = np.asarray(series.times_h, dtype=float)
        arrays[f"{key}_phase_deg"] = np.asarray(series.phase_deg, dtype=float)
        arrays[f"{key}_separation_km"] = np.asarray(
            series.separation_km, dtype=float
        )
        arrays[f"{key}_aug_offset_km"] = np.asarray(
            series.aug_offset_km, dtype=float
        )
        arrays[f"{key}_aug_step_times_h"] = np.asarray(
            series.aug_step_times_h, dtype=float
        )
        arrays[f"{key}_aug_step_values_km"] = np.asarray(
            series.aug_step_values_km, dtype=float
        )
        arrays[f"{key}_impulse_times_h"] = np.asarray(
            series.impulse_times_h, dtype=float
        )
        arrays[f"{key}_impulse_vals_ms"] = np.asarray(
            series.impulse_vals_ms, dtype=float
        )
    np.savez_compressed(output_path, **arrays)
    return output_path


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """Run all series and write the merged figure, metrics, and histories."""
    args = parse_args(argv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    series_list: list[RendezvousSeries] = []
    for spec in SERIES_SPECS:
        series = run_series(spec, args)
        series_list.append(series)
        metrics = series.metrics
        print(
            f"{spec.label}: impulses={metrics['impulses']}, "
            f"dv={metrics['total_dv_ms']:.2f} m/s, "
            f"tof={metrics['tof_h']:.3f} h, "
            f"sep={metrics['final_sep_km']:.6g} km, "
            f"phase={metrics['final_phase_rad']:.6f} rad"
        )

    metrics_path = write_metrics_csv(
        series_list, output_dir / METRICS_FILENAME
    )
    histories_csv_path = write_histories_csv(
        series_list, output_dir / HISTORIES_CSV_FILENAME
    )
    histories_npz_path = write_histories_npz(
        series_list, output_dir / HISTORIES_NPZ_FILENAME
    )
    phase_path = output_dir / PHASE_FILENAME
    build_rendezvous_phase_figure(series_list, save_path=phase_path)
    print(f"Wrote {phase_path}")
    print(f"Wrote {metrics_path}")
    print(f"Wrote {histories_csv_path}")
    print(f"Wrote {histories_npz_path}")
    return {
        "output_dir": output_dir,
        "phase_pdf": phase_path,
        "metrics_csv": metrics_path,
        "histories_csv": histories_csv_path,
        "histories_npz": histories_npz_path,
        "series": series_list,
    }


if __name__ == "__main__":
    main()
