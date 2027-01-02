"""Summary statistics and paper figures for wide Monte Carlo campaigns.

This module contains reusable helpers for the E2 campaign analysis:

- Per-law campaign summaries (status counts, success rate, conditional
  converged and finite-all quantiles for delta-v, time of flight, and steps).
- Q-law ``est_dv_go`` estimator statistics and estimates for every row/law.
- The 3x3 paper estimator/CLF figure grid: initial CLF vs total delta-v,
  estimated vs actual delta-v on log-log axes with an identity line and
  geometric ``+/-1 sigma_ln`` wedge, and the ``ln(estimate/actual)`` ratio
  histogram with a scaled normal fit.

All plotting is headless Agg with explicit paper law colors and no titles.
Estimator/CLF panels use converged rows; finite-all statistics (including
finite non-converged rows) are reported only as a reference in
``estimator_stats.csv``.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from ilf.plotting import (
    DEFAULT_PLOT_PERCENTILES,
    FIG_SMALL,
    apply_style,
    finish_figure,
    robust_limits,
    validate_percentiles,
)

from .mc import STATE_COLUMNS, STATUSES, WIDE_CSV_COLUMNS
from .postprocess import WideTable, estimate_dv_ms, load_wide_runs

# Paper-facing names, order, and explicit colors (the ILF plot style maps the
# default color cycle to black).
PAPER_LAW_ORDER = ("iccm", "iqlaw", "impilgen")
PAPER_LAW_LABELS = {
    "iccm": "IMCCM",
    "iqlaw": "IQ-law",
    "impilgen": "IM-Ilgen",
}
PAPER_LAW_COLORS = {
    "iccm": "tab:blue",
    "iqlaw": "tab:orange",
    "impilgen": "tab:green",
}

PANEL_COLUMNS = ("clf_dv", "est_vs_actual", "logratio")
GRID_FILENAME = "mc_grid.pdf"
SUMMARY_CSV_FILENAME = "summary.csv"
SUMMARY_TXT_FILENAME = "summary.txt"
ESTIMATOR_STATS_FILENAME = "estimator_stats.csv"

SUMMARY_STAT_KEYS = ("median", "mean", "q25", "q75", "p95")

CAMPAIGN_SUMMARY_COLUMNS = [
    "law",
    "n_total",
    "n_finite_all",
    "n_converged",
    "n_max_steps",
    "n_nonfinite",
    "n_exception",
    "n_other_status",
    "success_rate",
    *[f"conv_total_dv_{key}_ms" for key in SUMMARY_STAT_KEYS],
    *[f"conv_total_tof_{key}_h" for key in SUMMARY_STAT_KEYS],
    *[f"conv_num_steps_{key}" for key in SUMMARY_STAT_KEYS],
    *[f"finite_all_total_dv_{key}_ms" for key in SUMMARY_STAT_KEYS],
    *[f"finite_all_total_tof_{key}_h" for key in SUMMARY_STAT_KEYS],
    *[f"finite_all_num_steps_{key}" for key in SUMMARY_STAT_KEYS],
]

ESTIMATOR_STATS_COLUMNS = [
    "law",
    "n_converged",
    "n_finite_all",
    "n_ratio_converged",
    "n_ratio_finite_all",
    "mu_g",
    "gsd",
    "median_ratio",
    "mean_ratio",
    "mean_actual_dv_ms",
    "median_actual_dv_ms",
    "mean_est_dv_ms",
    "median_est_dv_ms",
    "finite_all_mu_g",
    "finite_all_gsd",
    "finite_all_median_ratio",
    "finite_all_mean_ratio",
    "finite_all_mean_actual_dv_ms",
    "finite_all_median_actual_dv_ms",
    "finite_all_mean_est_dv_ms",
    "finite_all_median_est_dv_ms",
]


# ---------------------------------------------------------------------------
# Summary and estimator statistics
# ---------------------------------------------------------------------------


def _law_order(laws: Sequence[str]) -> list[str]:
    """Order laws canonically (iccm, iqlaw, impilgen, then alphabetical)."""
    present = sorted({str(law).strip().lower() for law in laws})
    ordered = [law for law in PAPER_LAW_ORDER if law in present]
    ordered.extend(law for law in present if law not in ordered)
    return ordered


def _finite_stats(values: Any) -> dict[str, float]:
    """Return median/mean/q25/q75/p95 ignoring non-finite values."""
    arr = np.asarray(values, dtype=float).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {key: math.nan for key in SUMMARY_STAT_KEYS}
    return {
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "q25": float(np.percentile(arr, 25)),
        "q75": float(np.percentile(arr, 75)),
        "p95": float(np.percentile(arr, 95)),
    }


def _positive_ratio_arrays(
    actual_dv: Any,
    est_dv: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Filter actual/estimated delta-v pairs to finite positive values."""
    actual = np.asarray(actual_dv, dtype=float).reshape(-1)
    est = np.asarray(est_dv, dtype=float).reshape(-1)
    if actual.shape != est.shape:
        raise ValueError("actual_dv and est_dv must have matching shapes")
    mask = (
        np.isfinite(actual)
        & np.isfinite(est)
        & (actual > 0.0)
        & (est > 0.0)
    )
    return actual[mask], est[mask]


def estimator_ratio_stats(
    actual_dv: Any,
    est_dv: Any,
) -> dict[str, float]:
    """
    Compute geometric-mean estimator statistics for positive finite pairs.

    Parameters
    ----------
    actual_dv, est_dv : array-like
        Actual and estimated total delta-v values (m/s). Only pairs that are
        finite and strictly positive are used.

    Returns
    -------
    dict of float
        ``n_ratio``, geometric mean ratio ``mu_g = exp(mean(ln(est/actual)))``,
        GSD ``exp(std(ln(est/actual)))`` (population standard deviation),
        arithmetic mean and median ratios, and mean/median actual and
        estimated delta-v in m/s. Empty or invalid inputs return ``0`` for
        ``n_ratio`` and ``nan`` for the statistics.
    """
    actual, est = _positive_ratio_arrays(actual_dv, est_dv)
    empty = {
        "n_ratio": 0.0,
        "mu_g": math.nan,
        "gsd": math.nan,
        "median_ratio": math.nan,
        "mean_ratio": math.nan,
        "mean_actual_dv_ms": math.nan,
        "median_actual_dv_ms": math.nan,
        "mean_est_dv_ms": math.nan,
        "median_est_dv_ms": math.nan,
    }
    if actual.size == 0:
        return empty
    ratio = est / actual
    log_ratio = np.log(ratio)
    return {
        "n_ratio": float(actual.size),
        "mu_g": float(np.exp(np.mean(log_ratio))),
        "gsd": float(np.exp(np.std(log_ratio))),
        "median_ratio": float(np.median(ratio)),
        "mean_ratio": float(np.mean(ratio)),
        "mean_actual_dv_ms": float(np.mean(actual)),
        "median_actual_dv_ms": float(np.median(actual)),
        "mean_est_dv_ms": float(np.mean(est)),
        "median_est_dv_ms": float(np.median(est)),
    }


def compute_estimates(
    table: WideTable,
    *,
    law: str | None = None,
) -> np.ndarray:
    """
    Evaluate Q-law ``est_dv_go`` estimates for wide table rows.

    Uses the existing :func:`ilf.studies.postprocess.estimate_dv_ms` helper
    (global LU/TU scaling, Keplerian state columns) for every row with finite
    chaser/target Keplerian elements, optionally restricted to one law. It is
    not restricted to ICCM/IQLaw; all three laws are supported.

    Parameters
    ----------
    table : WideTable
        Wide-schema Monte Carlo table.
    law : str, optional
        Restrict estimates to rows of this law (case-insensitive). When
        omitted, estimates are evaluated for all rows/laws.

    Returns
    -------
    numpy.ndarray
        Estimated delta-v in m/s with shape ``(table.n,)``; NaN where state
        columns or the estimator output are non-finite.
    """
    n = table.n
    result = np.full(n, np.nan, dtype=float)
    if n == 0:
        return result
    ch_columns = STATE_COLUMNS[:6]
    tg_columns = STATE_COLUMNS[6:12]
    mask = np.ones(n, dtype=bool)
    if law is not None:
        mask &= table.law == str(law).strip().lower()
    for column in (*ch_columns, *tg_columns):
        mask &= np.isfinite(table.numeric(column))
    indices = np.flatnonzero(mask)
    if indices.size == 0:
        return result
    ch = np.column_stack([table.numeric(col)[indices] for col in ch_columns])
    tg = np.column_stack([table.numeric(col)[indices] for col in tg_columns])
    estimates = np.asarray(estimate_dv_ms(ch, tg), dtype=float)
    result[indices] = estimates
    return result


def compute_campaign_summary(table: WideTable) -> list[dict[str, Any]]:
    """
    Compute per-law status counts and conditional metric statistics.

    Conditional converged statistics ignore non-finite values and use only
    rows with ``status == "converged"``. Finite-all statistics include every
    row with finite metrics regardless of status (for reference); non-finite
    and exception rows write NaN metrics and are excluded automatically.
    """
    rows: list[dict[str, Any]] = []
    for law_key in _law_order(table.law):
        law_mask = table.law == law_key
        n_total = int(np.sum(law_mask))
        statuses = table.status[law_mask]
        status_counts = {
            status: int(np.sum(statuses == status)) for status in STATUSES
        }
        n_other = n_total - sum(status_counts.values())
        success_rate = (
            status_counts["converged"] / n_total if n_total else math.nan
        )
        total_dv = table.numeric("total_dv")
        total_tof = table.numeric("total_tof")
        num_steps = table.numeric("num_steps")
        finite_all_mask = (
            law_mask
            & np.isfinite(total_dv)
            & np.isfinite(total_tof)
            & np.isfinite(num_steps)
        )
        row: dict[str, Any] = {
            "law": law_key,
            "n_total": n_total,
            "n_finite_all": int(np.sum(finite_all_mask)),
            "n_converged": status_counts["converged"],
            "n_max_steps": status_counts["max_steps"],
            "n_nonfinite": status_counts["nonfinite"],
            "n_exception": status_counts["exception"],
            "n_other_status": n_other,
            "success_rate": success_rate,
        }
        selections = (
            ("conv", law_mask & (table.status == "converged")),
            ("finite_all", finite_all_mask),
        )
        for prefix, selection in selections:
            dv_stats = _finite_stats(total_dv[selection])
            tof_stats = _finite_stats(total_tof[selection] / 3600.0)
            step_stats = _finite_stats(num_steps[selection])
            for key in SUMMARY_STAT_KEYS:
                row[f"{prefix}_total_dv_{key}_ms"] = dv_stats[key]
            for key in SUMMARY_STAT_KEYS:
                row[f"{prefix}_total_tof_{key}_h"] = tof_stats[key]
            for key in SUMMARY_STAT_KEYS:
                row[f"{prefix}_num_steps_{key}"] = step_stats[key]
        rows.append(row)
    return rows


def compute_estimator_stats(
    table: WideTable,
    *,
    estimates: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """
    Compute per-law estimator statistics for converged and finite-all rows.

    Parameters
    ----------
    table : WideTable
        Wide-schema campaign table.
    estimates : numpy.ndarray, optional
        Precomputed row-aligned Q-law estimates in m/s. When omitted, they
        are evaluated with :func:`compute_estimates` for all laws.

    Returns
    -------
    list of dict
        One row per law with converged statistics (primary), finite-all
        reference statistics, and matched ``n_converged``/``n_finite_all``
        counts. Ratio statistics require positive finite actual and estimated
        delta-v; matched ratio counts are recorded separately.
    """
    if estimates is None:
        estimates = compute_estimates(table)
    est = np.asarray(estimates, dtype=float).reshape(-1)
    if est.shape != (table.n,):
        raise ValueError(
            f"estimates must have shape ({table.n},); got {est.shape}"
        )
    total_dv = table.numeric("total_dv")
    rows: list[dict[str, Any]] = []
    for law_key in _law_order(table.law):
        law_mask = table.law == law_key
        converged_mask = law_mask & (table.status == "converged")
        finite_all_mask = (
            law_mask & np.isfinite(total_dv) & np.isfinite(est)
        )
        converged_stats = estimator_ratio_stats(
            total_dv[converged_mask], est[converged_mask]
        )
        finite_all_stats = estimator_ratio_stats(
            total_dv[finite_all_mask], est[finite_all_mask]
        )
        row: dict[str, Any] = {
            "law": law_key,
            "n_converged": int(np.sum(converged_mask)),
            "n_finite_all": int(np.sum(finite_all_mask)),
            "n_ratio_converged": int(converged_stats["n_ratio"]),
            "n_ratio_finite_all": int(finite_all_stats["n_ratio"]),
        }
        for key in (
            "mu_g",
            "gsd",
            "median_ratio",
            "mean_ratio",
            "mean_actual_dv_ms",
            "median_actual_dv_ms",
            "mean_est_dv_ms",
            "median_est_dv_ms",
        ):
            row[key] = converged_stats[key]
            row[f"finite_all_{key}"] = finite_all_stats[key]
        rows.append(row)
    return rows


def _write_rows_csv(
    columns: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
    path: str | Path,
) -> Path:
    """Write dictionary rows with a fixed column order."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for row in rows:
            writer.writerow([row.get(column, math.nan) for column in columns])
    return path


def write_campaign_summary_csv(
    rows: Sequence[Mapping[str, Any]],
    path: str | Path,
) -> Path:
    """Write per-law campaign summary rows to ``summary.csv``."""
    return _write_rows_csv(CAMPAIGN_SUMMARY_COLUMNS, rows, path)


def write_estimator_stats_csv(
    rows: Sequence[Mapping[str, Any]],
    path: str | Path,
) -> Path:
    """Write per-law estimator statistics rows to ``estimator_stats.csv``."""
    return _write_rows_csv(ESTIMATOR_STATS_COLUMNS, rows, path)


def _fmt_value(value: Any, spec: str) -> str:
    """Format a numeric value or return ``n/a`` when non-finite/missing."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(numeric):
        return "n/a"
    return format(numeric, spec)


def format_campaign_summary_text(
    summary_rows: Sequence[Mapping[str, Any]],
    estimator_rows: Sequence[Mapping[str, Any]],
    *,
    settings: Mapping[str, Any] | None = None,
) -> str:
    """Format a concise human-readable campaign summary and estimator report."""
    lines = ["E2 wide Monte Carlo campaign summary"]
    if settings:
        parts = []
        for key in (
            "cases_file",
            "seed",
            "n_cases",
            "gamma",
            "max_steps",
            "conv_tol",
        ):
            if key in settings and settings[key] is not None:
                parts.append(f"{key}={settings[key]}")
        if parts:
            lines.append("Settings: " + ", ".join(parts))
    lines.append("")
    estimator_by_law = {
        str(row.get("law", "")).strip().lower(): row
        for row in estimator_rows
    }
    if not summary_rows:
        lines.append("No campaign rows found.")
        return "\n".join(lines) + "\n"

    for row in summary_rows:
        law_key = str(row.get("law", "")).strip().lower()
        label = PAPER_LAW_LABELS.get(law_key, law_key)
        lines.append(
            f"Law {law_key} ({label}): N={int(row.get('n_total', 0))} "
            f"success_rate={_fmt_value(row.get('success_rate'), '.4f')} "
            f"(converged={int(row.get('n_converged', 0))}, "
            f"max_steps={int(row.get('n_max_steps', 0))}, "
            f"nonfinite={int(row.get('n_nonfinite', 0))}, "
            f"exception={int(row.get('n_exception', 0))}, "
            f"other={int(row.get('n_other_status', 0))}, "
            f"finite_all={int(row.get('n_finite_all', 0))})"
        )
        metric_specs = (
            ("total_dv", "total_dv [m/s]", "_ms"),
            ("total_tof", "total_tof [h]", "_h"),
            ("num_steps", "num_steps", ""),
        )
        for prefix, prefix_label in (
            ("conv", "conditional converged"),
            ("finite_all", "finite-all"),
        ):
            for metric, metric_label, unit_suffix in metric_specs:
                fields = []
                for key in SUMMARY_STAT_KEYS:
                    column = f"{prefix}_{metric}_{key}{unit_suffix}"
                    fields.append(
                        f"{key}={_fmt_value(row.get(column), '.3f')}"
                    )
                lines.append(
                    f"  {prefix_label} {metric_label}: "
                    + ", ".join(fields)
                )
        estimator = estimator_by_law.get(law_key)
        if estimator is not None:
            for suffix, prefix_label in (
                ("", "converged"),
                ("finite_all_", "finite-all"),
            ):
                ratio_prefix = (
                    "finite_all" if suffix.startswith("finite_all") else "converged"
                )
                lines.append(
                    f"  estimator [{prefix_label}] "
                    f"N_ratio={int(estimator.get(f'n_ratio_{ratio_prefix}', 0))}: "
                    f"mu_g={_fmt_value(estimator.get(f'{suffix}mu_g'), '.4f')}, "
                    f"GSD={_fmt_value(estimator.get(f'{suffix}gsd'), '.4f')}, "
                    f"median_ratio={_fmt_value(estimator.get(f'{suffix}median_ratio'), '.4f')}, "
                    f"mean_ratio={_fmt_value(estimator.get(f'{suffix}mean_ratio'), '.4f')}"
                )
                lines.append(
                    "    actual dv mean/median="
                    f"{_fmt_value(estimator.get(f'{suffix}mean_actual_dv_ms'), '.2f')}/"
                    f"{_fmt_value(estimator.get(f'{suffix}median_actual_dv_ms'), '.2f')} m/s; "
                    "est dv mean/median="
                    f"{_fmt_value(estimator.get(f'{suffix}mean_est_dv_ms'), '.2f')}/"
                    f"{_fmt_value(estimator.get(f'{suffix}median_est_dv_ms'), '.2f')} m/s"
                )
        lines.append("")
    return "\n".join(lines) + "\n"


def concatenate_wide_tables(tables: Sequence[WideTable]) -> WideTable:
    """Concatenate wide tables with identical columns."""
    if not tables:
        raise ValueError("no wide tables to concatenate")
    columns = list(tables[0].columns)
    for table in tables[1:]:
        if list(table.columns) != columns:
            raise ValueError(
                "cannot concatenate wide tables with different columns: "
                f"{columns} vs {list(table.columns)}"
            )
    arrays: dict[str, np.ndarray] = {}
    for column in columns:
        arrays[column] = np.concatenate(
            [table.arrays[column] for table in tables]
        )
    return WideTable(
        columns=columns,
        arrays=arrays,
        n=int(sum(table.n for table in tables)),
    )


def load_campaign_table(input_path: str | Path) -> WideTable:
    """
    Load a campaign CSV or directory into a :class:`WideTable`.

    A file is loaded directly with :func:`load_wide_runs`. A directory uses
    ``all_laws.csv`` when present, otherwise concatenates the expected
    ``<law>_gamma100.csv`` per-law campaign files in paper law order.
    """
    path = Path(input_path)
    if path.is_dir():
        combined = path / "all_laws.csv"
        if combined.exists():
            return load_wide_runs(combined)
        tables = []
        for law_key in PAPER_LAW_ORDER:
            law_path = path / f"{law_key}_gamma100.csv"
            if law_path.exists():
                tables.append(load_wide_runs(law_path))
        if not tables:
            raise FileNotFoundError(
                f"no all_laws.csv or per-law gamma100 CSVs in {path}"
            )
        return concatenate_wide_tables(tables)
    if not path.exists():
        raise FileNotFoundError(f"campaign input not found: {path}")
    return load_wide_runs(path)


def combine_wide_csvs(
    input_paths: Sequence[str | Path],
    output_path: str | Path,
) -> Path:
    """Concatenate wide-schema CSVs with one validated header."""
    paths = [Path(path) for path in input_paths]
    if not paths:
        raise ValueError("no input CSVs to combine")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as out_handle:
        writer = csv.writer(out_handle)
        writer.writerow(WIDE_CSV_COLUMNS)
        for path in paths:
            with path.open("r", newline="", encoding="utf-8") as handle:
                reader = csv.reader(handle)
                try:
                    header = [token.strip() for token in next(reader)]
                except StopIteration as exc:
                    raise ValueError(f"empty CSV file: {path}") from exc
                if header != WIDE_CSV_COLUMNS:
                    raise ValueError(
                        f"CSV {path} header does not match wide schema"
                    )
                for line_number, raw in enumerate(reader, start=2):
                    if not raw:
                        continue
                    if len(raw) != len(WIDE_CSV_COLUMNS):
                        raise ValueError(
                            f"{path}: line {line_number} has {len(raw)} "
                            f"fields; expected {len(WIDE_CSV_COLUMNS)}"
                        )
                    writer.writerow(raw)
    return output_path


# ---------------------------------------------------------------------------
# E2 panel data and figures
# ---------------------------------------------------------------------------


@dataclass
class McPanelData:
    """Converged rows and estimates for one law's E2 panels."""

    law: str
    initial_clf: np.ndarray
    total_dv: np.ndarray
    actual_dv: np.ndarray
    est_dv: np.ndarray

    @property
    def label(self) -> str:
        """Paper-facing law label."""
        return PAPER_LAW_LABELS.get(self.law, self.law)

    @property
    def color(self) -> str:
        """Explicit paper law color."""
        return PAPER_LAW_COLORS.get(self.law, "black")


def build_law_panel_data(
    table: WideTable,
    estimates: np.ndarray,
    law: str,
) -> McPanelData:
    """Extract converged-row panel arrays for one law."""
    law_key = str(law).strip().lower()
    est = np.asarray(estimates, dtype=float).reshape(-1)
    if est.shape != (table.n,):
        raise ValueError(
            f"estimates must have shape ({table.n},); got {est.shape}"
        )
    mask = (table.law == law_key) & (table.status == "converged")
    total_dv = table.numeric("total_dv")[mask].copy()
    return McPanelData(
        law=law_key,
        initial_clf=table.numeric("initial_lyapunov_value")[mask].copy(),
        total_dv=total_dv,
        actual_dv=total_dv.copy(),
        est_dv=est[mask].copy(),
    )


def _clf_dv_arrays(
    initial_clf: Any,
    total_dv: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Filter CLF/delta-v pairs to finite positive CLF and finite delta-v."""
    x = np.asarray(initial_clf, dtype=float).reshape(-1)
    y = np.asarray(total_dv, dtype=float).reshape(-1)
    if x.shape != y.shape:
        raise ValueError("initial_clf and total_dv must have matching shapes")
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0.0)
    return x[mask], y[mask]


def _configure_log_axis(ax: Any, which: str) -> None:
    """Use readable ticks on a log axis, avoiding crowded minor labels."""
    axis = ax.xaxis if which == "x" else ax.yaxis
    limits = ax.get_xlim() if which == "x" else ax.get_ylim()
    lo, hi = sorted(float(value) for value in limits)
    axis.set_minor_formatter(NullFormatter())
    if lo <= 0.0 or hi <= lo:
        return
    span_decades = math.log10(hi / lo)
    if span_decades <= 2.2:
        axis.set_major_locator(
            LogLocator(base=10.0, subs=(1.0, 2.0, 5.0))
        )
        axis.set_major_formatter(
            FuncFormatter(lambda value, _: f"{value:g}")
        )


def _placeholder(ax: Any, text: str = "No converged rows") -> None:
    """Place centered placeholder text on an empty axis."""
    ax.text(
        0.5,
        0.5,
        text,
        ha="center",
        va="center",
        transform=ax.transAxes,
        fontsize=8,
    )


def _add_note(
    ax: Any,
    text: str,
    *,
    x: float = 0.98,
    y: float = 0.03,
    ha: str = "right",
    va: str = "bottom",
) -> None:
    """Add a small readable note (e.g. clipped-range info) to an axis."""
    if not text:
        return
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        ha=ha,
        va=va,
        fontsize=5.8,
        bbox={
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.78,
            "pad": 1.0,
        },
        zorder=30,
    )


def _panel_legend_kwargs() -> dict[str, Any]:
    """Return compact legend styling for a small paper panel."""
    return {
        "fontsize": 5.2,
        "loc": "lower right",
        "frameon": True,
        "facecolor": "white",
        "framealpha": 0.85,
        "edgecolor": "none",
        "handlelength": 1.2,
        "handletextpad": 0.4,
        "borderpad": 0.3,
    }


def _draw_clf_dv_panel(
    ax: Any,
    law: str,
    initial_clf: Any,
    total_dv: Any,
    *,
    percentiles: tuple[float, float] = DEFAULT_PLOT_PERCENTILES,
) -> None:
    """Draw initial CLF vs total delta-v with robust log/linear bounds."""
    lower_pct, upper_pct = validate_percentiles(percentiles)
    color = PAPER_LAW_COLORS.get(str(law).strip().lower(), "black")
    x, y = _clf_dv_arrays(initial_clf, total_dv)
    ax.set_xlabel("Initial nondimensional CLF value")
    ax.set_ylabel(r"Total $\Delta v$ (m/s)")
    if x.size == 0:
        _placeholder(ax)
        return
    x_limits = robust_limits(
        x, lower_pct=lower_pct, upper_pct=upper_pct, log=True
    )
    y_limits = robust_limits(
        y,
        lower_pct=lower_pct,
        upper_pct=upper_pct,
        include_zero=True,
    )
    inside = (
        (x >= x_limits.lower)
        & (x <= x_limits.upper)
        & (y >= y_limits.lower)
        & (y <= y_limits.upper)
    )
    shown = inside if np.any(inside) else np.ones(x.shape, dtype=bool)
    ax.scatter(
        x[shown],
        y[shown],
        s=2.2,
        color=color,
        alpha=0.28,
        linewidths=0,
        rasterized=True,
    )
    ax.set_xscale("log")
    if x_limits.n_finite:
        ax.set_xlim(x_limits.lower, x_limits.upper)
    if y_limits.n_finite:
        ax.set_ylim(y_limits.lower, y_limits.upper)
    _configure_log_axis(ax, "x")
    notes = [f"N={x.size}"]
    if x_limits.n_finite:
        notes.append(x_limits.annotation("x"))
    if y_limits.n_finite:
        notes.append(y_limits.annotation("y"))
    _add_note(ax, "\n".join(notes), x=0.03, y=0.97, ha="left", va="top")


def _draw_est_vs_actual_panel(
    ax: Any,
    law: str,
    actual_dv: Any,
    est_dv: Any,
    *,
    percentiles: tuple[float, float] = DEFAULT_PLOT_PERCENTILES,
    legend: bool = True,
) -> None:
    """Draw estimated vs actual delta-v on log-log axes with wedge."""
    lower_pct, upper_pct = validate_percentiles(percentiles)
    color = PAPER_LAW_COLORS.get(str(law).strip().lower(), "black")
    actual, est = _positive_ratio_arrays(actual_dv, est_dv)
    ax.set_xlabel(r"Actual $\Delta v$ (m/s)")
    ax.set_ylabel(r"Q-law estimated $\Delta v$ (m/s)")
    if actual.size == 0:
        _placeholder(ax)
        return
    x_limits = robust_limits(
        actual, lower_pct=lower_pct, upper_pct=upper_pct, log=True
    )
    y_limits = robust_limits(
        est, lower_pct=lower_pct, upper_pct=upper_pct, log=True
    )
    inside = (
        (actual >= x_limits.lower)
        & (actual <= x_limits.upper)
        & (est >= y_limits.lower)
        & (est <= y_limits.upper)
    )
    shown = inside if np.any(inside) else np.ones(actual.shape, dtype=bool)
    ax.scatter(
        actual[shown],
        est[shown],
        s=2.2,
        color=color,
        alpha=0.28,
        linewidths=0,
        rasterized=True,
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    if x_limits.n_finite:
        ax.set_xlim(x_limits.lower, x_limits.upper)
    if y_limits.n_finite:
        ax.set_ylim(y_limits.lower, y_limits.upper)
    _configure_log_axis(ax, "x")
    _configure_log_axis(ax, "y")
    if not (x_limits.n_finite and y_limits.n_finite):
        _placeholder(ax, "No finite estimates")
        return
    line_x = np.asarray([x_limits.lower, x_limits.upper], dtype=float)
    ax.plot(
        line_x,
        line_x,
        color="black",
        linestyle="--",
        linewidth=0.9,
        label=r"Ideal $\hat{v}=v$",
    )
    stats = estimator_ratio_stats(actual, est)
    mu_g = stats["mu_g"]
    gsd = stats["gsd"]
    if math.isfinite(mu_g) and math.isfinite(gsd) and gsd > 0.0:
        lower_band = line_x * (mu_g / gsd)
        upper_band = line_x * (mu_g * gsd)
        ax.fill_between(
            line_x,
            lower_band,
            upper_band,
            color="tab:red",
            alpha=0.16,
            linewidth=0.0,
            label=rf"$\pm1\sigma_{{\ln}}$ (GSD={gsd:.2f})",
        )
        ax.plot(
            line_x,
            lower_band,
            color="tab:red",
            linestyle=":",
            linewidth=0.6,
        )
        ax.plot(
            line_x,
            upper_band,
            color="tab:red",
            linestyle=":",
            linewidth=0.6,
        )
    clipped = int(actual.size - np.sum(inside))
    notes = [
        f"N={actual.size}",
        rf"$\mu_g={mu_g:.2f}$, GSD={gsd:.2f}",
        f"p{lower_pct:g}-p{upper_pct:g}; {clipped} clipped",
    ]
    _add_note(ax, "\n".join(notes), x=0.03, y=0.97, ha="left", va="top")
    if legend:
        ax.legend(**_panel_legend_kwargs())


def _draw_logratio_panel(
    ax: Any,
    law: str,
    actual_dv: Any,
    est_dv: Any,
    *,
    percentiles: tuple[float, float] = DEFAULT_PLOT_PERCENTILES,
    legend: bool = True,
) -> None:
    """Draw the log-ratio histogram, scaled normal fit, and mean line."""
    lower_pct, upper_pct = validate_percentiles(percentiles)
    color = PAPER_LAW_COLORS.get(str(law).strip().lower(), "black")
    actual, est = _positive_ratio_arrays(actual_dv, est_dv)
    ax.set_xlabel(r"$\ln(\Delta\hat{v}/\Delta v)$")
    ax.set_ylabel("Frequency")
    if actual.size == 0:
        _placeholder(ax)
        return
    ratio = est / actual
    log_ratio = np.log(ratio)
    mu = float(np.mean(log_ratio))
    sigma = float(np.std(log_ratio))
    mu_g = float(np.exp(mu))
    gsd = float(np.exp(sigma))
    limits = robust_limits(
        log_ratio, lower_pct=lower_pct, upper_pct=upper_pct
    )
    if not limits.n_finite or limits.upper <= limits.lower:
        _placeholder(ax, "No finite ratios")
        return
    inside = (log_ratio >= limits.lower) & (log_ratio <= limits.upper)
    n_inside = int(np.sum(inside))
    bins = 30
    ax.hist(
        log_ratio[inside],
        bins=bins,
        range=(limits.lower, limits.upper),
        color=color,
        alpha=0.35,
        edgecolor="black",
        linewidth=0.4,
    )
    ax.set_xlim(limits.lower, limits.upper)
    if sigma > 0.0 and n_inside > 0:
        grid = np.linspace(limits.lower, limits.upper, 200)
        bin_width = (limits.upper - limits.lower) / bins
        pdf_vals = (
            np.exp(-0.5 * ((grid - mu) / sigma) ** 2)
            / (sigma * math.sqrt(2.0 * math.pi))
            * n_inside
            * bin_width
        )
        ax.plot(
            grid,
            pdf_vals,
            color="black",
            linewidth=1.0,
            label="Normal fit",
        )
    ax.axvline(
        mu,
        color="black",
        linestyle="--",
        linewidth=0.9,
        label=rf"$\mu_{{\ln}}={mu:.2f}$",
    )
    clipped = int(actual.size - n_inside)
    notes = [
        f"N={actual.size}",
        rf"$\mu_g={mu_g:.2f}$, GSD={gsd:.2f}",
        f"x p{lower_pct:g}-p{upper_pct:g}; {clipped} clipped",
    ]
    _add_note(ax, "\n".join(notes), x=0.03, y=0.97, ha="left", va="top")
    if legend:
        ax.legend(**_panel_legend_kwargs())


def _new_panel_figure() -> tuple[Figure, Any]:
    """Create a standard small single-panel figure."""
    apply_style()
    return plt.subplots(1, 1, figsize=FIG_SMALL)


def build_clf_dv_figure(
    law: str,
    initial_clf: Any,
    total_dv: Any,
    *,
    percentiles: tuple[float, float] = DEFAULT_PLOT_PERCENTILES,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure:
    """Build the single-panel initial-CLF vs total delta-v figure."""
    fig, ax = _new_panel_figure()
    _draw_clf_dv_panel(
        ax,
        law,
        initial_clf,
        total_dv,
        percentiles=percentiles,
    )
    if save_path is not None or show:
        finish_figure(fig, save_path=save_path, show=show)
    return fig


def build_est_vs_actual_figure(
    law: str,
    actual_dv: Any,
    est_dv: Any,
    *,
    percentiles: tuple[float, float] = DEFAULT_PLOT_PERCENTILES,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure:
    """Build the single-panel estimated vs actual delta-v figure."""
    fig, ax = _new_panel_figure()
    _draw_est_vs_actual_panel(
        ax,
        law,
        actual_dv,
        est_dv,
        percentiles=percentiles,
    )
    if save_path is not None or show:
        finish_figure(fig, save_path=save_path, show=show)
    return fig


def build_logratio_figure(
    law: str,
    actual_dv: Any,
    est_dv: Any,
    *,
    percentiles: tuple[float, float] = DEFAULT_PLOT_PERCENTILES,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure:
    """Build the single-panel log-ratio histogram figure."""
    fig, ax = _new_panel_figure()
    _draw_logratio_panel(
        ax,
        law,
        actual_dv,
        est_dv,
        percentiles=percentiles,
    )
    if save_path is not None or show:
        finish_figure(fig, save_path=save_path, show=show)
    return fig


_COLUMN_LABELS = (
    r"Initial CLF vs $\Delta v$",
    r"Estimated vs actual $\Delta v$",
    r"$\ln(\Delta\hat{v}/\Delta v)$ distribution",
)


def build_mc_grid_figure(
    panel_data: Mapping[str, McPanelData] | Sequence[McPanelData],
    *,
    percentiles: tuple[float, float] = DEFAULT_PLOT_PERCENTILES,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure:
    """
    Build the 3x3 E2 grid (rows: laws, columns: CLF/dv, estimator, ratio).

    Missing canonical laws are rendered as placeholder panels so the grid is
    always 3x3. Individual axes have no titles; row and column labels are
    placed outside the panel axes.
    """
    if isinstance(panel_data, Mapping):
        data_by_law = {
            str(key).strip().lower(): value
            for key, value in panel_data.items()
        }
    else:
        data_by_law = {
            item.law.strip().lower(): item for item in panel_data
        }
    apply_style()
    fig_width = 3.0 * FIG_SMALL[0]
    fig_height = 3.0 * FIG_SMALL[1]
    fig, axes = plt.subplots(3, 3, figsize=(fig_width, fig_height))
    for row, law in enumerate(PAPER_LAW_ORDER):
        data = data_by_law.get(law)
        initial_clf = data.initial_clf if data is not None else []
        total_dv = data.total_dv if data is not None else []
        actual_dv = data.actual_dv if data is not None else []
        est_dv = data.est_dv if data is not None else []
        _draw_clf_dv_panel(
            axes[row, 0],
            law,
            initial_clf,
            total_dv,
            percentiles=percentiles,
        )
        _draw_est_vs_actual_panel(
            axes[row, 1],
            law,
            actual_dv,
            est_dv,
            percentiles=percentiles,
            legend=row == 0,
        )
        _draw_logratio_panel(
            axes[row, 2],
            law,
            actual_dv,
            est_dv,
            percentiles=percentiles,
            legend=row == 0,
        )
        axes[row, 0].text(
            -0.28,
            0.5,
            PAPER_LAW_LABELS.get(law, law),
            transform=axes[row, 0].transAxes,
            rotation=90,
            ha="center",
            va="center",
            fontsize=9,
            clip_on=False,
        )
    for column, label in enumerate(_COLUMN_LABELS):
        axes[0, column].text(
            0.5,
            1.04,
            label,
            transform=axes[0, column].transAxes,
            ha="center",
            va="bottom",
            fontsize=8,
            clip_on=False,
        )
    if save_path is not None or show:
        finish_figure(fig, save_path=save_path, show=show)
    return fig


def generate_e2_assets(
    table: WideTable,
    output_dir: str | Path,
    *,
    percentiles: tuple[float, float] = DEFAULT_PLOT_PERCENTILES,
    estimates: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Write E2 individual panel PDFs and the 3x3 grid under ``output_dir``.

    Returns a dictionary with the output directory, individual/grid paths,
    estimator ratio statistics per law, and panel data.
    """
    lower_pct, upper_pct = validate_percentiles(percentiles)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if estimates is None:
        estimates = compute_estimates(table)
    present_laws = [
        law for law in PAPER_LAW_ORDER if bool(np.any(table.law == law))
    ]
    panel_data = {
        law: build_law_panel_data(table, estimates, law)
        for law in present_laws
    }
    panel_paths: dict[str, dict[str, Path]] = {}
    ratio_stats: dict[str, dict[str, float]] = {}
    for law, data in panel_data.items():
        clf_path = output_dir / f"mc_{law}_clf_dv.pdf"
        est_path = output_dir / f"mc_{law}_est_vs_actual.pdf"
        ratio_path = output_dir / f"mc_{law}_logratio.pdf"
        build_clf_dv_figure(
            law,
            data.initial_clf,
            data.total_dv,
            percentiles=(lower_pct, upper_pct),
            save_path=clf_path,
        )
        build_est_vs_actual_figure(
            law,
            data.actual_dv,
            data.est_dv,
            percentiles=(lower_pct, upper_pct),
            save_path=est_path,
        )
        build_logratio_figure(
            law,
            data.actual_dv,
            data.est_dv,
            percentiles=(lower_pct, upper_pct),
            save_path=ratio_path,
        )
        panel_paths[law] = {
            "clf_dv": clf_path,
            "est_vs_actual": est_path,
            "logratio": ratio_path,
        }
        ratio_stats[law] = estimator_ratio_stats(
            data.actual_dv, data.est_dv
        )
    grid_path = output_dir / GRID_FILENAME
    build_mc_grid_figure(
        panel_data,
        percentiles=(lower_pct, upper_pct),
        save_path=grid_path,
    )
    return {
        "output_dir": output_dir,
        "panel_paths": panel_paths,
        "grid_path": grid_path,
        "panel_data": panel_data,
        "estimator_stats": ratio_stats,
    }


__all__ = [
    "CAMPAIGN_SUMMARY_COLUMNS",
    "ESTIMATOR_STATS_COLUMNS",
    "ESTIMATOR_STATS_FILENAME",
    "GRID_FILENAME",
    "PANEL_COLUMNS",
    "PAPER_LAW_COLORS",
    "PAPER_LAW_LABELS",
    "PAPER_LAW_ORDER",
    "SUMMARY_CSV_FILENAME",
    "SUMMARY_TXT_FILENAME",
    "McPanelData",
    "build_clf_dv_figure",
    "build_est_vs_actual_figure",
    "build_law_panel_data",
    "build_logratio_figure",
    "build_mc_grid_figure",
    "combine_wide_csvs",
    "compute_campaign_summary",
    "compute_estimates",
    "compute_estimator_stats",
    "concatenate_wide_tables",
    "estimator_ratio_stats",
    "format_campaign_summary_text",
    "generate_e2_assets",
    "load_campaign_table",
    "write_campaign_summary_csv",
    "write_estimator_stats_csv",
]
