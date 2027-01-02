"""Postprocessing for wide Monte Carlo campaign CSV files.

Provides legacy (16/18-column) postprocessing for backward compatibility and
wide-mode analysis: per-law summaries, a failure/warning taxonomy, problem
case export, aggregate diagnostic figures, and bounded detailed figures for
representative problem cases. All plotting uses the non-interactive Agg
backend and standard ILF figure sizes (small 3.5x2.5 in, large 7x5 in).
"""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import jax
import jax.numpy as jnp
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter

from ilf.converters import keplerian_to_cartesian, keplerian_to_mee
from ilf.guidance.qlaw import est_dv_go
from ilf.nondim import LU, MU_EARTH, TU, nondimensionalize_elements
from ilf.plotting import (
    DEFAULT_PLOT_PERCENTILES,
    FIG_LARGE,
    FIG_SMALL,
    apply_style,
    plot_clf,
    plot_elements,
    plot_impulse_stem,
    plot_trajectory_3d,
    robust_limits,
    validate_percentiles,
)
from ilf.trajectory import Trajectory

from .cases import wrap_to_pi
from .legacy import LEGACY_CSV_COLUMNS, LEGACY_EXTENDED_CSV_COLUMNS
from .mc import (
    LAW_DEFAULTS,
    LAW_NAMES,
    STATE_COLUMNS,
    STATUSES,
    WIDE_CSV_COLUMNS,
    CaseSimulation,
    build_guidance,
    run_case_detailed,
)

LEGACY_COLUMNS = LEGACY_CSV_COLUMNS
EXTENDED_COLUMNS = LEGACY_EXTENDED_CSV_COLUMNS
REQUIRED_COLUMNS = LEGACY_COLUMNS
WIDE_REQUIRED_COLUMNS = WIDE_CSV_COLUMNS
WIDE_STRING_COLUMNS = {"law", "status", "failure_reason"}
WIDE_INT_COLUMNS = {"case_id", "num_steps", "converged"}

PROBLEM_CATEGORY_ORDER = (
    "max_steps_near_tol",
    "max_steps_stalled",
    "nonfinite",
    "exception",
    "clf_growth",
    "huge_dv",
    "huge_tof",
    "near_singular",
    "final_rp_below_rp_min",
)
FIGURE_CATEGORY_PRIORITY = (
    "max_steps_near_tol",
    "max_steps_stalled",
    "clf_growth",
    "huge_dv",
    "huge_tof",
    "near_singular",
    "final_rp_below_rp_min",
    "nonfinite",
    "exception",
)
STAT_KEYS = ("median", "mean", "q25", "q75", "p95")
STATUS_COUNT_COLUMNS = (
    "n_converged",
    "n_max_steps",
    "n_nonfinite",
    "n_exception",
    "n_other_status",
)
# ``nonfinite`` and ``exception`` are already status columns; emit each
# category count exactly once in SUMMARY_COLUMNS.
SUMMARY_CATEGORY_ORDER = tuple(
    category
    for category in PROBLEM_CATEGORY_ORDER
    if f"n_{category}" not in STATUS_COUNT_COLUMNS
)
SUMMARY_COLUMNS = [
    "law",
    "n_total",
    *STATUS_COUNT_COLUMNS,
    "success_rate",
    *[f"n_{category}" for category in SUMMARY_CATEGORY_ORDER],
    "n_flagged",
    *[f"conv_total_dv_{key}_ms" for key in STAT_KEYS],
    *[f"conv_total_tof_{key}_h" for key in STAT_KEYS],
    *[f"conv_num_steps_{key}" for key in STAT_KEYS],
]


# ---------------------------------------------------------------------------
# Legacy CSV helpers (backward-compatible)
# ---------------------------------------------------------------------------


def column_indices(columns: list[str]) -> dict[str, int]:
    """Map column names to column indices."""
    return {name: i for i, name in enumerate(columns)}


def load_legacy_runs(path: str | Path) -> tuple[list[str], np.ndarray]:
    """
    Load a legacy 16- or 18-column Monte Carlo CSV safely.

    Parameters
    ----------
    path : str or Path
        Path to the CSV file. Headerless files are accepted when their column
        count identifies the layout.

    Returns
    -------
    tuple[list[str], np.ndarray]
        Column names and numeric data array with shape ``(N, n_columns)``.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        first_line = f.readline().strip()
    if not first_line:
        raise ValueError(f"empty CSV file: {path}")

    header_tokens = [tok.strip() for tok in first_line.split(",")]
    has_header = False
    try:
        for tok in header_tokens:
            float(tok)
    except ValueError:
        has_header = True

    if has_header:
        columns = header_tokens
        missing = [col for col in REQUIRED_COLUMNS if col not in columns]
        if missing:
            raise ValueError(f"CSV header is missing required columns: {missing}")
        data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
        return columns, data

    data = np.loadtxt(path, delimiter=",", ndmin=2)
    if data.shape[1] == len(EXTENDED_COLUMNS):
        columns = EXTENDED_COLUMNS
    elif data.shape[1] == len(LEGACY_COLUMNS):
        columns = LEGACY_COLUMNS
    else:
        raise ValueError(
            f"headerless CSV has {data.shape[1]} columns; expected "
            f"{len(LEGACY_COLUMNS)} (legacy) or {len(EXTENDED_COLUMNS)} "
            "(extended)"
        )
    return columns, data


def select_legacy_valid_runs(
    columns: list[str],
    data: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Filter legacy runs to finite rows with ``total_dv < 4000`` and CLF < 1.

    Parameters
    ----------
    columns : list[str]
        Column names corresponding to ``data``.
    data : np.ndarray
        Numeric data array with shape ``(N, n_columns)``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Filtered data array and boolean mask over the original rows.
    """
    idx = column_indices(columns)
    state_indices = [idx[col] for col in REQUIRED_COLUMNS[:12]]
    dv = data[:, idx["total_dv"]]
    v0 = data[:, idx["initial_lyapunov_value"]]
    finite = np.all(np.isfinite(data[:, state_indices]), axis=1)
    mask = finite & np.isfinite(dv) & np.isfinite(v0) & (dv < 4000) & (v0 < 1)
    return data[mask], mask


def estimate_dv_ms(ch_kep: np.ndarray, tg_kep: np.ndarray) -> np.ndarray:
    """
    Estimate Q-law delta-v to go for arrays of Keplerian states.

    Uses the repository's global ``LU``/``TU`` dimensional scaling and
    evaluates in bounded chunks to stay comfortable on the small worker.

    Parameters
    ----------
    ch_kep : np.ndarray
        Chaser Keplerian states ``[a, e, i, raan, argp, nu]``, shape
        ``(N, 6)``, with ``a`` in metres.
    tg_kep : np.ndarray
        Target Keplerian states, shape ``(N, 6)``, with ``a`` in metres.

    Returns
    -------
    np.ndarray
        Estimated delta-v in m/s, shape ``(N,)``.
    """
    ch_kep = np.atleast_2d(np.asarray(ch_kep, dtype=float))
    tg_kep = np.atleast_2d(np.asarray(tg_kep, dtype=float))
    if ch_kep.shape != tg_kep.shape:
        raise ValueError("chaser and target arrays must have the same shape")
    if ch_kep.shape[0] == 0:
        return np.empty(0, dtype=float)

    result = np.empty(ch_kep.shape[0], dtype=float)
    chunk_size = 2048
    for start in range(0, ch_kep.shape[0], chunk_size):
        stop = start + chunk_size
        ch_block = ch_kep[start:stop]
        tg_block = tg_kep[start:stop]
        ch_mee = jax.vmap(keplerian_to_mee)(jnp.asarray(ch_block))
        tg_mee = jax.vmap(keplerian_to_mee)(jnp.asarray(tg_block))
        ch_mee_nd = jax.vmap(nondimensionalize_elements)(ch_mee)
        tg_mee_nd = jax.vmap(nondimensionalize_elements)(tg_mee)
        dv_nd = jax.vmap(est_dv_go)(ch_mee_nd, tg_mee_nd)
        result[start:stop] = np.asarray(dv_nd, dtype=float) * (
            LU / float(TU)
        )
    return result


def make_legacy_plots(
    data: np.ndarray,
    columns: list[str],
    dv_est: np.ndarray,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Write legacy ``mc_results.pdf`` and ``mc_est.pdf`` into ``out_dir``."""
    idx = column_indices(columns)
    dv = data[:, idx["total_dv"]]
    v0 = data[:, idx["initial_lyapunov_value"]]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    apply_style()

    results_path = out_dir / "mc_results.pdf"
    fig, ax = plt.subplots(figsize=FIG_SMALL)
    ax.hexbin(v0, dv, gridsize=50, cmap="Blues", bins="log", mincnt=1)
    ax.set_xlabel("Initial Nondimensional CLF Value")
    ax.set_ylabel(r"Total $\Delta v$ (m/s)")
    fig.colorbar(ax.collections[0], ax=ax, label="Counts")
    fig.savefig(results_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    est_path = out_dir / "mc_est.pdf"
    fig, ax = plt.subplots(figsize=FIG_SMALL)
    ax.hexbin(dv_est, dv, gridsize=50, cmap="Blues", bins="log", mincnt=1)
    ax.set_xlabel(r"Actual $\Delta v$ (m/s)")
    ax.set_ylabel(r"Q-law Estimated $\Delta v$ (m/s)")
    fig.colorbar(ax.collections[0], ax=ax, label="Counts")
    fig.savefig(est_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return results_path, est_path


def run_legacy_postprocess(
    input_path: str | Path,
    output_dir: str | Path | None = None,
) -> tuple[Path, Path] | None:
    """Run legacy postprocessing (filters, ratio summary, two PDFs)."""
    input_path = Path(input_path)
    columns, data = load_legacy_runs(input_path)
    print(f"Read {len(data)} runs from {input_path}")

    valid, _ = select_legacy_valid_runs(columns, data)
    print(
        f"Filtered to {len(valid)} runs "
        f"(total_dv < 4000 m/s, initial_lyapunov_value < 1, finite)"
    )
    if len(valid) == 0:
        print("No valid runs to postprocess; skipping statistics and plots")
        return None

    idx = column_indices(columns)
    dv = valid[:, idx["total_dv"]]
    ch_cols = [idx[col] for col in REQUIRED_COLUMNS[:6]]
    tg_cols = [idx[col] for col in REQUIRED_COLUMNS[6:12]]
    dv_est = estimate_dv_ms(valid[:, ch_cols], valid[:, tg_cols])

    positive = dv > 0
    ratio = dv_est[positive] / dv[positive]
    ratio = ratio[np.isfinite(ratio)]
    print(f"N valid runs: {len(valid)}")
    if ratio.size > 0:
        print(f"Mean ratio of estimated to actual delta-v: {np.mean(ratio):.3f}")
        print(
            f"Geometric standard deviation (GSD): "
            f"{np.exp(np.std(np.log(ratio))):.3f}"
        )
        print(f"Median ratio of estimated to actual delta-v: {np.median(ratio):.3f}")
    else:
        print("Mean ratio of estimated to actual delta-v: n/a")
    print(f"Mean total_dv: {np.mean(dv):.2f} m/s")
    print(f"Mean estimated dv: {np.mean(dv_est):.2f} m/s")

    if "converged" in idx:
        conv_all = data[:, idx["converged"]] > 0.5
        conv_valid = valid[:, idx["converged"]] > 0.5
        print(
            f"Convergence rate (all runs): {np.mean(conv_all):.4f} "
            f"({int(np.sum(conv_all))}/{len(data)})"
        )
        print(
            f"Convergence rate (filtered runs): {np.mean(conv_valid):.4f} "
            f"({int(np.sum(conv_valid))}/{len(valid)})"
        )
    elif "final_clf" in idx:
        conv_valid = valid[:, idx["final_clf"]] < 1e-6
        print(
            f"Convergence rate (filtered runs, final_clf < 1e-6): "
            f"{np.mean(conv_valid):.4f} ({int(np.sum(conv_valid))}/{len(valid)})"
        )
    else:
        print("Convergence rate: n/a (legacy CSV has no converged/final_clf column)")

    out_dir = input_path.parent if output_dir is None else Path(output_dir)
    results_path, est_path = make_legacy_plots(valid, columns, dv_est, out_dir)
    print(f"Wrote {results_path}")
    print(f"Wrote {est_path}")
    return results_path, est_path


# ---------------------------------------------------------------------------
# Format detection and wide CSV loading
# ---------------------------------------------------------------------------


def detect_csv_format(path: str | Path) -> str:
    """
    Detect whether a CSV is a legacy 16/18-column file or a wide file.

    Parameters
    ----------
    path : str or Path
        CSV file path.

    Returns
    -------
    str
        ``"wide"`` or ``"legacy"``.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        first_line = f.readline().strip()
    if not first_line:
        raise ValueError(f"empty CSV file: {path}")
    tokens = [tok.strip() for tok in next(csv.reader([first_line]))]
    if not tokens:
        raise ValueError(f"empty CSV header in {path}")
    has_header = False
    try:
        for token in tokens:
            float(token)
    except ValueError:
        has_header = True

    if has_header:
        token_set = set(tokens)
        if {"case_id", "law", "status"} <= token_set:
            return "wide"
        if all(col in token_set for col in LEGACY_COLUMNS):
            return "legacy"
        raise ValueError(f"unrecognized CSV header in {path}: {tokens}")
    if len(tokens) in (len(LEGACY_COLUMNS), len(EXTENDED_COLUMNS)):
        return "legacy"
    raise ValueError(
        f"unrecognized headerless CSV width in {path}: {len(tokens)} columns"
    )


@dataclass
class WideTable:
    """Parsed wide CSV table with numeric and string columns."""

    columns: list[str]
    arrays: dict[str, np.ndarray]
    n: int

    def numeric(self, name: str) -> np.ndarray:
        """Return a numeric column as a float array."""
        if name not in self.arrays:
            raise KeyError(name)
        return np.asarray(self.arrays[name], dtype=float)

    def string(self, name: str) -> np.ndarray:
        """Return a string column as an object array."""
        if name not in self.arrays:
            raise KeyError(name)
        return np.asarray(self.arrays[name], dtype=object)

    @property
    def law(self) -> np.ndarray:
        """Normalized lower-case law names."""
        return np.asarray(
            [str(value).strip().lower() for value in self.arrays["law"]],
            dtype=object,
        )

    @property
    def status(self) -> np.ndarray:
        """Normalized lower-case status strings."""
        return np.asarray(
            [str(value).strip().lower() for value in self.arrays["status"]],
            dtype=object,
        )

    @property
    def failure_reason(self) -> np.ndarray:
        """Failure reason strings."""
        return np.asarray(
            [str(value) for value in self.arrays["failure_reason"]],
            dtype=object,
        )


def load_wide_runs(path: str | Path) -> WideTable:
    """
    Load a wide Monte Carlo CSV, preserving strings and NaN values.

    Parameters
    ----------
    path : str or Path
        Wide results CSV path.

    Returns
    -------
    WideTable
        Parsed table.
    """
    path = Path(path)
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        try:
            header = [token.strip() for token in next(reader)]
        except StopIteration as exc:
            raise ValueError(f"empty CSV file: {path}") from exc
        missing = [col for col in WIDE_CSV_COLUMNS if col not in header]
        if missing:
            raise ValueError(f"wide CSV {path} is missing columns: {missing}")
        raw_values: dict[str, list[str]] = {col: [] for col in header}
        for line_number, raw in enumerate(reader, start=2):
            if not raw:
                continue
            if len(raw) != len(header):
                raise ValueError(
                    f"{path}: line {line_number} has {len(raw)} fields; "
                    f"expected {len(header)}"
                )
            for col, token in zip(header, raw, strict=True):
                raw_values[col].append(token)

    arrays: dict[str, np.ndarray] = {}
    n = len(raw_values[header[0]])
    for col in header:
        tokens = raw_values[col]
        if col in WIDE_STRING_COLUMNS:
            if col == "failure_reason":
                values = [token for token in tokens]
            else:
                values = [token.strip() for token in tokens]
            arrays[col] = np.asarray(values, dtype=object)
            continue
        numeric = np.empty(n, dtype=float)
        for row_index, token in enumerate(tokens):
            stripped = token.strip()
            if stripped == "":
                numeric[row_index] = np.nan
                continue
            try:
                numeric[row_index] = float(stripped)
            except ValueError as exc:
                raise ValueError(
                    f"{path}: column {col!r} line {row_index + 2} is not "
                    f"numeric: {token!r}"
                ) from exc
        arrays[col] = numeric
    return WideTable(columns=header, arrays=arrays, n=n)


# ---------------------------------------------------------------------------
# Problem taxonomy, summaries, and exports
# ---------------------------------------------------------------------------


def compute_case_features(table: WideTable) -> dict[str, np.ndarray]:
    """Compute derived input features used by wide-mode plots/summary."""
    ch_a = table.numeric("ch_a")
    ch_e = table.numeric("ch_e")
    ch_i = table.numeric("ch_i")
    ch_raan = table.numeric("ch_raan")
    ch_argp = table.numeric("ch_argp")
    ch_nu = table.numeric("ch_nu")
    tg_a = table.numeric("tg_a")
    tg_e = table.numeric("tg_e")
    tg_i = table.numeric("tg_i")
    tg_raan = table.numeric("tg_raan")
    tg_argp = table.numeric("tg_argp")
    return {
        "a_ch_km": ch_a / 1e3,
        "a_tg_km": tg_a / 1e3,
        "e_ch": ch_e,
        "e_tg": tg_e,
        "i_ch_deg": np.degrees(ch_i),
        "i_tg_deg": np.degrees(tg_i),
        "raan_ch_deg": np.degrees(ch_raan),
        "argp_ch_deg": np.degrees(ch_argp),
        "nu_ch_deg": np.degrees(ch_nu),
        "delta_a_km": (ch_a - tg_a) / 1e3,
        "delta_e": ch_e - tg_e,
        "delta_i_deg": np.degrees(ch_i - tg_i),
        "delta_raan_deg": np.degrees(wrap_to_pi(ch_raan - tg_raan)),
        "delta_argp_deg": np.degrees(wrap_to_pi(ch_argp - tg_argp)),
        "initial_clf": table.numeric("initial_lyapunov_value"),
    }


@dataclass
class ProblemAnalysis:
    """Per-row problem/warning flags and category counts."""

    categories: list[list[str]]
    masks: dict[str, np.ndarray]
    problem_mask: np.ndarray
    counts: dict[str, int]

    @property
    def n_problem(self) -> int:
        """Number of rows with at least one problem category."""
        return int(np.sum(self.problem_mask))


def classify_runs(
    table: WideTable,
    *,
    near_tol: float = 1e-3,
    clf_growth_factor: float = 1.0,
    huge_dv: float = 10000.0,
    huge_tof_h: float = 500.0,
    near_singular_i_min_deg: float = 1.0,
    near_singular_i_max_deg: float = 179.0,
    near_singular_e_min: float = 1e-3,
    rp_min_m: float = 6878e3,
) -> ProblemAnalysis:
    """
    Flag failure/warning categories for every wide row.

    Categories
    ----------
    max_steps_near_tol
        Status ``max_steps`` with finite ``final_clf < near_tol``.
    max_steps_stalled
        Status ``max_steps`` otherwise.
    nonfinite, exception
        Status categories.
    clf_growth
        Finite initial/final CLF with ``final_clf > factor * initial_clf``
        (``factor`` default 1.0, configurable).
    huge_dv
        Finite ``total_dv > huge_dv`` (default 10000 m/s).
    huge_tof
        Finite ``total_tof > huge_tof_h * 3600`` (default 500 h).
    near_singular
        Either body has ``i < i_min``, ``i > i_max`` (default 1/179 deg)
        or ``e < e_min`` (default 1e-3).
    final_rp_below_rp_min
        Finite ``final_rp < rp_min_m`` (default 6878e3 m).
    """
    n = table.n
    masks = {
        category: np.zeros(n, dtype=bool)
        for category in PROBLEM_CATEGORY_ORDER
    }
    if n == 0:
        return ProblemAnalysis(
            categories=[],
            masks=masks,
            problem_mask=np.zeros(0, dtype=bool),
            counts={category: 0 for category in PROBLEM_CATEGORY_ORDER},
        )

    status = table.status
    final_clf = table.numeric("final_clf")
    initial_clf = table.numeric("initial_lyapunov_value")
    total_dv = table.numeric("total_dv")
    total_tof = table.numeric("total_tof")
    final_rp = table.numeric("final_rp")

    max_steps = status == "max_steps"
    final_finite = np.isfinite(final_clf)
    masks["max_steps_near_tol"] = (
        max_steps & final_finite & (final_clf < near_tol)
    )
    masks["max_steps_stalled"] = max_steps & ~masks["max_steps_near_tol"]
    masks["nonfinite"] = status == "nonfinite"
    masks["exception"] = status == "exception"
    masks["clf_growth"] = (
        np.isfinite(initial_clf)
        & final_finite
        & (final_clf > clf_growth_factor * initial_clf)
    )
    masks["huge_dv"] = np.isfinite(total_dv) & (total_dv > huge_dv)
    masks["huge_tof"] = np.isfinite(total_tof) & (
        total_tof > huge_tof_h * 3600.0
    )

    ch_i = table.numeric("ch_i")
    tg_i = table.numeric("tg_i")
    ch_e = table.numeric("ch_e")
    tg_e = table.numeric("tg_e")
    i_min_rad = np.radians(near_singular_i_min_deg)
    i_max_rad = np.radians(near_singular_i_max_deg)
    near_singular = np.zeros(n, dtype=bool)
    for inc, ecc in ((ch_i, ch_e), (tg_i, tg_e)):
        finite = np.isfinite(inc) & np.isfinite(ecc)
        near = (inc < i_min_rad) | (inc > i_max_rad) | (ecc < near_singular_e_min)
        near_singular |= finite & near
    masks["near_singular"] = near_singular
    masks["final_rp_below_rp_min"] = np.isfinite(final_rp) & (
        final_rp < rp_min_m
    )

    categories: list[list[str]] = []
    for row_index in range(n):
        row_categories = [
            category
            for category in PROBLEM_CATEGORY_ORDER
            if masks[category][row_index]
        ]
        categories.append(row_categories)
    problem_mask = np.asarray(
        [bool(row_categories) for row_categories in categories], dtype=bool
    )
    counts = {
        category: int(np.sum(masks[category]))
        for category in PROBLEM_CATEGORY_ORDER
    }
    return ProblemAnalysis(
        categories=categories,
        masks=masks,
        problem_mask=problem_mask,
        counts=counts,
    )


def _finite_stats(values: np.ndarray) -> dict[str, float]:
    """Return median/mean/quantile statistics ignoring non-finite values."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {key: math.nan for key in STAT_KEYS}
    return {
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "q25": float(np.percentile(arr, 25)),
        "q75": float(np.percentile(arr, 75)),
        "p95": float(np.percentile(arr, 95)),
    }


def _law_order(laws: Sequence[str]) -> list[str]:
    """Order laws canonically (iccm, iqlaw, impilgen, then alphabetical)."""
    present = sorted({str(law).strip().lower() for law in laws})
    ordered = [law for law in LAW_NAMES if law in present]
    ordered.extend(law for law in present if law not in LAW_NAMES)
    return ordered


def summarize_wide(
    table: WideTable,
    analysis: ProblemAnalysis,
) -> list[dict[str, Any]]:
    """Compute per-law summary counts and conditional statistics."""
    rows: list[dict[str, Any]] = []
    laws = _law_order(table.law)
    for law_key in laws:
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

        conv_mask = law_mask & (table.status == "converged")
        dv_stats = _finite_stats(table.numeric("total_dv")[conv_mask])
        tof_stats = _finite_stats(
            table.numeric("total_tof")[conv_mask] / 3600.0
        )
        step_stats = _finite_stats(table.numeric("num_steps")[conv_mask])

        row: dict[str, Any] = {
            "law": law_key,
            "n_total": n_total,
            "n_converged": status_counts["converged"],
            "n_max_steps": status_counts["max_steps"],
            "n_nonfinite": status_counts["nonfinite"],
            "n_exception": status_counts["exception"],
            "n_other_status": n_other,
            "success_rate": success_rate,
        }
        for category in SUMMARY_CATEGORY_ORDER:
            row[f"n_{category}"] = int(
                np.sum(analysis.masks[category] & law_mask)
            )
        row["n_flagged"] = int(np.sum(analysis.problem_mask & law_mask))
        for key in STAT_KEYS:
            row[f"conv_total_dv_{key}_ms"] = dv_stats[key]
        for key in STAT_KEYS:
            row[f"conv_total_tof_{key}_h"] = tof_stats[key]
        for key in STAT_KEYS:
            row[f"conv_num_steps_{key}"] = step_stats[key]
        rows.append(row)
    return rows


def write_summary_csv(rows: list[dict[str, Any]], path: str | Path) -> Path:
    """Write per-law summary rows to ``summary.csv``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(SUMMARY_COLUMNS)
        for row in rows:
            writer.writerow([row.get(column, math.nan) for column in SUMMARY_COLUMNS])
    return path


def format_summary_text(
    rows: list[dict[str, Any]],
    table: WideTable,
    analysis: ProblemAnalysis,
    *,
    thresholds: dict[str, float],
) -> str:
    """Format a concise human-readable wide postprocess summary."""
    lines = [
        "Wide Monte Carlo postprocess summary",
        f"Runs: {table.n}   flagged problem rows: {analysis.n_problem}",
        "Thresholds: "
        + ", ".join(f"{key}={value:g}" for key, value in thresholds.items()),
        "",
    ]
    if not rows:
        lines.append("No wide rows found.")
        return "\n".join(lines) + "\n"

    for row in rows:
        lines.append(
            f"Law {row['law']}: N={row['n_total']} "
            f"success_rate={row['success_rate']:.4f} "
            f"(converged={row['n_converged']}, max_steps={row['n_max_steps']}, "
            f"nonfinite={row['n_nonfinite']}, exception={row['n_exception']}, "
            f"other={row['n_other_status']})"
        )
        category_text = ", ".join(
            f"{category}={row[f'n_{category}']}"
            for category in PROBLEM_CATEGORY_ORDER
        )
        lines.append(
            f"  problem flags (n_flagged={row['n_flagged']}): {category_text}"
        )
        lines.append(
            "  conditional converged total_dv [m/s]: "
            f"median={row['conv_total_dv_median_ms']:.3f}, "
            f"mean={row['conv_total_dv_mean_ms']:.3f}, "
            f"q25={row['conv_total_dv_q25_ms']:.3f}, "
            f"q75={row['conv_total_dv_q75_ms']:.3f}, "
            f"p95={row['conv_total_dv_p95_ms']:.3f}"
        )
        lines.append(
            "  conditional converged total_tof [h]: "
            f"median={row['conv_total_tof_median_h']:.3f}, "
            f"mean={row['conv_total_tof_mean_h']:.3f}, "
            f"q25={row['conv_total_tof_q25_h']:.3f}, "
            f"q75={row['conv_total_tof_q75_h']:.3f}, "
            f"p95={row['conv_total_tof_p95_h']:.3f}"
        )
        lines.append(
            "  conditional converged num_steps: "
            f"median={row['conv_num_steps_median']:.3f}, "
            f"mean={row['conv_num_steps_mean']:.3f}, "
            f"q25={row['conv_num_steps_q25']:.3f}, "
            f"q75={row['conv_num_steps_q75']:.3f}, "
            f"p95={row['conv_num_steps_p95']:.3f}"
        )
        lines.append("")

    lines.append("Comparison across laws:")
    ranked_success = sorted(
        rows,
        key=lambda row: (
            -(row["success_rate"])
            if math.isfinite(row["success_rate"])
            else math.inf
        ),
    )
    lines.append(
        "  success rate ranking: "
        + ", ".join(
            f"{row['law']}={row['success_rate']:.4f}" for row in ranked_success
        )
    )
    ranked_dv = sorted(
        [row for row in rows if math.isfinite(row["conv_total_dv_median_ms"])],
        key=lambda row: row["conv_total_dv_median_ms"],
    )
    if ranked_dv:
        lines.append(
            "  median conditional total_dv ranking: "
            + ", ".join(
                f"{row['law']}={row['conv_total_dv_median_ms']:.2f} m/s"
                for row in ranked_dv
            )
        )
    else:
        lines.append("  median conditional total_dv ranking: n/a")
    return "\n".join(lines) + "\n"


def _format_wide_cell(column: str, value: Any) -> str:
    """Format a wide table cell for writing ``problem_cases.csv``."""
    if column in WIDE_STRING_COLUMNS:
        return str(value)
    numeric = float(value)
    if not math.isfinite(numeric):
        return "nan"
    if column in WIDE_INT_COLUMNS and numeric.is_integer():
        return str(int(numeric))
    return repr(numeric)


def write_problem_cases_csv(
    table: WideTable,
    analysis: ProblemAnalysis,
    path: str | Path,
) -> Path:
    """Write all flagged wide rows with their category list."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = [*table.columns, "categories"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for row_index in np.flatnonzero(analysis.problem_mask):
            row = [
                _format_wide_cell(column, table.arrays[column][row_index])
                for column in table.columns
            ]
            row.append(";".join(analysis.categories[row_index]))
            writer.writerow(row)
    return path


# ---------------------------------------------------------------------------
# Wide-mode aggregate plots
# ---------------------------------------------------------------------------


def _save_fig(fig: Any, path: Path) -> Path:
    """Save a figure as PDF (300 dpi, tight) and close it headlessly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def _placeholder(ax: Any, text: str = "No finite data") -> None:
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


_LAW_COLORS = {
    "iccm": "tab:blue",
    "iqlaw": "tab:orange",
    "impilgen": "tab:green",
}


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


def _conditional_values(
    table: WideTable,
    law_key: str,
    column: str,
    *,
    scale: float = 1.0,
) -> np.ndarray:
    """Return finite values of ``column`` for converged rows of a law."""
    mask = (table.law == law_key) & (table.status == "converged")
    values = table.numeric(column)[mask] * scale
    return values[np.isfinite(values)]


def _plot_sampling_distributions(features: dict[str, np.ndarray], path: Path) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=FIG_LARGE)
    flat = axes.ravel()
    overlay_panels = [
        ("a (km)", "a_ch_km", "a_tg_km"),
        ("e", "e_ch", "e_tg"),
        (r"$i$ (deg)", "i_ch_deg", "i_tg_deg"),
    ]
    for ax, (label, ch_key, tg_key) in zip(flat[:3], overlay_panels, strict=True):
        ch = features[ch_key]
        tg = features[tg_key]
        ch = ch[np.isfinite(ch)]
        tg = tg[np.isfinite(tg)]
        if ch.size:
            ax.hist(
                ch,
                bins=30,
                histtype="step",
                color="black",
                linestyle="-",
                label="Chaser",
            )
        if tg.size:
            ax.hist(
                tg,
                bins=30,
                histtype="step",
                color="tab:red",
                linestyle="--",
                label="Target",
            )
        ax.set_xlabel(label)
        ax.set_ylabel("Count")
        if ch.size or tg.size:
            ax.legend(fontsize=7)
        else:
            _placeholder(ax)
    angle_panels = [
        (r"$\Omega$ (deg)", "raan_ch_deg"),
        (r"$\omega$ (deg)", "argp_ch_deg"),
        (r"$\nu$ (deg)", "nu_ch_deg"),
    ]
    for ax, (label, key) in zip(flat[3:], angle_panels, strict=True):
        values = features[key]
        values = values[np.isfinite(values)]
        if values.size:
            ax.hist(values, bins=30, histtype="step", color="tab:blue")
        else:
            _placeholder(ax)
        ax.set_xlabel(label)
        ax.set_ylabel("Count")
    fig.suptitle("Wide case sampling distributions")
    return _save_fig(fig, path)


def _plot_offset_histograms(features: dict[str, np.ndarray], path: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=FIG_LARGE)
    panels = [
        (r"$\Delta a$ (km)", "delta_a_km", "tab:blue"),
        (r"$\Delta i$ (deg)", "delta_i_deg", "tab:orange"),
        (r"$\Delta\Omega$ (deg)", "delta_raan_deg", "tab:green"),
        (r"$\Delta\omega$ (deg)", "delta_argp_deg", "tab:red"),
    ]
    for ax, (label, key, color) in zip(axes.ravel(), panels, strict=True):
        values = features[key]
        values = values[np.isfinite(values)]
        if values.size:
            ax.hist(values, bins=30, histtype="step", color=color)
        else:
            _placeholder(ax)
        ax.set_xlabel(label)
        ax.set_ylabel("Count")
    fig.suptitle("Chaser-minus-target spawn offsets")
    return _save_fig(fig, path)


def _plot_success_rates(
    summary_rows: list[dict[str, Any]],
    path: Path,
) -> Path:
    fig, ax = plt.subplots(figsize=FIG_SMALL)
    if not summary_rows:
        _placeholder(ax, "No wide rows")
    else:
        laws = [row["law"] for row in summary_rows]
        rates = [
            row["success_rate"] if math.isfinite(row["success_rate"]) else 0.0
            for row in summary_rows
        ]
        counts = [row["n_total"] for row in summary_rows]
        x = np.arange(len(laws))
        colors = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]
        ax.bar(x, rates, color=colors[: len(laws)])
        for xi, rate, count in zip(x, rates, counts, strict=True):
            ax.text(
                xi,
                min(rate + 0.02, 1.06),
                f"{rate * 100:.2f}%\nN={count}",
                ha="center",
                va="bottom",
                fontsize=6,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(laws)
        ax.set_ylim(0.0, 1.18)
        ax.set_ylabel("Success rate (converged / all)")
    ax.set_xlabel("Guidance law")
    ax.set_title("Wide campaign success rate")
    return _save_fig(fig, path)


def _plot_ecdf(ax: Any, values: np.ndarray, label: str) -> None:
    if values.size == 0:
        return
    ordered = np.sort(values)
    y = np.arange(1, ordered.size + 1) / ordered.size
    ax.step(ordered, y, where="post", label=label, linewidth=1.4)


def _plot_dv_tof_ecdf(
    table: WideTable,
    laws: list[str],
    path: Path,
    *,
    percentiles: tuple[float, float] = DEFAULT_PLOT_PERCENTILES,
) -> Path:
    lower_pct, upper_pct = validate_percentiles(percentiles)
    fig, axes = plt.subplots(1, 2, figsize=FIG_LARGE)
    panels = [
        (
            "total_dv",
            1.0,
            r"Total $\Delta v$ (m/s)",
            r"Conditional $\Delta v$ ECDF",
            False,
        ),
        (
            "total_tof",
            1.0 / 3600.0,
            "Total time of flight (h)",
            "Conditional ToF ECDF",
            True,
        ),
    ]
    for ax, (column, scale, label, title, log_x) in zip(
        axes, panels, strict=True
    ):
        parts: list[np.ndarray] = []
        for law_key in laws:
            values = _conditional_values(table, law_key, column, scale=scale)
            if log_x:
                values = values[values > 0.0]
            parts.append(values)
            _plot_ecdf(ax, values, f"{law_key} (N={values.size})")
        all_values = np.concatenate(parts) if parts else np.empty(0)
        ax.set_xlabel(label)
        ax.set_ylabel("Empirical CDF")
        ax.set_title(title)
        if ax.lines:
            limits = robust_limits(
                all_values,
                lower_pct=lower_pct,
                upper_pct=upper_pct,
                log=log_x,
                include_zero=not log_x,
            )
            if log_x:
                ax.set_xscale("log")
            if limits.n_finite:
                ax.set_xlim(limits.lower, limits.upper)
                _add_note(
                    ax,
                    limits.annotation("x"),
                    x=0.02,
                    y=0.97,
                    ha="left",
                    va="top",
                )
            ax.legend(fontsize=7, loc="lower right")
        else:
            _placeholder(ax, "No converged runs")
    fig.suptitle("Converged-only distributions by law")
    return _save_fig(fig, path)


def _plot_dv_tof_distributions(
    table: WideTable,
    laws: list[str],
    path: Path,
    *,
    percentiles: tuple[float, float] = DEFAULT_PLOT_PERCENTILES,
) -> Path:
    lower_pct, upper_pct = validate_percentiles(percentiles)
    fig, axes = plt.subplots(2, 2, figsize=FIG_LARGE)
    metrics = [
        ("total_dv", 1.0, r"Total $\Delta v$ (m/s)", False),
        ("total_tof", 1.0 / 3600.0, "Total ToF (h)", True),
    ]
    for col, (column, scale, label, use_log) in enumerate(metrics):
        hist_ax = axes[0, col]
        box_ax = axes[1, col]
        box_data: list[np.ndarray] = []
        box_labels: list[str] = []
        series: list[tuple[str, np.ndarray]] = []
        parts: list[np.ndarray] = []
        for law_key in laws:
            values = _conditional_values(
                table, law_key, column, scale=scale
            )
            if values.size == 0:
                continue
            series.append((law_key, values))
            parts.append(values)
        all_values = np.concatenate(parts) if parts else np.empty(0)
        limits = robust_limits(
            all_values,
            lower_pct=lower_pct,
            upper_pct=upper_pct,
            log=use_log,
            include_zero=not use_log,
        )
        for law_key, values in series:
            color = _LAW_COLORS.get(law_key, "black")
            if use_log and limits.n_finite:
                bins: Any = np.geomspace(limits.lower, limits.upper, 26)
                hist_ax.hist(
                    values,
                    bins=bins,
                    histtype="step",
                    color=color,
                    label=f"{law_key} (N={values.size})",
                )
            elif limits.n_finite:
                hist_ax.hist(
                    values,
                    bins=24,
                    range=(limits.lower, limits.upper),
                    histtype="step",
                    color=color,
                    label=f"{law_key} (N={values.size})",
                )
            else:
                hist_ax.hist(
                    values,
                    bins=24,
                    histtype="step",
                    color=color,
                    label=f"{law_key} (N={values.size})",
                )
            box_data.append(values)
            box_labels.append(f"{law_key}\nN={values.size}")
        hist_ax.set_xlabel(label)
        hist_ax.set_ylabel("Count")
        if use_log and limits.n_finite:
            hist_ax.set_xscale("log")
        if limits.n_finite:
            hist_ax.set_xlim(limits.lower, limits.upper)
        if hist_ax.lines or len(hist_ax.patches) > 0:
            hist_ax.legend(fontsize=7)
            _add_note(hist_ax, limits.annotation("x"), y=0.97, va="top")
        else:
            _placeholder(hist_ax, "No converged runs")
        box_ax.set_ylabel(label)
        if box_data:
            box_ax.boxplot(box_data, showfliers=False)
            box_ax.set_xticks(range(1, len(box_data) + 1))
            box_ax.set_xticklabels(box_labels, fontsize=7)
            if use_log and limits.n_finite:
                box_ax.set_yscale("log")
            if limits.n_finite:
                box_ax.set_ylim(limits.lower, limits.upper)
                _add_note(
                    box_ax,
                    limits.annotation("y") + "; fliers hidden",
                    y=0.97,
                    va="top",
                )
        else:
            _placeholder(box_ax, "No converged runs")
        hist_ax.set_title(f"Histogram: {label}")
        box_ax.set_title(f"Box: {label}")
    fig.suptitle("Conditional distributions by law (converged runs)")
    return _save_fig(fig, path)


def _plot_failure_rate(
    ax: Any,
    x: np.ndarray,
    fail: np.ndarray,
    xlabel: str,
    *,
    law_masks: dict[str, np.ndarray],
    laws: list[str],
    log_x: bool = False,
) -> None:
    """Plot per-law binned failure-rate curves vs a feature."""
    x_arr = np.asarray(x, dtype=float)
    fail_arr = np.asarray(fail, dtype=bool)
    finite = np.isfinite(x_arr)
    if log_x:
        finite &= x_arr > 0.0
    x_finite = x_arr[finite]
    if x_finite.size == 0:
        _placeholder(ax)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Failure rate")
        return
    if log_x:
        edges = np.unique(
            np.exp(np.quantile(np.log(x_finite), np.linspace(0.0, 1.0, 11)))
        )
    else:
        edges = np.unique(
            np.quantile(x_finite, np.linspace(0.0, 1.0, 11))
        )
    max_rate = 0.0
    for law_key in laws:
        mask = finite & law_masks.get(
            law_key, np.zeros(fail_arr.shape, dtype=bool)
        )
        if not np.any(mask):
            continue
        x_law = x_arr[mask]
        fail_law = fail_arr[mask]
        if edges.size < 2 or np.allclose(x_law, x_law[0]):
            centers = np.asarray([float(np.median(x_law))])
            rates = np.asarray([float(np.mean(fail_law))])
        else:
            bin_index = np.clip(
                np.searchsorted(edges, x_law, side="right") - 1,
                0,
                edges.size - 2,
            )
            centers_list: list[float] = []
            rates_list: list[float] = []
            for index in range(edges.size - 1):
                selected = bin_index == index
                if np.any(selected):
                    centers_list.append(float(np.median(x_law[selected])))
                    rates_list.append(float(np.mean(fail_law[selected])))
            centers = np.asarray(centers_list)
            rates = np.asarray(rates_list)
        if rates.size == 0:
            continue
        max_rate = max(max_rate, float(np.max(rates)))
        ax.plot(
            centers,
            rates,
            marker="o",
            markersize=3,
            linewidth=1.0,
            color=_LAW_COLORS.get(law_key, "black"),
            label=law_key,
        )
    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Failure rate")
    y_top = max(0.05, min(1.0, max_rate * 1.2)) if max_rate > 0.0 else 0.05
    ax.set_ylim(0.0, y_top)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))


def _plot_failure_vs_features(
    table: WideTable,
    features: dict[str, np.ndarray],
    path_elements: Path,
    path_offsets: Path,
) -> tuple[Path, Path]:
    fail = table.status != "converged"
    laws = _law_order(table.law)
    law_masks = {
        law_key: table.law == law_key for law_key in laws
    }
    fig_elem, axes_elem = plt.subplots(2, 2, figsize=FIG_LARGE)
    element_panels = [
        ("a (km)", "a_ch_km"),
        ("e", "e_ch"),
        (r"$i$ (deg)", "i_ch_deg"),
        (r"$\Delta a$ (km)", "delta_a_km"),
    ]
    for ax, (label, key) in zip(axes_elem.ravel(), element_panels, strict=True):
        _plot_failure_rate(
            ax, features[key], fail, label, law_masks=law_masks, laws=laws
        )
    axes_elem[0, 0].legend(fontsize=6, loc="best")
    fig_elem.suptitle("Failure rate (status != converged) vs element features")
    _save_fig(fig_elem, path_elements)

    fig_off, axes_off = plt.subplots(2, 2, figsize=FIG_LARGE)
    offset_panels = [
        (r"$\Delta i$ (deg)", "delta_i_deg", False),
        (r"$\Delta\Omega$ (deg)", "delta_raan_deg", False),
        (r"$\Delta\omega$ (deg)", "delta_argp_deg", False),
        ("Initial CLF", "initial_clf", True),
    ]
    for ax, (label, key, log_x) in zip(
        axes_off.ravel(), offset_panels, strict=True
    ):
        _plot_failure_rate(
            ax,
            features[key],
            fail,
            label,
            law_masks=law_masks,
            laws=laws,
            log_x=log_x,
        )
    axes_off[0, 0].legend(fontsize=6, loc="best")
    fig_off.suptitle("Failure rate (status != converged) vs spawn offsets / CLF")
    _save_fig(fig_off, path_offsets)
    return path_elements, path_offsets


def _plot_failure_scatter(
    table: WideTable,
    features: dict[str, np.ndarray],
    path: Path,
) -> Path:
    fail = table.status != "converged"
    fig, axes = plt.subplots(1, 2, figsize=FIG_LARGE)

    x_left = features["delta_i_deg"]
    y_left = features["delta_raan_deg"]
    valid_left = np.isfinite(x_left) & np.isfinite(y_left)
    if np.any(valid_left):
        axes[0].scatter(
            x_left[valid_left & ~fail],
            y_left[valid_left & ~fail],
            s=8,
            color="0.7",
            alpha=0.5,
            label="converged",
        )
        axes[0].scatter(
            x_left[valid_left & fail],
            y_left[valid_left & fail],
            s=14,
            color="tab:red",
            alpha=0.8,
            label="failure",
        )
        axes[0].legend(
            fontsize=7,
            loc="upper right",
            frameon=True,
            facecolor="white",
            framealpha=0.85,
            edgecolor="none",
        )
    else:
        _placeholder(axes[0])
    axes[0].set_xlabel(r"$\Delta i$ (deg)")
    axes[0].set_ylabel(r"$\Delta\Omega$ (deg)")
    axes[0].set_title("Spawn offsets colored by status")

    x_right = features["a_ch_km"]
    y_right = features["e_ch"]
    valid_right = np.isfinite(x_right) & np.isfinite(y_right)
    if np.any(valid_right):
        hb = axes[1].hexbin(
            x_right[valid_right],
            y_right[valid_right],
            C=fail[valid_right].astype(float),
            gridsize=30,
            cmap="Reds",
            reduce_C_function=np.mean,
            mincnt=1,
        )
        fig.colorbar(hb, ax=axes[1], label="Failure fraction")
    else:
        _placeholder(axes[1])
    axes[1].set_xlabel("a (km)")
    axes[1].set_ylabel("e")
    axes[1].set_title("Failure fraction hexbin")
    return _save_fig(fig, path)


def _plot_initial_clf_vs_dv(
    table: WideTable,
    laws: list[str],
    path: Path,
    *,
    percentiles: tuple[float, float] = DEFAULT_PLOT_PERCENTILES,
) -> Path:
    lower_pct, upper_pct = validate_percentiles(percentiles)
    path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(path) as pdf:
        pages = laws if laws else [None]
        for law_key in pages:
            fig, ax = plt.subplots(figsize=FIG_SMALL)
            if law_key is None:
                _placeholder(ax, "No wide rows")
                ax.set_title("Initial CLF vs total delta-v")
            else:
                mask = (table.law == law_key) & np.isfinite(
                    table.numeric("initial_lyapunov_value")
                ) & np.isfinite(table.numeric("total_dv"))
                x = table.numeric("initial_lyapunov_value")[mask]
                y = table.numeric("total_dv")[mask]
                if x.size:
                    x_limits = robust_limits(
                        x,
                        lower_pct=lower_pct,
                        upper_pct=upper_pct,
                        log=True,
                    )
                    y_limits = robust_limits(
                        y,
                        lower_pct=lower_pct,
                        upper_pct=upper_pct,
                        include_zero=True,
                    )
                    inside = (
                        (x > 0.0)
                        & (x >= x_limits.lower)
                        & (x <= x_limits.upper)
                        & (y >= y_limits.lower)
                        & (y <= y_limits.upper)
                    )
                    if (
                        np.any(inside)
                        and x_limits.n_finite
                        and y_limits.n_finite
                    ):
                        hb = ax.hexbin(
                            x[inside],
                            y[inside],
                            gridsize=40,
                            cmap="Blues",
                            bins="log",
                            mincnt=1,
                            xscale="log",
                        )
                        fig.colorbar(hb, ax=ax, label="Counts")
                        ax.set_xscale("log")
                        ax.set_xlim(x_limits.lower, x_limits.upper)
                        ax.set_ylim(y_limits.lower, y_limits.upper)
                        _add_note(
                            ax,
                            f"{x_limits.annotation('x')}\n"
                            f"{y_limits.annotation('y')}",
                            x=0.98,
                            y=0.03,
                        )
                    else:
                        _placeholder(ax, "No plottable rows")
                else:
                    _placeholder(ax, "No finite rows")
                ax.set_xlabel("Initial Nondimensional CLF Value")
                ax.set_ylabel(r"Total $\Delta v$ (m/s)")
                ax.set_title(
                    f"{law_key}: initial CLF vs " + r"$\Delta v$" + f" (N={x.size})"
                )
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
    return path


def _plot_est_dv_vs_actual(
    table: WideTable,
    laws: list[str],
    path: Path,
    *,
    percentiles: tuple[float, float] = DEFAULT_PLOT_PERCENTILES,
) -> Path:
    lower_pct, upper_pct = validate_percentiles(percentiles)
    relevant = [law_key for law_key in ("iccm", "iqlaw") if law_key in laws]
    path.parent.mkdir(parents=True, exist_ok=True)
    ch_columns = STATE_COLUMNS[:6]
    tg_columns = STATE_COLUMNS[6:12]
    with PdfPages(path) as pdf:
        if not relevant:
            fig, ax = plt.subplots(figsize=FIG_SMALL)
            _placeholder(ax, "No ICCM/IQLaw rows")
            ax.set_title(r"est_dv_go vs actual $\Delta v$")
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
            return path
        for law_key in relevant:
            mask = (table.law == law_key) & np.isfinite(table.numeric("total_dv"))
            for column in (*ch_columns, *tg_columns):
                mask &= np.isfinite(table.numeric(column))
            indices = np.flatnonzero(mask)
            fig, axes = plt.subplots(1, 2, figsize=FIG_LARGE)
            ax_scatter, ax_ratio = axes
            if indices.size:
                ch = np.column_stack(
                    [table.numeric(col)[indices] for col in ch_columns]
                )
                tg = np.column_stack(
                    [table.numeric(col)[indices] for col in tg_columns]
                )
                dv_actual = table.numeric("total_dv")[indices]
                dv_est = estimate_dv_ms(ch, tg)
                valid = np.isfinite(dv_est) & np.isfinite(dv_actual)
                x = dv_actual[valid]
                y = dv_est[valid]
                if x.size:
                    combined = np.concatenate([x, y])
                    limits = robust_limits(
                        combined,
                        lower_pct=lower_pct,
                        upper_pct=upper_pct,
                        include_zero=True,
                    )
                    inside = (
                        (x >= limits.lower)
                        & (x <= limits.upper)
                        & (y >= limits.lower)
                        & (y <= limits.upper)
                    )
                    if np.any(inside) and limits.n_finite:
                        hb = ax_scatter.hexbin(
                            x[inside],
                            y[inside],
                            gridsize=40,
                            cmap="Blues",
                            bins="log",
                            mincnt=1,
                            extent=(
                                limits.lower,
                                limits.upper,
                                limits.lower,
                                limits.upper,
                            ),
                        )
                        fig.colorbar(hb, ax=ax_scatter, label="Counts")
                        ax_scatter.plot(
                            [limits.lower, limits.upper],
                            [limits.lower, limits.upper],
                            color="tab:green",
                            linewidth=0.9,
                            label=r"Ideal $\hat{v}=v$",
                        )
                        positive = (x > 0.0) & (y > 0.0)
                        ratio = y[positive] / x[positive]
                        if ratio.size:
                            mean_ratio = float(np.mean(ratio))
                            median_ratio = float(np.median(ratio))
                            gsd = float(np.exp(np.std(np.log(ratio))))
                            geo_mean = float(
                                np.exp(np.mean(np.log(ratio)))
                            )
                            ax_scatter.text(
                                0.03,
                                0.97,
                                f"N={x.size}\nmean={mean_ratio:.2f}\n"
                                f"median={median_ratio:.2f}\nGSD={gsd:.2f}",
                                transform=ax_scatter.transAxes,
                                va="top",
                                fontsize=7,
                            )
                            if math.isfinite(geo_mean) and gsd > 0.0:
                                line_x = np.linspace(
                                    0.0, limits.upper, 100
                                )
                                ax_scatter.fill_between(
                                    line_x,
                                    line_x * geo_mean / gsd,
                                    line_x * geo_mean * gsd,
                                    color="tab:red",
                                    alpha=0.18,
                                    label=(
                                        rf"$\pm1\sigma_{{\ln}}$"
                                        rf" (GSD={gsd:.2f})"
                                    ),
                                )
                        ax_scatter.set_xlim(limits.lower, limits.upper)
                        ax_scatter.set_ylim(limits.lower, limits.upper)
                        ax_scatter.legend(
                            fontsize=6.0,
                            loc="lower right",
                            frameon=True,
                            facecolor="white",
                            framealpha=0.85,
                            edgecolor="none",
                            handlelength=1.2,
                            handletextpad=0.4,
                        )
                        clipped = int(x.size - np.sum(inside))
                        _add_note(
                            ax_scatter,
                            f"p{lower_pct:g}-p{upper_pct:g} axes\n"
                            f"{clipped} pts outside view",
                            x=0.03,
                            y=0.03,
                            ha="left",
                        )
                    else:
                        _placeholder(ax_scatter, "No plottable estimates")
                    positive = (x > 0.0) & (y > 0.0)
                    ratio = y[positive] / x[positive]
                    if ratio.size:
                        log_ratio = np.log(ratio)
                        log_limits = robust_limits(
                            log_ratio,
                            lower_pct=lower_pct,
                            upper_pct=upper_pct,
                        )
                        bins = 40
                        if log_limits.n_finite and log_limits.upper > log_limits.lower:
                            ax_ratio.hist(
                                log_ratio,
                                bins=bins,
                                range=(log_limits.lower, log_limits.upper),
                                color="tab:blue",
                                alpha=0.35,
                                edgecolor="black",
                                linewidth=0.4,
                            )
                            inside_lr = (
                                (log_ratio >= log_limits.lower)
                                & (log_ratio <= log_limits.upper)
                            )
                            mu = float(np.mean(log_ratio))
                            sigma = float(np.std(log_ratio))
                            if sigma > 0.0 and np.any(inside_lr):
                                grid = np.linspace(
                                    log_limits.lower,
                                    log_limits.upper,
                                    200,
                                )
                                bin_width = (
                                    log_limits.upper - log_limits.lower
                                ) / bins
                                pdf_vals = (
                                    np.exp(-0.5 * ((grid - mu) / sigma) ** 2)
                                    / (sigma * math.sqrt(2.0 * math.pi))
                                    * int(np.sum(inside_lr))
                                    * bin_width
                                )
                                ax_ratio.plot(
                                    grid,
                                    pdf_vals,
                                    color="tab:red",
                                    linewidth=1.0,
                                    label="Normal fit (scaled)",
                                )
                            ax_ratio.axvline(
                                mu,
                                color="tab:orange",
                                linestyle="--",
                                linewidth=0.9,
                                label=rf"$\mu_{{\ln}}={mu:.2f}$",
                            )
                            ax_ratio.set_xlim(
                                log_limits.lower, log_limits.upper
                            )
                            _add_note(
                                ax_ratio,
                                log_limits.annotation("x"),
                                x=0.98,
                                y=0.03,
                            )
                            ax_ratio.legend(fontsize=7, loc="upper right")
                        else:
                            _placeholder(ax_ratio, "No finite ratios")
                    else:
                        _placeholder(ax_ratio, "No positive ratios")
                    ax_ratio.set_xlabel(
                        r"$\ln(\Delta\hat v / \Delta v)$"
                    )
                    ax_ratio.set_ylabel("Frequency")
                    ax_ratio.set_title(
                        f"{law_key}: log ratio distribution (N={ratio.size})"
                    )
                else:
                    _placeholder(ax_scatter, "No finite estimates")
                    _placeholder(ax_ratio, "No finite estimates")
                    ax_ratio.set_xlabel(
                        r"$\ln(\Delta\hat v / \Delta v)$"
                    )
                    ax_ratio.set_ylabel("Frequency")
                ax_scatter.set_xlabel(r"Actual $\Delta v$ (m/s)")
                ax_scatter.set_ylabel(r"Q-law estimated $\Delta v$ (m/s)")
                ax_scatter.set_title(
                    f"{law_key}: est_dv_go vs actual (N={x.size})"
                )
            else:
                _placeholder(ax_scatter, "No finite rows")
                _placeholder(ax_ratio, "No finite rows")
                ax_scatter.set_xlabel(r"Actual $\Delta v$ (m/s)")
                ax_scatter.set_ylabel(r"Q-law estimated $\Delta v$ (m/s)")
                ax_scatter.set_title(f"{law_key}: est_dv_go vs actual (N=0)")
                ax_ratio.set_xlabel(r"$\ln(\Delta\hat v / \Delta v)$")
                ax_ratio.set_ylabel("Frequency")
                ax_ratio.set_title(f"{law_key}: log ratio distribution (N=0)")
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
    return path


def generate_wide_plots(
    table: WideTable,
    analysis: ProblemAnalysis,
    summary_rows: list[dict[str, Any]],
    output_dir: str | Path,
    *,
    plot_percentiles: tuple[float, float] = DEFAULT_PLOT_PERCENTILES,
) -> list[Path]:
    """Generate all wide-mode aggregate PDFs into ``output_dir``.

    Axis bounds for metric plots use robust percentiles configured by
    ``plot_percentiles`` (default 0.5-99.5); clipped counts are annotated on
    the figures without altering any summary or CSV statistics.
    """
    lower_pct, upper_pct = validate_percentiles(plot_percentiles)
    percentiles = (lower_pct, upper_pct)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    apply_style()
    features = compute_case_features(table)
    laws = _law_order(table.law)

    paths: list[Path] = []
    paths.append(
        _plot_sampling_distributions(
            features, output_dir / "sampling_distributions.pdf"
        )
    )
    paths.append(
        _plot_offset_histograms(features, output_dir / "offset_histograms.pdf")
    )
    paths.append(
        _plot_success_rates(summary_rows, output_dir / "success_rates.pdf")
    )
    paths.append(
        _plot_dv_tof_ecdf(
            table,
            laws,
            output_dir / "dv_tof_ecdf.pdf",
            percentiles=percentiles,
        )
    )
    paths.append(
        _plot_dv_tof_distributions(
            table,
            laws,
            output_dir / "dv_tof_distributions.pdf",
            percentiles=percentiles,
        )
    )
    elem_path, off_path = _plot_failure_vs_features(
        table,
        features,
        output_dir / "failure_vs_elements.pdf",
        output_dir / "failure_vs_offsets.pdf",
    )
    paths.extend([elem_path, off_path])
    paths.append(
        _plot_failure_scatter(
            table, features, output_dir / "failure_scatter.pdf"
        )
    )
    paths.append(
        _plot_initial_clf_vs_dv(
            table,
            laws,
            output_dir / "initial_clf_vs_dv.pdf",
            percentiles=percentiles,
        )
    )
    paths.append(
        _plot_est_dv_vs_actual(
            table,
            laws,
            output_dir / "est_dv_vs_actual.pdf",
            percentiles=percentiles,
        )
    )
    return paths


# ---------------------------------------------------------------------------
# Representative problem-case detailed figures
# ---------------------------------------------------------------------------


def _clf_times(impulses: Any, clf_values: np.ndarray) -> np.ndarray | None:
    """Return times matching CLF history length, or None if unavailable."""
    impulse_times = np.asarray(impulses.impulse_times, dtype=float)
    if clf_values.size == impulse_times.size + 1:
        return np.concatenate([[0.0], impulse_times])
    return None


def plot_problem_case_details(
    simulation: CaseSimulation,
    kep_ch: np.ndarray | Sequence[float],
    kep_tg: np.ndarray | Sequence[float],
    *,
    law: str,
    gamma: float,
    output_path: str | Path,
    conv_tol: float = 1e-6,
    n_samples: int = 300,
    case_id: int | None = None,
) -> Path:
    """
    Write a multi-page detailed PDF for one problem case.

    Pages: 2x3 MEE element grid vs target, CLF decay, relative MEE element
    error, impulse stem, and 3D trajectory. Uses standard ``FIG_SMALL`` /
    ``FIG_LARGE`` sizes and headless saving.
    """
    if simulation.impulses is None or simulation.clf_values is None:
        raise ValueError("simulation has no impulse/CLF history to plot")
    impulses = simulation.impulses
    clf_values = np.asarray(simulation.clf_values, dtype=float)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    apply_style()

    total_tof = float(impulses.total_tof) if len(impulses) else 0.0
    if total_tof > 0.0:
        times = np.linspace(0.0, total_tof, max(2, int(n_samples)))
    else:
        times = np.array([0.0], dtype=float)
    trajectory = impulses.to_trajectory(times)
    target_cart = np.asarray(
        keplerian_to_cartesian(
            jnp.asarray(kep_tg, dtype=float), MU_EARTH
        ),
        dtype=float,
    )
    target_trajectory = Trajectory(
        times=times,
        states=np.tile(target_cart, (times.size, 1)),
        state_type="cartesian",
    )
    label = f"{law}"
    if case_id is not None:
        label += f" case {case_id}"
    label += f" (gamma={gamma:g})"

    with PdfPages(output_path) as pdf:
        fig_elem = plot_elements(
            trajectory,
            state_type="mee",
            target=target_trajectory,
            title=f"{label}: MEE elements (chaser vs target)",
        )
        pdf.savefig(fig_elem, bbox_inches="tight")
        plt.close(fig_elem)

        fig_clf, ax_clf = plt.subplots(1, 1, figsize=FIG_SMALL)
        clf_times = _clf_times(impulses, clf_values)
        if clf_times is not None:
            plot_clf(
                clf_values,
                times=clf_times,
                conv_tol=conv_tol,
                ax=ax_clf,
                title=f"{label}: CLF decay",
            )
        else:
            plot_clf(
                clf_values,
                conv_tol=conv_tol,
                ax=ax_clf,
                title=f"{label}: CLF decay",
            )
        pdf.savefig(fig_clf, bbox_inches="tight")
        plt.close(fig_clf)

        ch_mee = trajectory.to_mee().states
        tg_mee = np.tile(
            np.asarray(keplerian_to_mee(jnp.asarray(kep_tg, dtype=float)), dtype=float),
            (times.size, 1),
        )
        rel_error = np.column_stack(
            [
                (ch_mee[:, 0] - tg_mee[:, 0]) / tg_mee[:, 0],
                ch_mee[:, 1:5] - tg_mee[:, 1:5],
            ]
        )
        fig_err, ax_err = plt.subplots(1, 1, figsize=FIG_SMALL)
        time_h = times / 3600.0
        for column, error_label in enumerate(
            ("da/a_t", "df", "dg", "dh", "dk")
        ):
            ax_err.semilogy(
                time_h,
                np.maximum(np.abs(rel_error[:, column]), 1e-16),
                label=error_label,
                linewidth=1.0,
            )
        ax_err.set_xlabel("Time (h)")
        ax_err.set_ylabel("Relative MEE error")
        ax_err.set_title(f"{label}: relative element error")
        ax_err.legend(fontsize=7)
        pdf.savefig(fig_err, bbox_inches="tight")
        plt.close(fig_err)

        fig_dv, ax_dv = plt.subplots(1, 1, figsize=FIG_SMALL)
        plot_impulse_stem(
            impulses,
            ax=ax_dv,
            title=f"{label}: impulses",
        )
        pdf.savefig(fig_dv, bbox_inches="tight")
        plt.close(fig_dv)

        fig_traj = plot_trajectory_3d(
            trajectory,
            target=target_trajectory,
            impulses=impulses if len(impulses) else None,
            title=f"{label}: 3D trajectory",
        )
        pdf.savefig(fig_traj, bbox_inches="tight")
        plt.close(fig_traj)
    return output_path


def generate_problem_case_figures(
    table: WideTable,
    analysis: ProblemAnalysis,
    output_dir: str | Path,
    *,
    max_cases: int = 12,
    max_steps: int = 50,
    conv_tol: float = 1e-6,
    n_samples: int = 300,
) -> list[Path]:
    """
    Re-run and plot up to ``max_cases`` representative problem rows.

    One representative row per law is seeded first (using the figure-priority
    categories) so all available laws are represented, then remaining rows are
    selected round-robin across figure-priority categories, with each row used
    at most once. Simulation or plotting errors are reported and skipped
    without failing postprocessing.
    """
    if max_cases <= 0 or table.n == 0 or not np.any(analysis.problem_mask):
        return []

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    priority = [
        *FIGURE_CATEGORY_PRIORITY,
        *[
            category
            for category in PROBLEM_CATEGORY_ORDER
            if category not in FIGURE_CATEGORY_PRIORITY
        ],
    ]
    laws = _law_order(table.law)
    row_laws = table.law
    buckets: dict[str, list[int]] = {
        category: [] for category in PROBLEM_CATEGORY_ORDER
    }
    law_buckets: dict[str, dict[str, list[int]]] = {
        law_key: {category: [] for category in PROBLEM_CATEGORY_ORDER}
        for law_key in laws
    }
    for index, row_categories in enumerate(analysis.categories):
        if not row_categories:
            continue
        law_key = str(row_laws[index]).strip().lower()
        for category in row_categories:
            buckets[category].append(index)
            if law_key in law_buckets:
                law_buckets[law_key][category].append(index)

    selected: list[tuple[int, str]] = []
    seen: set[int] = set()

    def take_one(bucket: list[int], category: str) -> bool:
        while bucket:
            index = bucket.pop(0)
            if index in seen:
                continue
            seen.add(index)
            selected.append((index, category))
            return True
        return False

    for law_key in laws:
        if len(selected) >= max_cases:
            break
        for category in priority:
            if take_one(law_buckets[law_key][category], category):
                break

    while len(selected) < max_cases:
        progressed = False
        for category in priority:
            if take_one(buckets[category], category):
                progressed = True
            if len(selected) >= max_cases:
                break
        if not progressed:
            break

    guidance_cache: dict[tuple[str, float], Any] = {}
    outputs: list[Path] = []
    ch_columns = STATE_COLUMNS[:6]
    tg_columns = STATE_COLUMNS[6:12]
    for index, category in selected:
        law_key = str(table.law[index]).strip().lower()
        if law_key not in LAW_NAMES:
            print(
                f"Skipping detailed figure for row {index}: unknown law {law_key!r}"
            )
            continue
        gamma_value = float(table.numeric("gamma")[index])
        if not math.isfinite(gamma_value):
            gamma_value = float(LAW_DEFAULTS[law_key])
        kep_ch = np.array(
            [table.numeric(column)[index] for column in ch_columns], dtype=float
        )
        kep_tg = np.array(
            [table.numeric(column)[index] for column in tg_columns], dtype=float
        )
        if not (np.all(np.isfinite(kep_ch)) and np.all(np.isfinite(kep_tg))):
            print(
                f"Skipping detailed figure for row {index}: non-finite states"
            )
            continue
        cache_key = (law_key, gamma_value)
        guidance = guidance_cache.get(cache_key)
        if guidance is None:
            guidance = build_guidance(law_key, gamma_value)
            guidance_cache[cache_key] = guidance
        case_id = round(float(table.numeric("case_id")[index]))
        try:
            simulation = run_case_detailed(
                guidance,
                kep_ch,
                kep_tg,
                conv_tol=conv_tol,
                max_steps=max_steps,
            )
            if simulation.impulses is None or simulation.clf_values is None:
                print(
                    f"Skipping detailed figure for {law_key} case {case_id} "
                    f"({category}): {simulation.result.status}"
                )
                continue
            output_path = (
                output_dir / f"problem_{law_key}_case{case_id}.pdf"
            )
            plot_problem_case_details(
                simulation,
                kep_ch,
                kep_tg,
                law=law_key,
                gamma=gamma_value,
                output_path=output_path,
                conv_tol=conv_tol,
                n_samples=n_samples,
                case_id=case_id,
            )
            outputs.append(output_path)
        except Exception as exc:  # noqa: BLE001 - skip one bad figure
            print(
                f"Skipping detailed figure for {law_key} case {case_id} "
                f"({category}): {type(exc).__name__}: {exc}"
            )
    return outputs


@dataclass
class WidePostprocessResult:
    """Paths and parsed state from one wide postprocess run."""

    input_path: Path
    output_dir: Path
    table: WideTable
    analysis: ProblemAnalysis
    summary_rows: list[dict[str, Any]]
    summary_text: str
    summary_csv_path: Path
    summary_txt_path: Path
    problem_cases_path: Path
    plot_paths: list[Path]
    problem_figure_paths: list[Path]


def process_wide(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    near_tol: float = 1e-3,
    clf_growth_factor: float = 1.0,
    huge_dv: float = 10000.0,
    huge_tof_h: float = 500.0,
    near_singular_i_min_deg: float = 1.0,
    near_singular_i_max_deg: float = 179.0,
    near_singular_e_min: float = 1e-3,
    rp_min_m: float = 6878e3,
    max_problem_cases: int = 12,
    problem_max_steps: int = 50,
    problem_conv_tol: float = 1e-6,
    plot_percentiles: tuple[float, float] = DEFAULT_PLOT_PERCENTILES,
) -> WidePostprocessResult:
    """Run full wide-mode analysis, summary tables, and figures."""
    plot_percentiles = validate_percentiles(plot_percentiles)
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    table = load_wide_runs(input_path)
    analysis = classify_runs(
        table,
        near_tol=near_tol,
        clf_growth_factor=clf_growth_factor,
        huge_dv=huge_dv,
        huge_tof_h=huge_tof_h,
        near_singular_i_min_deg=near_singular_i_min_deg,
        near_singular_i_max_deg=near_singular_i_max_deg,
        near_singular_e_min=near_singular_e_min,
        rp_min_m=rp_min_m,
    )
    summary_rows = summarize_wide(table, analysis)
    thresholds = {
        "near_tol": near_tol,
        "clf_growth_factor": clf_growth_factor,
        "huge_dv_ms": huge_dv,
        "huge_tof_h": huge_tof_h,
        "near_singular_i_min_deg": near_singular_i_min_deg,
        "near_singular_i_max_deg": near_singular_i_max_deg,
        "near_singular_e_min": near_singular_e_min,
        "rp_min_m": rp_min_m,
    }
    summary_text = format_summary_text(
        summary_rows, table, analysis, thresholds=thresholds
    )
    summary_csv_path = write_summary_csv(summary_rows, output_dir / "summary.csv")
    summary_txt_path = output_dir / "summary.txt"
    summary_txt_path.write_text(summary_text, encoding="utf-8")
    problem_cases_path = write_problem_cases_csv(
        table, analysis, output_dir / "problem_cases.csv"
    )
    plot_paths = generate_wide_plots(
        table,
        analysis,
        summary_rows,
        output_dir,
        plot_percentiles=plot_percentiles,
    )
    problem_figure_paths = generate_problem_case_figures(
        table,
        analysis,
        output_dir,
        max_cases=max_problem_cases,
        max_steps=problem_max_steps,
        conv_tol=problem_conv_tol,
    )
    return WidePostprocessResult(
        input_path=input_path,
        output_dir=output_dir,
        table=table,
        analysis=analysis,
        summary_rows=summary_rows,
        summary_text=summary_text,
        summary_csv_path=summary_csv_path,
        summary_txt_path=summary_txt_path,
        problem_cases_path=problem_cases_path,
        plot_paths=plot_paths,
        problem_figure_paths=problem_figure_paths,
    )


__all__ = [
    "EXTENDED_COLUMNS",
    "LEGACY_COLUMNS",
    "PROBLEM_CATEGORY_ORDER",
    "REQUIRED_COLUMNS",
    "STATUS_COUNT_COLUMNS",
    "SUMMARY_CATEGORY_ORDER",
    "SUMMARY_COLUMNS",
    "ProblemAnalysis",
    "WidePostprocessResult",
    "WideTable",
    "classify_runs",
    "column_indices",
    "compute_case_features",
    "detect_csv_format",
    "estimate_dv_ms",
    "format_summary_text",
    "generate_problem_case_figures",
    "generate_wide_plots",
    "load_legacy_runs",
    "load_wide_runs",
    "make_legacy_plots",
    "plot_problem_case_details",
    "process_wide",
    "run_legacy_postprocess",
    "select_legacy_valid_runs",
    "summarize_wide",
    "write_problem_cases_csv",
    "write_summary_csv",
]
