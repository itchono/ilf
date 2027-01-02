"""Gamma (LM damping) parametric sweep for discrete guidance laws.

Runs ICCM, IQLaw, and ImpIlgen over a shared geometric grid of dense-Newton
Levenberg-Marquardt damping factors ``gamma`` on an identical subset of wide
cases. Each law writes a wide-schema CSV checkpoint (``gamma_<law>.csv``) and a
compact per-law log; resume is keyed by ``(case_id, law, gamma)`` through the
generalized Monte Carlo engine. Results are aggregated per ``(law, gamma)``
with conditional converged statistics and per-case normalized ToF / delta-v
ratios (relative to the per-case median over converged gammas), followed by
headless summary tables and PDF figures.

The sweep defaults to ``max_steps=200`` (the main wide Monte Carlo runner
defaults to ``max_steps=50``); the difference is recorded in sweep metadata
and summary text.
"""

from __future__ import annotations

import csv
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import colorcet
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from ilf.plotting import (
    DEFAULT_PLOT_PERCENTILES,
    FIG_LARGE,
    FIG_SMALL,
    apply_style,
    finish_figure,
    robust_limits,
    validate_percentiles,
)

from .cases import load_cases
from .mc import (
    LAW_DEFAULTS,
    LAW_NAMES,
    STATUSES,
    WIDE_CSV_COLUMNS,
    CampaignEngine,
    CampaignSummary,
    normalize_law,
    run_campaign,
)
from .postprocess import WIDE_STRING_COLUMNS, WideTable, load_wide_runs

GAMMA_MIN = 5.0
GAMMA_MAX = 2000.0
GAMMA_COUNT = 15
GAMMA_GRID = np.geomspace(GAMMA_MIN, GAMMA_MAX, GAMMA_COUNT)

SWEEP_MAX_STEPS_DEFAULT = 200
SWEEP_CONV_TOL_DEFAULT = 1e-6
MAIN_MC_MAX_STEPS_DEFAULT = 50
DEFAULT_N_CASES = 500
DEFAULT_CASES_PATH = Path("results/cases_wide_10000.csv")
DEFAULT_OUTPUT_DIR = Path("results/mc_gamma")

LAW_DISPLAY_NAMES = {
    "iccm": "ICCM",
    "iqlaw": "IQLaw",
    "impilgen": "ImpIlgen",
}
# Paper-facing labels and explicit colors for the E3 gamma figures. Explicit
# colors are required because the ILF plot style maps the default cycle to
# black.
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
METADATA_FILENAME = "metadata.json"
SUMMARY_CSV_FILENAME = "summary.csv"
SUMMARY_TXT_FILENAME = "summary.txt"

SUMMARY_STAT_KEYS = ("median", "mean", "q25", "q75")
SUMMARY_COLUMNS = [
    "law",
    "gamma",
    "n_total",
    "n_converged",
    "n_max_steps",
    "n_nonfinite",
    "n_exception",
    "n_other_status",
    "success_rate",
    "conv_total_dv_median_ms",
    "conv_total_dv_mean_ms",
    "conv_total_dv_q25_ms",
    "conv_total_dv_q75_ms",
    "conv_total_tof_median_h",
    "conv_total_tof_mean_h",
    "conv_total_tof_q25_h",
    "conv_total_tof_q75_h",
    "conv_num_steps_median",
    "conv_num_steps_mean",
    "conv_num_steps_q25",
    "conv_num_steps_q75",
    "max_steps",
    "conv_tol",
]


def default_gamma_grid() -> np.ndarray:
    """Return the 15-point geometric gamma grid spanning 5 to 2000."""
    return np.geomspace(GAMMA_MIN, GAMMA_MAX, GAMMA_COUNT)


def parse_gammas(
    value: str | Sequence[float] | None,
) -> list[float]:
    """
    Parse a gamma grid from CLI text, a sequence, or ``None``.

    Parameters
    ----------
    value : str, sequence of float, or None
        Comma/space-separated gamma values, an existing sequence, or ``None``
        to use :func:`default_gamma_grid`. Values must be positive and finite;
        duplicates are removed and the result is sorted ascending.

    Returns
    -------
    list[float]
        Sorted unique positive gamma values.
    """
    if value is None:
        return [float(x) for x in GAMMA_GRID]
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError("gammas selection is empty")
        tokens = [
            token
            for token in stripped.replace(",", " ").split()
            if token
        ]
        if not tokens:
            raise ValueError("gammas selection is empty")
        try:
            values = [float(token) for token in tokens]
        except ValueError as exc:
            raise ValueError(f"invalid gammas value: {value!r}") from exc
    else:
        try:
            values = [float(item) for item in value]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid gammas sequence: {value!r}") from exc
        if not values:
            raise ValueError("gammas selection is empty")
    if any(not math.isfinite(item) or item <= 0.0 for item in values):
        raise ValueError("gamma values must be positive and finite")
    return sorted(set(values))


def resolve_laws(value: str | Sequence[str] | None) -> list[str]:
    """
    Resolve a law selection into canonical guidance-law keys.

    Parameters
    ----------
    value : str, sequence of str, or None
        ``"all"``/``None`` selects every law; comma-separated strings or
        sequences may select a subset. Selection order is preserved.

    Returns
    -------
    list[str]
        Canonical lower-case law keys.
    """
    if value is None:
        return list(LAW_NAMES)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or stripped.lower() == "all":
            return list(LAW_NAMES)
        tokens = [
            token
            for token in stripped.replace(",", " ").split()
            if token
        ]
    else:
        tokens = [str(item).strip() for item in value]
        if not tokens:
            raise ValueError("No laws selected.")
        if any(token.lower() == "all" for token in tokens):
            return list(LAW_NAMES)
    selected: list[str] = []
    for token in tokens:
        key = token.strip().lower()
        if key not in LAW_NAMES:
            raise ValueError(
                f"Unknown law {token!r}; expected one of {', '.join(LAW_NAMES)} "
                "or 'all'."
            )
        if key not in selected:
            selected.append(key)
    if not selected:
        raise ValueError("No laws selected.")
    return selected


def select_sweep_cases(
    cases: np.ndarray | str | Path,
    n_cases: int = DEFAULT_N_CASES,
) -> np.ndarray:
    """
    Select the first ``n_cases`` rows of a wide cases source.

    Parameters
    ----------
    cases : numpy.ndarray, str, or Path
        Wide cases array with shape ``(N, 13)`` or path to a cases CSV.
    n_cases : int, optional
        Number of leading cases to use. Default is 500. If the source has
        fewer rows, all available rows are returned.

    Returns
    -------
    numpy.ndarray
        Selected cases with shape ``(n_selected, 13)`` in file order.
    """
    if isinstance(n_cases, bool) or not isinstance(n_cases, (int, np.integer)):
        raise TypeError("n_cases must be an integer")
    n_requested = int(n_cases)
    if n_requested < 1:
        raise ValueError("n_cases must be >= 1")

    if isinstance(cases, (str, Path)):
        data = load_cases(cases)
    else:
        data = np.asarray(cases, dtype=float)
    if data.ndim != 2 or data.shape[1] != 13:
        raise ValueError(
            f"cases array must have shape (N, 13); got {data.shape}"
        )
    return data[:n_requested].copy()


def law_csv_path(output_dir: str | Path, law: str) -> Path:
    """Return the per-law wide-schema checkpoint CSV path."""
    return Path(output_dir) / f"gamma_{normalize_law(law)}.csv"


def law_log_path(output_dir: str | Path, law: str) -> Path:
    """Return the per-law sweep log path."""
    return Path(output_dir) / f"gamma_{normalize_law(law)}.log"


def metadata_path_for(output_dir: str | Path) -> Path:
    """Return the sweep metadata JSON path for an output directory."""
    return Path(output_dir) / METADATA_FILENAME


def max_steps_note(max_steps: int) -> str:
    """Describe the sweep ``max_steps`` relative to the main MC default."""
    value = int(max_steps)
    if value == MAIN_MC_MAX_STEPS_DEFAULT:
        return (
            f"Gamma sweep uses max_steps={value}, matching the main wide "
            f"Monte Carlo default ({MAIN_MC_MAX_STEPS_DEFAULT})."
        )
    return (
        f"Gamma sweep uses max_steps={value} versus the main wide Monte "
        f"Carlo default max_steps={MAIN_MC_MAX_STEPS_DEFAULT}; non-convergence "
        "and failure counts are not directly comparable to main-campaign runs."
    )


def _gamma_grid_metadata(gammas: Sequence[float]) -> dict[str, Any]:
    """Derive ``gamma_grid`` metadata (min/max/count/spacing) from values."""
    values = [float(gamma) for gamma in gammas]
    if not values:
        raise ValueError("gammas must not be empty")
    if any(not math.isfinite(value) or value <= 0.0 for value in values):
        raise ValueError("gamma values must be positive and finite")
    spacing = "custom"
    if len(values) >= 2:
        ordered = sorted(set(values))
        if len(ordered) == len(values):
            diffs = np.diff(np.log(np.asarray(ordered, dtype=float)))
            if np.allclose(diffs, diffs[0], rtol=1e-9, atol=1e-12):
                spacing = "geomspace"
    return {
        "spacing": spacing,
        "min": float(min(values)),
        "max": float(max(values)),
        "count": len(values),
    }


def build_sweep_metadata(
    *,
    laws: Sequence[str],
    gammas: Sequence[float],
    cases_source: str,
    n_cases_requested: int,
    n_cases_selected: int,
    case_ids: Sequence[int],
    max_steps: int,
    conv_tol: float,
    resume: bool = False,
) -> dict[str, Any]:
    """Build the sweep metadata dictionary written to ``metadata.json``."""
    law_list = [normalize_law(law) for law in laws]
    gamma_list = [float(gamma) for gamma in gammas]
    case_id_list = [int(case_id) for case_id in case_ids]
    run_entry = {
        "laws": law_list,
        "gammas": gamma_list,
        "cases_file": str(cases_source),
        "n_cases_requested": int(n_cases_requested),
        "n_cases_selected": int(n_cases_selected),
        "case_ids": case_id_list,
        "max_steps": int(max_steps),
        "conv_tol": float(conv_tol),
        "resume": bool(resume),
    }
    return {
        "version": "1.0",
        "laws": law_list,
        "gammas": gamma_list,
        "gamma_grid": _gamma_grid_metadata(gamma_list),
        "default_gammas": {
            law: float(LAW_DEFAULTS[law]) for law in LAW_NAMES
        },
        "cases_file": str(cases_source),
        "n_cases_requested": int(n_cases_requested),
        "n_cases_selected": int(n_cases_selected),
        "case_ids": case_id_list,
        "conv_tol": float(conv_tol),
        "max_steps": int(max_steps),
        "main_mc_max_steps": int(MAIN_MC_MAX_STEPS_DEFAULT),
        "max_steps_note": max_steps_note(max_steps),
        "outputs": {law: f"gamma_{law}.csv" for law in law_list},
        "runs": [run_entry],
    }


def _merge_sweep_metadata(
    existing: Mapping[str, Any],
    new: Mapping[str, Any],
) -> dict[str, Any]:
    """Merge prior resume metadata with a new run entry, preserving history."""
    merged = dict(new)

    merged_laws = [
        str(law).strip().lower() for law in existing.get("laws", [])
    ]
    for law in new.get("laws", []):
        law_key = str(law).strip().lower()
        if law_key not in merged_laws:
            merged_laws.append(law_key)
    merged["laws"] = merged_laws
    merged["outputs"] = {law: f"gamma_{law}.csv" for law in merged_laws}

    existing_gammas = [float(gamma) for gamma in existing.get("gammas", [])]
    merged_gammas = sorted(
        set(existing_gammas) | {float(gamma) for gamma in new.get("gammas", [])}
    )
    merged["gammas"] = merged_gammas
    merged["gamma_grid"] = _gamma_grid_metadata(merged_gammas)

    merged_case_ids = [int(case_id) for case_id in existing.get("case_ids", [])]
    for case_id in new.get("case_ids", []):
        case_id_int = int(case_id)
        if case_id_int not in merged_case_ids:
            merged_case_ids.append(case_id_int)
    merged["case_ids"] = merged_case_ids
    merged["n_cases_selected"] = len(merged_case_ids)
    merged["n_cases_requested"] = int(
        max(
            int(existing.get("n_cases_requested", 0)),
            int(new.get("n_cases_requested", 0)),
        )
    )

    existing_runs = existing.get("runs")
    if isinstance(existing_runs, list):
        history = list(existing_runs)
    else:
        history = [
            {
                "laws": existing.get("laws", []),
                "gammas": existing.get("gammas", []),
                "cases_file": existing.get("cases_file"),
                "n_cases_requested": existing.get("n_cases_requested"),
                "n_cases_selected": existing.get("n_cases_selected"),
                "case_ids": existing.get("case_ids", []),
                "max_steps": existing.get("max_steps"),
                "conv_tol": existing.get("conv_tol"),
            }
        ]
    history.extend(new.get("runs", []))
    merged["runs"] = history
    return merged


def write_sweep_metadata(
    path: str | Path,
    metadata: Mapping[str, Any],
) -> Path:
    """Write sweep metadata JSON, creating parent directories."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(dict(metadata), f, indent=2)
        f.write("\n")
    return path


def load_sweep_metadata(output_dir: str | Path) -> dict[str, Any] | None:
    """Load ``metadata.json`` from ``output_dir`` if it exists."""
    path = metadata_path_for(output_dir)
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)
    if not isinstance(metadata, dict):
        raise TypeError(f"metadata in {path} must be a JSON object")
    return metadata


def _empty_wide_table() -> WideTable:
    """Return an empty wide-schema table."""
    arrays: dict[str, np.ndarray] = {}
    for column in WIDE_CSV_COLUMNS:
        if column in WIDE_STRING_COLUMNS:
            arrays[column] = np.asarray([], dtype=object)
        else:
            arrays[column] = np.empty(0, dtype=float)
    return WideTable(columns=list(WIDE_CSV_COLUMNS), arrays=arrays, n=0)


def load_gamma_runs(paths: Sequence[str | Path]) -> WideTable:
    """
    Load and concatenate wide-schema per-law gamma sweep CSV files.

    Parameters
    ----------
    paths : sequence of str or Path
        CSV paths to load; each must contain the wide schema columns.

    Returns
    -------
    WideTable
        Concatenated rows (empty table when ``paths`` is empty).
    """
    tables = [load_wide_runs(path) for path in paths]
    if not tables:
        return _empty_wide_table()
    columns = list(tables[0].columns)
    for table in tables[1:]:
        if list(table.columns) != columns:
            raise ValueError(
                "Cannot concatenate wide tables with different columns: "
                f"{columns} vs {list(table.columns)}"
            )
    arrays: dict[str, np.ndarray] = {}
    for column in columns:
        parts = [table.arrays[column] for table in tables]
        arrays[column] = np.concatenate(parts)
    return WideTable(
        columns=columns,
        arrays=arrays,
        n=int(sum(table.n for table in tables)),
    )


def _law_order(laws: Sequence[str]) -> list[str]:
    """Order laws canonically (iccm, iqlaw, impilgen, then alphabetical)."""
    present = sorted({str(law).strip().lower() for law in laws})
    ordered = [law for law in LAW_NAMES if law in present]
    ordered.extend(law for law in present if law not in LAW_NAMES)
    return ordered


def _conditional_stats(values: np.ndarray) -> dict[str, float]:
    """Return median/mean/q25/q75 ignoring non-finite values."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {key: math.nan for key in SUMMARY_STAT_KEYS}
    return {
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "q25": float(np.percentile(arr, 25)),
        "q75": float(np.percentile(arr, 75)),
    }


def aggregate_gamma_rows(
    table: WideTable,
    *,
    max_steps: int | None = None,
    conv_tol: float | None = None,
) -> list[dict[str, Any]]:
    """
    Aggregate wide sweep rows per ``(law, gamma)``.

    Conditional statistics (ToF in hours, delta-v in m/s, num_steps) use only
    finite ``status == "converged"`` rows. All-run counts and status counts are
    always reported; groups with no converged rows keep NaN conditional stats.
    Rows are ordered by canonical law name and ascending gamma.

    Parameters
    ----------
    table : WideTable
        Wide-schema rows from one or more per-law sweep CSVs.
    max_steps, conv_tol : int, float, optional
        Sweep simulation settings recorded as metadata columns.

    Returns
    -------
    list[dict[str, Any]]
        One summary dictionary per ``(law, gamma)`` group.
    """
    if table.n == 0:
        return []
    laws = table.law
    statuses = table.status
    gammas = table.numeric("gamma")
    total_dv = table.numeric("total_dv")
    total_tof = table.numeric("total_tof")
    num_steps = table.numeric("num_steps")

    groups: dict[tuple[str, float | None], list[int]] = {}
    for index in range(table.n):
        law_key = str(laws[index]).strip().lower()
        gamma_value = float(gammas[index])
        gamma_key = gamma_value if math.isfinite(gamma_value) else None
        groups.setdefault((law_key, gamma_key), []).append(index)

    def sort_key(
        key: tuple[str, float | None],
    ) -> tuple[int, str, int, float]:
        law_key, gamma_key = key
        position = (
            LAW_NAMES.index(law_key)
            if law_key in LAW_NAMES
            else len(LAW_NAMES)
        )
        if gamma_key is None:
            return (position, law_key, 1, 0.0)
        return (position, law_key, 0, float(gamma_key))

    rows: list[dict[str, Any]] = []
    for key in sorted(groups, key=sort_key):
        law_key, gamma_key = key
        indices = np.asarray(groups[key], dtype=int)
        group_status = np.asarray(
            statuses[indices], dtype=object
        )
        n_total = int(indices.size)
        status_counts = {
            status: int(np.sum(group_status == status))
            for status in STATUSES
        }
        n_converged = status_counts["converged"]
        n_other = n_total - sum(status_counts.values())
        success_rate = n_converged / n_total if n_total else math.nan

        converged = group_status == "converged"
        converged_indices = indices[converged]
        dv_stats = _conditional_stats(total_dv[converged_indices])
        tof_stats = _conditional_stats(
            total_tof[converged_indices] / 3600.0
        )
        step_stats = _conditional_stats(num_steps[converged_indices])

        row: dict[str, Any] = {
            "law": law_key,
            "gamma": (
                float(gamma_key) if gamma_key is not None else math.nan
            ),
            "n_total": n_total,
            "n_converged": n_converged,
            "n_max_steps": status_counts["max_steps"],
            "n_nonfinite": status_counts["nonfinite"],
            "n_exception": status_counts["exception"],
            "n_other_status": n_other,
            "success_rate": success_rate,
            "max_steps": (
                int(max_steps) if max_steps is not None else math.nan
            ),
            "conv_tol": (
                float(conv_tol) if conv_tol is not None else math.nan
            ),
        }
        for key_name, value in dv_stats.items():
            row[f"conv_total_dv_{key_name}_ms"] = value
        for key_name, value in tof_stats.items():
            row[f"conv_total_tof_{key_name}_h"] = value
        for key_name, value in step_stats.items():
            row[f"conv_num_steps_{key_name}"] = value
        rows.append(row)
    return rows


def write_summary_csv(
    rows: Sequence[Mapping[str, Any]],
    path: str | Path,
) -> Path:
    """Write per-``(law, gamma)`` summary rows to ``summary.csv``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(SUMMARY_COLUMNS)
        for row in rows:
            writer.writerow(
                [
                    row.get(column, math.nan)
                    for column in SUMMARY_COLUMNS
                ]
            )
    return path


def load_summary_csv(path: str | Path) -> list[dict[str, Any]]:
    """
    Load per-``(law, gamma)`` summary rows written by ``write_summary_csv``.

    Parameters
    ----------
    path : str or Path
        Path to a ``summary.csv`` file.

    Returns
    -------
    list of dict
        Rows with normalized lower-case ``law`` and numeric values for every
        other column; blank or unparseable entries become ``nan`` or text.

    Raises
    ------
    ValueError
        If the file has no header or lacks required summary columns.
    """
    path = Path(path)
    required = {
        "law",
        "gamma",
        "conv_total_tof_median_h",
        "conv_total_tof_q25_h",
        "conv_total_tof_q75_h",
        "conv_total_dv_median_ms",
        "conv_total_dv_q25_ms",
        "conv_total_dv_q75_ms",
    }
    rows: list[dict[str, Any]] = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"empty summary CSV: {path}")
        missing = sorted(required - set(reader.fieldnames))
        if missing:
            raise ValueError(
                f"summary CSV {path} is missing columns: {missing}"
            )
        for raw in reader:
            if not raw:
                continue
            row: dict[str, Any] = {
                "law": str(raw.get("law", "")).strip().lower()
            }
            for column, token in raw.items():
                if column == "law" or token is None:
                    continue
                text = str(token).strip()
                if not text:
                    row[column] = math.nan
                    continue
                try:
                    row[column] = float(text)
                except ValueError:
                    row[column] = text
            rows.append(row)
    return rows


def _fmt_value(value: Any, spec: str) -> str:
    """Format a numeric value or return ``n/a`` when non-finite/missing."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(numeric):
        return "n/a"
    return format(numeric, spec)


def format_summary_text(
    rows: Sequence[Mapping[str, Any]],
    *,
    metadata: Mapping[str, Any] | None = None,
    max_steps: int | None = None,
    conv_tol: float | None = None,
) -> str:
    """Format a concise human-readable gamma sweep summary."""
    lines = ["Gamma sweep summary"]
    if metadata is not None:
        cases_file = metadata.get("cases_file")
        n_selected = metadata.get("n_cases_selected")
        if cases_file is not None:
            lines.append(
                f"Cases: {cases_file} (selected={n_selected})"
            )
    effective_max_steps = max_steps
    if effective_max_steps is None and metadata is not None:
        raw_max_steps = metadata.get("max_steps")
        if raw_max_steps is not None:
            effective_max_steps = int(raw_max_steps)
    effective_conv_tol = conv_tol
    if effective_conv_tol is None and metadata is not None:
        raw_conv_tol = metadata.get("conv_tol")
        if raw_conv_tol is not None:
            effective_conv_tol = float(raw_conv_tol)
    if effective_max_steps is not None:
        note = max_steps_note(int(effective_max_steps))
        tol_text = (
            f", conv_tol={effective_conv_tol:g}"
            if effective_conv_tol is not None
            else ""
        )
        lines.append(
            f"Sweep settings: max_steps={int(effective_max_steps)}"
            f"{tol_text}. {note}"
        )
    elif metadata is not None and metadata.get("max_steps_note"):
        lines.append(f"Sweep settings: {metadata['max_steps_note']}")
    else:
        lines.append(
            "Sweep settings: max_steps/conv_tol not recorded; main wide "
            f"Monte Carlo default max_steps={MAIN_MC_MAX_STEPS_DEFAULT}."
        )
    lines.append(f"Groups: {len(rows)}")
    lines.append("")

    if not rows:
        lines.append("No gamma sweep rows found.")
        return "\n".join(lines) + "\n"

    for row in rows:
        law_key = str(row.get("law", ""))
        lines.append(
            f"[{law_key}] gamma={_fmt_value(row.get('gamma'), '.6g')} "
            f"N={int(row.get('n_total', 0))} "
            f"converged={int(row.get('n_converged', 0))} "
            f"success_rate={_fmt_value(row.get('success_rate'), '.4f')} "
            f"(max_steps={int(row.get('n_max_steps', 0))}, "
            f"nonfinite={int(row.get('n_nonfinite', 0))}, "
            f"exception={int(row.get('n_exception', 0))}, "
            f"other={int(row.get('n_other_status', 0))})"
        )
        lines.append(
            "  conv ToF (h): "
            f"median={_fmt_value(row.get('conv_total_tof_median_h'), '.3f')} "
            f"mean={_fmt_value(row.get('conv_total_tof_mean_h'), '.3f')} "
            f"q25={_fmt_value(row.get('conv_total_tof_q25_h'), '.3f')} "
            f"q75={_fmt_value(row.get('conv_total_tof_q75_h'), '.3f')}"
        )
        lines.append(
            "  conv total_dv (m/s): "
            f"median={_fmt_value(row.get('conv_total_dv_median_ms'), '.3f')} "
            f"mean={_fmt_value(row.get('conv_total_dv_mean_ms'), '.3f')} "
            f"q25={_fmt_value(row.get('conv_total_dv_q25_ms'), '.3f')} "
            f"q75={_fmt_value(row.get('conv_total_dv_q75_ms'), '.3f')}"
        )
        lines.append(
            "  conv num_steps: "
            f"median={_fmt_value(row.get('conv_num_steps_median'), '.3f')} "
            f"mean={_fmt_value(row.get('conv_num_steps_mean'), '.3f')} "
            f"q25={_fmt_value(row.get('conv_num_steps_q25'), '.3f')} "
            f"q75={_fmt_value(row.get('conv_num_steps_q75'), '.3f')}"
        )
    return "\n".join(lines) + "\n"


@dataclass
class GammaRatios:
    """Per-row normalized ToF and delta-v ratios relative to case references."""

    tof_ratio: np.ndarray
    dv_ratio: np.ndarray
    tof_reference: np.ndarray
    dv_reference: np.ndarray


def _case_reference(
    values: np.ndarray,
    indices: np.ndarray,
    statuses: np.ndarray,
    gammas: np.ndarray,
    default_gamma: float | None,
    *,
    fallback_default_gamma: bool,
) -> float:
    """Compute a per-case reference across converged gammas with fallback."""
    converged = statuses[indices] == "converged"
    converged_values = values[indices[converged]]
    valid = np.isfinite(converged_values) & (converged_values > 0.0)
    if np.any(valid):
        reference = float(np.median(converged_values[valid]))
        if math.isfinite(reference) and reference > 0.0:
            return reference
    if fallback_default_gamma and default_gamma is not None:
        default_mask = np.isclose(
            gammas[indices], float(default_gamma), rtol=1e-12, atol=0.0
        )
        default_indices = indices[default_mask]
        if default_indices.size:
            default_status = statuses[default_indices]
            default_values = values[default_indices]
            preferred = default_status == "converged"
            for mask in (preferred, np.ones(default_indices.size, dtype=bool)):
                candidates = default_values[mask]
                candidates = candidates[
                    np.isfinite(candidates) & (candidates > 0.0)
                ]
                if candidates.size:
                    return float(candidates[0])
    return math.nan


def compute_eta_ratios(
    table: WideTable,
    *,
    fallback_default_gamma: bool = True,
) -> GammaRatios:
    """
    Compute per-case normalized ToF and delta-v ratios for converged rows.

    For each ``(law, case_id)`` the reference is the median of finite positive
    metric values across converged gammas. When no converged reference exists
    and ``fallback_default_gamma`` is True, the per-law default gamma row
    (ICCM 200, IQLaw 100, ImpIlgen 50) is used when finite and positive.
    Ratios are set only for ``status == "converged"`` rows with finite positive
    metrics and reference; all other entries are NaN.

    Parameters
    ----------
    table : WideTable
        Wide-schema sweep rows.
    fallback_default_gamma : bool, optional
        Fall back to the default law gamma reference when no converged median
        is available. Default is True.

    Returns
    -------
    GammaRatios
        Row-aligned ratio and reference arrays.
    """
    n = table.n
    tof_ratio = np.full(n, np.nan, dtype=float)
    dv_ratio = np.full(n, np.nan, dtype=float)
    tof_reference = np.full(n, np.nan, dtype=float)
    dv_reference = np.full(n, np.nan, dtype=float)
    if n == 0:
        return GammaRatios(
            tof_ratio=tof_ratio,
            dv_ratio=dv_ratio,
            tof_reference=tof_reference,
            dv_reference=dv_reference,
        )

    laws = table.law
    statuses = table.status
    case_ids = table.numeric("case_id")
    gammas = table.numeric("gamma")
    tof_h = table.numeric("total_tof") / 3600.0
    dv = table.numeric("total_dv")

    groups: dict[tuple[str, int], list[int]] = {}
    for index in range(n):
        case_id = float(case_ids[index])
        if not math.isfinite(case_id):
            continue
        law_key = str(laws[index]).strip().lower()
        groups.setdefault((law_key, round(case_id)), []).append(index)

    for (law_key, _case_id), row_indices in groups.items():
        indices = np.asarray(row_indices, dtype=int)
        default_gamma = LAW_DEFAULTS.get(law_key)
        for values, ratio_array, reference_array in (
            (tof_h, tof_ratio, tof_reference),
            (dv, dv_ratio, dv_reference),
        ):
            reference = _case_reference(
                values,
                indices,
                statuses,
                gammas,
                default_gamma,
                fallback_default_gamma=fallback_default_gamma,
            )
            if not (math.isfinite(reference) and reference > 0.0):
                continue
            reference_array[indices] = reference
            row_values = values[indices]
            row_converged = statuses[indices] == "converged"
            valid = (
                row_converged
                & np.isfinite(row_values)
                & (row_values > 0.0)
            )
            ratio_array[indices[valid]] = row_values[valid] / reference
    return GammaRatios(
        tof_ratio=tof_ratio,
        dv_ratio=dv_ratio,
        tof_reference=tof_reference,
        dv_reference=dv_reference,
    )


def gamma_metric_stats(
    gammas: np.ndarray,
    values: np.ndarray,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    Compute per-gamma median and quartile curves for finite values.

    Parameters
    ----------
    gammas, values : numpy.ndarray
        Matching 1D arrays of gamma and metric values.

    Returns
    -------
    tuple[numpy.ndarray, dict[str, numpy.ndarray]]
        Sorted gamma values with data and arrays for ``median``, ``q25``,
        ``q75``, and ``count``.
    """
    gamma_arr = np.asarray(gammas, dtype=float).reshape(-1)
    value_arr = np.asarray(values, dtype=float).reshape(-1)
    if gamma_arr.shape != value_arr.shape:
        raise ValueError("gammas and values must have the same shape")
    mask = (
        np.isfinite(gamma_arr)
        & (gamma_arr > 0.0)
        & np.isfinite(value_arr)
    )
    gamma_arr = gamma_arr[mask]
    value_arr = value_arr[mask]
    if gamma_arr.size == 0:
        empty = np.empty(0, dtype=float)
        return empty, {
            "median": empty.copy(),
            "q25": empty.copy(),
            "q75": empty.copy(),
            "count": empty.copy(),
        }
    unique = np.unique(gamma_arr)
    medians: list[float] = []
    q25s: list[float] = []
    q75s: list[float] = []
    counts: list[float] = []
    xs: list[float] = []
    for gamma_value in unique:
        selected = value_arr[gamma_arr == gamma_value]
        xs.append(float(gamma_value))
        medians.append(float(np.median(selected)))
        q25s.append(float(np.percentile(selected, 25)))
        q75s.append(float(np.percentile(selected, 75)))
        counts.append(float(selected.size))
    return np.asarray(xs, dtype=float), {
        "median": np.asarray(medians, dtype=float),
        "q25": np.asarray(q25s, dtype=float),
        "q75": np.asarray(q75s, dtype=float),
        "count": np.asarray(counts, dtype=float),
    }


def _placeholder(ax: Any, text: str = "No converged runs") -> None:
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


def _hist_with_metric_curves(
    ax: Any,
    fig: Figure,
    gammas: np.ndarray,
    values: np.ndarray,
    *,
    ylabel: str,
    colorbar_label: str = "Counts",
    percentiles: tuple[float, float] = DEFAULT_PLOT_PERCENTILES,
    log_y: bool = False,
) -> bool:
    """Draw a log-gamma hexbin plus median/IQR curves on ``ax``.

    The y-axis uses robust percentile bounds so extreme runs do not flatten
    the bulk; clipped counts are annotated on the axes.
    """
    lower_pct, upper_pct = validate_percentiles(percentiles)
    gamma_arr = np.asarray(gammas, dtype=float).reshape(-1)
    value_arr = np.asarray(values, dtype=float).reshape(-1)
    mask = (
        np.isfinite(gamma_arr)
        & (gamma_arr > 0.0)
        & np.isfinite(value_arr)
    )
    if log_y:
        mask &= value_arr > 0.0
    gamma_arr = gamma_arr[mask]
    value_arr = value_arr[mask]
    if gamma_arr.size == 0:
        _placeholder(ax)
        return False
    limits = robust_limits(
        value_arr,
        lower_pct=lower_pct,
        upper_pct=upper_pct,
        log=log_y,
        include_zero=not log_y,
    )
    log_gamma = np.log10(gamma_arr)
    inside = np.ones(value_arr.shape, dtype=bool)
    if limits.n_finite:
        if log_y:
            inside &= value_arr > 0.0
        inside &= (value_arr >= limits.lower) & (value_arr <= limits.upper)
    shown = inside if np.any(inside) else np.ones(value_arr.shape, dtype=bool)
    hb = ax.hexbin(
        log_gamma[shown],
        value_arr[shown],
        gridsize=35,
        cmap="Blues",
        bins="log",
        mincnt=1,
        yscale="log" if log_y else "linear",
    )
    fig.colorbar(hb, ax=ax, label=colorbar_label)
    if log_y:
        ax.set_yscale("log")
    if limits.n_finite:
        ax.set_ylim(limits.lower, limits.upper)
    xs, stats = gamma_metric_stats(gamma_arr, value_arr)
    x_plot = np.log10(xs)
    ax.plot(
        x_plot,
        stats["median"],
        color="tab:red",
        marker="o",
        markersize=3,
        linewidth=1.2,
        label="Median",
    )
    ax.plot(
        x_plot,
        stats["q25"],
        color="tab:orange",
        linestyle="--",
        linewidth=0.9,
    )
    ax.plot(
        x_plot,
        stats["q75"],
        color="tab:orange",
        linestyle="--",
        linewidth=0.9,
    )
    ax.fill_between(
        x_plot,
        stats["q25"],
        stats["q75"],
        color="tab:orange",
        alpha=0.20,
        label="IQR (25-75%)",
    )
    ax.set_xlabel(r"$\log_{10}(\gamma)$")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=7, loc="best")
    if limits.n_finite:
        _add_note(ax, limits.annotation("y"))
    return True


def _display_name(law: str) -> str:
    """Return a publication-style display name for a law key."""
    return LAW_DISPLAY_NAMES.get(law, law)


def build_metric_hist_figure(
    law: str,
    gammas: np.ndarray,
    values: np.ndarray,
    *,
    ylabel: str,
    title: str | None = None,
    percentiles: tuple[float, float] = DEFAULT_PLOT_PERCENTILES,
    log_y: bool = True,
) -> Figure:
    """Build a log-gamma 2D histogram with median/IQR curves."""
    fig, ax = plt.subplots(1, 1, figsize=FIG_LARGE)
    has_data = _hist_with_metric_curves(
        ax,
        fig,
        gammas,
        values,
        ylabel=ylabel,
        percentiles=percentiles,
        log_y=log_y,
    )
    if not has_data:
        ax.set_xlabel(r"$\log_{10}(\gamma)$")
        ax.set_ylabel(ylabel)
    ax.set_title(
        title
        if title is not None
        else f"{_display_name(law)}: {ylabel} vs gamma"
    )
    return fig


def build_ratio_hist_figure(
    law: str,
    gammas: np.ndarray,
    tof_ratio: np.ndarray,
    dv_ratio: np.ndarray,
    *,
    percentiles: tuple[float, float] = DEFAULT_PLOT_PERCENTILES,
    log_y: bool = True,
) -> Figure:
    """Build normalized ToF and delta-v ratio histograms with median curves."""
    fig, axes = plt.subplots(1, 2, figsize=FIG_LARGE)
    panels = (
        (axes[0], tof_ratio, r"$T / T_{\mathrm{ref}}$", "Normalized ToF"),
        (
            axes[1],
            dv_ratio,
            r"$\Delta v / \Delta v_{\mathrm{ref}}$",
            r"Normalized $\Delta v$",
        ),
    )
    for ax, ratios, ylabel, title in panels:
        has_data = _hist_with_metric_curves(
            ax,
            fig,
            gammas,
            ratios,
            ylabel=ylabel,
            percentiles=percentiles,
            log_y=log_y,
        )
        if has_data:
            ax.axhline(
                1.0,
                color="0.35",
                linestyle=":",
                linewidth=0.9,
                label="Reference = 1",
            )
            ax.legend(fontsize=7, loc="best")
        else:
            ax.set_xlabel(r"$\log_{10}(\gamma)$")
            ax.set_ylabel(ylabel)
        ax.set_title(title)
    fig.suptitle(f"{_display_name(law)}: per-case normalized ratios vs gamma")
    return fig


def build_dv_scatter_figure(
    law: str,
    gammas: np.ndarray,
    tof_h: np.ndarray,
    dv_ms: np.ndarray,
    *,
    percentiles: tuple[float, float] = DEFAULT_PLOT_PERCENTILES,
    log_axes: bool = True,
) -> Figure:
    """Build a ToF vs delta-v scatter colored by log10(gamma)."""
    lower_pct, upper_pct = validate_percentiles(percentiles)
    fig, ax = plt.subplots(1, 1, figsize=FIG_LARGE)
    gamma_arr = np.asarray(gammas, dtype=float).reshape(-1)
    tof_arr = np.asarray(tof_h, dtype=float).reshape(-1)
    dv_arr = np.asarray(dv_ms, dtype=float).reshape(-1)
    mask = (
        np.isfinite(gamma_arr)
        & (gamma_arr > 0.0)
        & np.isfinite(tof_arr)
        & np.isfinite(dv_arr)
    )
    if log_axes:
        mask &= (tof_arr > 0.0) & (dv_arr > 0.0)
    gamma_arr = gamma_arr[mask]
    tof_arr = tof_arr[mask]
    dv_arr = dv_arr[mask]
    n_total = int(gamma_arr.size)
    if n_total == 0:
        _placeholder(ax)
    else:
        x_limits = robust_limits(
            tof_arr,
            lower_pct=lower_pct,
            upper_pct=upper_pct,
            log=log_axes,
            include_zero=not log_axes,
        )
        y_limits = robust_limits(
            dv_arr,
            lower_pct=lower_pct,
            upper_pct=upper_pct,
            log=log_axes,
            include_zero=not log_axes,
        )
        inside = np.ones(tof_arr.shape, dtype=bool)
        if x_limits.n_finite:
            inside &= (tof_arr >= x_limits.lower) & (
                tof_arr <= x_limits.upper
            )
        if y_limits.n_finite:
            inside &= (dv_arr >= y_limits.lower) & (
                dv_arr <= y_limits.upper
            )
        shown = inside if np.any(inside) else np.ones(tof_arr.shape, dtype=bool)
        scatter = ax.scatter(
            tof_arr[shown],
            dv_arr[shown],
            c=np.log10(gamma_arr[shown]),
            cmap="viridis",
            s=7,
            alpha=0.55,
            linewidths=0,
        )
        fig.colorbar(scatter, ax=ax, label=r"$\log_{10}(\gamma)$")
        if log_axes:
            ax.set_xscale("log")
            ax.set_yscale("log")
        if x_limits.n_finite:
            ax.set_xlim(x_limits.lower, x_limits.upper)
        if y_limits.n_finite:
            ax.set_ylim(y_limits.lower, y_limits.upper)
        if x_limits.n_finite and y_limits.n_finite:
            clipped = int(n_total - np.sum(inside))
            _add_note(
                ax,
                f"x {x_limits.annotation('x')}\n"
                f"y {y_limits.annotation('y')}\n"
                f"shown {int(np.sum(inside))}/{n_total} ({clipped} clipped)",
            )
    ax.set_xlabel("Total ToF (h)")
    ax.set_ylabel(r"Total $\Delta v$ (m/s)")
    ax.set_title(
        f"{_display_name(law)}: converged runs (N={n_total})"
    )
    return fig


def _summary_float(row: Mapping[str, Any], key: str) -> float:
    """Coerce a summary-row entry to a float, returning ``nan`` if invalid."""
    try:
        return float(row.get(key, math.nan))
    except (TypeError, ValueError):
        return math.nan


def build_gamma_tradeoff_figure(
    summary_rows: Sequence[Mapping[str, Any]],
    *,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure:
    """
    Build the 1x2 gamma tradeoff figure (ToF and delta-v medians + IQR).

    Parameters
    ----------
    summary_rows : sequence of mapping
        Rows from ``summary.csv`` (or equivalent mappings with ``law``,
        ``gamma``, median and quartile columns).
    save_path : str or Path, optional
        Save path; when given the figure is written at 300 dpi with a tight
        bounding box and closed unless ``show=True``.
    show : bool, optional
        Show interactively when True. Default is False.

    Returns
    -------
    matplotlib.figure.Figure
        Two-panel figure with log gamma axes and linear metric axes.
    """
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=FIG_LARGE)

    present: list[str] = []
    for row in summary_rows:
        law = str(row.get("law", "")).strip().lower()
        if law and law not in present:
            present.append(law)
    ordered_laws = [law for law in PAPER_LAW_ORDER if law in present]
    ordered_laws.extend(
        sorted(law for law in present if law not in ordered_laws)
    )

    drew_any = False
    for law in ordered_laws:
        law_rows = [
            row
            for row in summary_rows
            if str(row.get("law", "")).strip().lower() == law
        ]
        law_rows.sort(key=lambda row: _summary_float(row, "gamma"))
        gamma = np.array(
            [_summary_float(row, "gamma") for row in law_rows], dtype=float
        )
        tof_med = np.array(
            [
                _summary_float(row, "conv_total_tof_median_h")
                for row in law_rows
            ],
            dtype=float,
        )
        tof_q25 = np.array(
            [
                _summary_float(row, "conv_total_tof_q25_h")
                for row in law_rows
            ],
            dtype=float,
        )
        tof_q75 = np.array(
            [
                _summary_float(row, "conv_total_tof_q75_h")
                for row in law_rows
            ],
            dtype=float,
        )
        dv_med = np.array(
            [
                _summary_float(row, "conv_total_dv_median_ms")
                for row in law_rows
            ],
            dtype=float,
        )
        dv_q25 = np.array(
            [
                _summary_float(row, "conv_total_dv_q25_ms")
                for row in law_rows
            ],
            dtype=float,
        )
        dv_q75 = np.array(
            [
                _summary_float(row, "conv_total_dv_q75_ms")
                for row in law_rows
            ],
            dtype=float,
        )
        valid = (
            np.isfinite(gamma)
            & (gamma > 0.0)
            & np.isfinite(tof_med)
            & np.isfinite(tof_q25)
            & np.isfinite(tof_q75)
            & np.isfinite(dv_med)
            & np.isfinite(dv_q25)
            & np.isfinite(dv_q75)
        )
        if not np.any(valid):
            continue
        gamma = gamma[valid]
        color = PAPER_LAW_COLORS.get(law, "black")
        label = PAPER_LAW_LABELS.get(law, _display_name(law))
        axes[0].plot(
            gamma,
            tof_med[valid],
            color=color,
            linewidth=1.3,
            label=label,
        )
        axes[0].fill_between(
            gamma,
            tof_q25[valid],
            tof_q75[valid],
            color=color,
            alpha=0.2,
            linewidth=0.0,
        )
        axes[1].plot(
            gamma, dv_med[valid], color=color, linewidth=1.3
        )
        axes[1].fill_between(
            gamma,
            dv_q25[valid],
            dv_q75[valid],
            color=color,
            alpha=0.2,
            linewidth=0.0,
        )
        drew_any = True

    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel(r"$\gamma$")
    axes[0].set_ylabel("Total ToF (h)")
    axes[1].set_ylabel(r"Total $\Delta v$ (m/s)")
    if drew_any:
        axes[0].legend(fontsize=8, loc="best")
    else:
        _placeholder(axes[0])
    if save_path is not None or show:
        finish_figure(fig, save_path=save_path, show=show)
    return fig


def build_gamma_iqlaw_scatter_figure(
    gammas: Any,
    tof_h: Any,
    dv_ms: Any,
    *,
    percentiles: tuple[float, float] = DEFAULT_PLOT_PERCENTILES,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure:
    """
    Build the log-log IQ-law ToF-vs-delta-v scatter colored by gamma.

    Parameters
    ----------
    gammas, tof_h, dv_ms : array-like
        Matching 1D arrays of gamma, total ToF in hours, and total delta-v in
        m/s for converged IQ-law runs.
    percentiles : tuple of float, optional
        Robust axis percentiles in log space. Default is ``(0.5, 99.5)``.
    save_path : str or Path, optional
        Save path; when given the figure is written at 300 dpi with a tight
        bounding box and closed unless ``show=True``.
    show : bool, optional
        Show interactively when True. Default is False.

    Returns
    -------
    matplotlib.figure.Figure
        Single-panel log-log scatter with colorcet rainbow colorbar and a
        clipped-count annotation.
    """
    lower_pct, upper_pct = validate_percentiles(percentiles)
    apply_style()
    fig, ax = plt.subplots(1, 1, figsize=FIG_LARGE)
    gamma_arr = np.asarray(gammas, dtype=float).reshape(-1)
    tof_arr = np.asarray(tof_h, dtype=float).reshape(-1)
    dv_arr = np.asarray(dv_ms, dtype=float).reshape(-1)
    if not (gamma_arr.shape == tof_arr.shape == dv_arr.shape):
        raise ValueError(
            "gammas, tof_h, and dv_ms must have matching shapes."
        )
    mask = (
        np.isfinite(gamma_arr)
        & (gamma_arr > 0.0)
        & np.isfinite(tof_arr)
        & (tof_arr > 0.0)
        & np.isfinite(dv_arr)
        & (dv_arr > 0.0)
    )
    gamma_arr = gamma_arr[mask]
    tof_arr = tof_arr[mask]
    dv_arr = dv_arr[mask]
    n_total = int(gamma_arr.size)
    ax.set_xlabel("Total ToF (h)")
    ax.set_ylabel(r"Total $\Delta v$ (m/s)")

    if n_total == 0:
        _placeholder(ax)
    else:
        x_limits = robust_limits(
            tof_arr,
            lower_pct=lower_pct,
            upper_pct=upper_pct,
            log=True,
        )
        y_limits = robust_limits(
            dv_arr,
            lower_pct=lower_pct,
            upper_pct=upper_pct,
            log=True,
        )
        inside = (
            (tof_arr >= x_limits.lower)
            & (tof_arr <= x_limits.upper)
            & (dv_arr >= y_limits.lower)
            & (dv_arr <= y_limits.upper)
        )
        shown = (
            inside
            if np.any(inside)
            else np.ones(tof_arr.shape, dtype=bool)
        )
        scatter = ax.scatter(
            tof_arr[shown],
            dv_arr[shown],
            c=np.log10(gamma_arr[shown]),
            cmap=colorcet.cm["rainbow"],
            s=7,
            alpha=0.55,
            linewidths=0,
        )
        fig.colorbar(scatter, ax=ax, label=r"$\log_{10}(\gamma)$")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(x_limits.lower, x_limits.upper)
        ax.set_ylim(y_limits.lower, y_limits.upper)
        clipped = int(n_total - np.sum(inside))
        _add_note(
            ax,
            f"{x_limits.annotation('x')}\n"
            f"{y_limits.annotation('y')}\n"
            f"shown {int(np.sum(inside))}/{n_total} "
            f"({clipped} clipped)",
        )
    if save_path is not None or show:
        finish_figure(fig, save_path=save_path, show=show)
    return fig


def build_success_figure(
    law: str,
    law_rows: Sequence[Mapping[str, Any]],
) -> Figure:
    """Build a success-rate vs gamma curve with annotated counts."""
    fig, ax = plt.subplots(1, 1, figsize=FIG_SMALL)
    points: list[tuple[float, float, int, int]] = []
    for row in law_rows:
        gamma_value = row.get("gamma", math.nan)
        rate = row.get("success_rate", math.nan)
        try:
            gamma_float = float(gamma_value)
            rate_float = float(rate)
        except (TypeError, ValueError):
            continue
        if not (
            math.isfinite(gamma_float)
            and gamma_float > 0.0
            and math.isfinite(rate_float)
        ):
            continue
        points.append(
            (
                gamma_float,
                rate_float,
                int(row.get("n_converged", 0)),
                int(row.get("n_total", 0)),
            )
        )
    if not points:
        _placeholder(ax, "No sweep rows")
    else:
        points.sort(key=lambda item: item[0])
        x_values = np.log10([item[0] for item in points])
        rates = np.asarray([item[1] for item in points], dtype=float)
        ax.plot(
            x_values,
            rates,
            color="tab:blue",
            marker="o",
            markersize=4,
            linewidth=1.2,
        )
        ax.set_ylim(-0.05, 1.25)
        ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
        for gamma_value, rate_value, n_converged, n_total in points:
            ax.annotate(
                f"{n_converged}/{n_total}",
                xy=(np.log10(gamma_value), rate_value),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                rotation=90,
                fontsize=5.5,
            )
    ax.set_xlabel(r"$\log_{10}(\gamma)$")
    ax.set_ylabel("Success rate (converged / all)")
    title = f"{_display_name(law)}: success rate vs gamma"
    if points:
        total_converged = sum(item[2] for item in points)
        total_runs = sum(item[3] for item in points)
        if total_runs > 0:
            title += f" (overall {100.0 * total_converged / total_runs:.2f}%)"
    ax.set_title(title)
    return fig


def generate_gamma_plots(
    table: WideTable,
    summary_rows: Sequence[Mapping[str, Any]],
    output_dir: str | Path,
    *,
    laws: str | Sequence[str] | None = None,
    plot_percentiles: tuple[float, float] = DEFAULT_PLOT_PERCENTILES,
) -> list[Path]:
    """
    Generate per-law gamma sweep PDFs into ``output_dir``.

    Each law receives five single-figure PDFs (log-gamma ToF and delta-v 2D
    histograms with median/IQR curves, normalized ratio histograms, a ToF vs
    delta-v scatter colored by log10(gamma), and a success-rate curve) plus a
    combined multi-page PDF. Metric panels use robust percentile y-bounds
    configured by ``plot_percentiles`` (default 0.5-99.5) with clipped counts
    annotated, without changing computed summary statistics. All figures use
    standard ILF sizes, the Agg backend, 300 dpi, and tight bounding boxes.

    Parameters
    ----------
    table : WideTable
        Sweep rows.
    summary_rows : sequence of mapping
        Rows from :func:`aggregate_gamma_rows`.
    output_dir : str or Path
        Destination directory for PDFs.
    laws : str, sequence of str, or None, optional
        Restrict plots to these laws; ``None`` plots every law present.
    plot_percentiles : tuple of float, optional
        Percentile pair for robust plot bounds (default 0.5-99.5).

    Returns
    -------
    list[Path]
        Paths of all written PDFs.
    """
    percentiles = validate_percentiles(plot_percentiles)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if table.n == 0:
        return []
    apply_style()
    available = _law_order(table.law)
    if laws is not None:
        selected = set(resolve_laws(laws))
        available = [law for law in available if law in selected]
    paths: list[Path] = []
    ratios = compute_eta_ratios(table)
    for law_key in available:
        law_mask = table.law == law_key
        converged = law_mask & (table.status == "converged")
        gammas = table.numeric("gamma")[converged]
        tof_h = table.numeric("total_tof")[converged] / 3600.0
        dv_ms = table.numeric("total_dv")[converged]
        law_rows = [
            row
            for row in summary_rows
            if str(row.get("law", "")).strip().lower() == law_key
        ]

        figures = [
            (
                f"gamma_{law_key}_eta_tof.pdf",
                build_metric_hist_figure(
                    law_key,
                    gammas,
                    tof_h,
                    ylabel="Total ToF (h)",
                    title=(
                        f"{_display_name(law_key)}: total ToF vs gamma "
                        f"(converged, N={np.isfinite(tof_h).sum()})"
                    ),
                    percentiles=percentiles,
                ),
            ),
            (
                f"gamma_{law_key}_eta_dv.pdf",
                build_metric_hist_figure(
                    law_key,
                    gammas,
                    dv_ms,
                    ylabel=r"Total $\Delta v$ (m/s)",
                    title=(
                        f"{_display_name(law_key)}: total delta-v vs gamma "
                        f"(converged, N={np.isfinite(dv_ms).sum()})"
                    ),
                    percentiles=percentiles,
                ),
            ),
            (
                f"gamma_{law_key}_eta_ratios.pdf",
                build_ratio_hist_figure(
                    law_key,
                    table.numeric("gamma")[converged],
                    ratios.tof_ratio[converged],
                    ratios.dv_ratio[converged],
                    percentiles=percentiles,
                ),
            ),
            (
                f"gamma_{law_key}_dv_tof_scatter.pdf",
                build_dv_scatter_figure(
                    law_key,
                    gammas,
                    tof_h,
                    dv_ms,
                    percentiles=percentiles,
                ),
            ),
            (
                f"gamma_{law_key}_success.pdf",
                build_success_figure(law_key, law_rows),
            ),
        ]
        combined_path = output_dir / f"gamma_{law_key}_eta.pdf"
        with PdfPages(combined_path) as pdf:
            for filename, fig in figures:
                path = output_dir / filename
                fig.savefig(path, dpi=300, bbox_inches="tight")
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)
                paths.append(path)
        paths.append(combined_path)
    return paths


@dataclass
class GammaSweepRunResult:
    """Summary of one gamma sweep execution."""

    output_dir: Path
    laws: list[str]
    gammas: list[float]
    n_cases_requested: int
    n_cases_selected: int
    case_ids: list[int]
    max_steps: int
    conv_tol: float
    csv_paths: dict[str, Path] = field(default_factory=dict)
    log_paths: dict[str, Path] = field(default_factory=dict)
    metadata_path: Path | None = None
    summaries: list[CampaignSummary] = field(default_factory=list)
    elapsed_s: float = 0.0


def _append_log(path: Path, line: str) -> None:
    """Append one line to a per-law sweep log (created/truncated by caller)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(line.rstrip("\n") + "\n")


def run_gamma_sweep(
    cases: np.ndarray | str | Path,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    *,
    gammas: str | Sequence[float] | None = None,
    laws: str | Sequence[str] | None = "all",
    n_cases: int = DEFAULT_N_CASES,
    max_steps: int = SWEEP_MAX_STEPS_DEFAULT,
    conv_tol: float = SWEEP_CONV_TOL_DEFAULT,
    resume: bool = False,
    verbose: bool = True,
) -> GammaSweepRunResult:
    """
    Run the gamma sweep sequentially, writing per-law CSV checkpoints.

    Parameters
    ----------
    cases : numpy.ndarray, str, or Path
        Shared wide cases source.
    output_dir : str or Path, optional
        Directory for ``gamma_<law>.csv``, logs, and metadata.
    gammas : str, sequence of float, or None, optional
        Gamma grid; defaults to :func:`default_gamma_grid`.
    laws : str, sequence of str, or None, optional
        Law selection (default ``"all"``).
    n_cases : int, optional
        Number of leading cases shared by all law/gamma combinations.
    max_steps, conv_tol : int, float, optional
        Simulator limits for every run. Defaults are 200 and 1e-6.
    resume : bool, optional
        Skip rows already present for ``(case_id, law, gamma)``.
    verbose : bool, optional
        Print campaign progress to stdout.

    Returns
    -------
    GammaSweepRunResult
        Paths, per-campaign summaries, and total elapsed time.
    """
    if isinstance(n_cases, bool) or not isinstance(n_cases, (int, np.integer)):
        raise TypeError("n_cases must be an integer")
    n_requested = int(n_cases)
    if n_requested < 1:
        raise ValueError("n_cases must be >= 1")
    if isinstance(max_steps, bool) or not isinstance(max_steps, (int, np.integer)):
        raise TypeError("max_steps must be an integer")
    if int(max_steps) < 1:
        raise ValueError("max_steps must be >= 1")
    if not math.isfinite(conv_tol) or float(conv_tol) <= 0.0:
        raise ValueError("conv_tol must be positive and finite")
    max_steps_int = int(max_steps)
    conv_tol_float = float(conv_tol)

    law_list = resolve_laws(laws)
    gamma_list = parse_gammas(gammas)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    selected = select_sweep_cases(cases, n_requested)
    if selected.shape[0] == 0:
        raise ValueError("no cases selected from the cases source")
    case_ids = [round(float(value)) for value in selected[:, 0]]
    cases_source = str(cases) if isinstance(cases, (str, Path)) else "<array>"
    existing_metadata = load_sweep_metadata(output_path) if resume else None
    metadata = build_sweep_metadata(
        laws=law_list,
        gammas=gamma_list,
        cases_source=cases_source,
        n_cases_requested=n_requested,
        n_cases_selected=int(selected.shape[0]),
        case_ids=case_ids,
        max_steps=max_steps_int,
        conv_tol=conv_tol_float,
        resume=resume,
    )
    if existing_metadata is not None:
        metadata = _merge_sweep_metadata(existing_metadata, metadata)
    metadata_path = write_sweep_metadata(
        metadata_path_for(output_path), metadata
    )

    start = time.perf_counter()
    summaries: list[CampaignSummary] = []
    csv_paths: dict[str, Path] = {}
    log_paths: dict[str, Path] = {}
    for law_key in law_list:
        law_start = time.perf_counter()
        csv_path = law_csv_path(output_path, law_key)
        log_path = law_log_path(output_path, law_key)
        csv_paths[law_key] = csv_path
        log_paths[law_key] = log_path
        if not resume:
            log_path.write_text("", encoding="utf-8")
        if verbose:
            print(
                f"=== Gamma sweep law={law_key} gammas={gamma_list} "
                f"n_cases={selected.shape[0]} max_steps={max_steps_int} "
                f"conv_tol={conv_tol_float:g} resume={resume} ===",
                flush=True,
            )
        _append_log(
            log_path,
            f"=== Gamma sweep law={law_key} gammas={gamma_list} "
            f"n_cases={selected.shape[0]} max_steps={max_steps_int} "
            f"conv_tol={conv_tol_float:g} resume={resume} ===",
        )
        first_gamma = True
        for gamma_value in gamma_list:
            engine = CampaignEngine(
                law_key,
                gamma_value,
                max_steps=max_steps_int,
                conv_tol=conv_tol_float,
            )
            effective_resume = True if resume else not first_gamma
            summary = run_campaign(
                selected,
                csv_path,
                engine=engine,
                resume=effective_resume,
                verbose=verbose,
            )
            summaries.append(summary)
            first_gamma = False
            _append_log(
                log_path,
                f"gamma={gamma_value!r} selected={summary.n_selected} "
                f"written={summary.n_written} skipped={summary.n_skipped} "
                f"statuses={summary.status_counts} "
                f"elapsed={summary.elapsed_s:.3f}s",
            )
        _append_log(
            log_path,
            f"=== Gamma sweep law={law_key} completed in "
            f"{time.perf_counter() - law_start:.2f}s ===",
        )
    elapsed = time.perf_counter() - start
    return GammaSweepRunResult(
        output_dir=output_path,
        laws=law_list,
        gammas=gamma_list,
        n_cases_requested=n_requested,
        n_cases_selected=int(selected.shape[0]),
        case_ids=case_ids,
        max_steps=max_steps_int,
        conv_tol=conv_tol_float,
        csv_paths=csv_paths,
        log_paths=log_paths,
        metadata_path=metadata_path,
        summaries=summaries,
        elapsed_s=elapsed,
    )


@dataclass
class GammaPostprocessResult:
    """Paths and parsed state from one gamma sweep postprocess run."""

    output_dir: Path
    table: WideTable
    summary_rows: list[dict[str, Any]]
    ratios: GammaRatios
    metadata: dict[str, Any] | None
    summary_text: str
    summary_csv_path: Path
    summary_txt_path: Path
    plot_paths: list[Path]


def postprocess_gamma_sweep(
    output_dir: str | Path,
    *,
    laws: str | Sequence[str] | None = None,
    max_steps: int | None = None,
    conv_tol: float | None = None,
    make_plots: bool = True,
    plot_percentiles: tuple[float, float] = DEFAULT_PLOT_PERCENTILES,
) -> GammaPostprocessResult:
    """
    Aggregate sweep outputs and generate summary tables and plots.

    Loads existing ``gamma_<law>.csv`` files in ``output_dir`` (skipping laws
    with no file), computes per-``(law, gamma)`` summaries and per-case ratios,
    writes ``summary.csv``/``summary.txt``, and optionally plots PDFs.

    Parameters
    ----------
    output_dir : str or Path
        Directory containing per-law sweep CSV files.
    laws : str, sequence of str, or None, optional
        Restrict which law files are read; ``None`` reads all three laws.
    max_steps, conv_tol : int, float, optional
        Sweep settings for the summary metadata columns/text. When omitted,
        values are taken from ``metadata.json`` if present.
    make_plots : bool, optional
        Generate per-law PDFs. Default is True.

    Returns
    -------
    GammaPostprocessResult
        Parsed table, summary rows, ratios, and written paths.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    law_list = resolve_laws(laws)
    paths = [
        path
        for law_key in law_list
        if (path := law_csv_path(output_path, law_key)).exists()
    ]
    table = load_gamma_runs(paths)
    metadata = load_sweep_metadata(output_path)

    effective_max_steps = max_steps
    if effective_max_steps is None and metadata is not None:
        raw_max_steps = metadata.get("max_steps")
        if raw_max_steps is not None:
            effective_max_steps = int(raw_max_steps)
    effective_conv_tol = conv_tol
    if effective_conv_tol is None and metadata is not None:
        raw_conv_tol = metadata.get("conv_tol")
        if raw_conv_tol is not None:
            effective_conv_tol = float(raw_conv_tol)

    summary_rows = aggregate_gamma_rows(
        table,
        max_steps=effective_max_steps,
        conv_tol=effective_conv_tol,
    )
    ratios = compute_eta_ratios(table)
    summary_text = format_summary_text(
        summary_rows,
        metadata=metadata,
        max_steps=effective_max_steps,
        conv_tol=effective_conv_tol,
    )
    summary_csv_path = write_summary_csv(
        summary_rows, output_path / SUMMARY_CSV_FILENAME
    )
    summary_txt_path = output_path / SUMMARY_TXT_FILENAME
    summary_txt_path.write_text(summary_text, encoding="utf-8")
    plot_paths = (
        generate_gamma_plots(
            table,
            summary_rows,
            output_path,
            laws=law_list,
            plot_percentiles=plot_percentiles,
        )
        if make_plots
        else []
    )
    return GammaPostprocessResult(
        output_dir=output_path,
        table=table,
        summary_rows=summary_rows,
        ratios=ratios,
        metadata=metadata,
        summary_text=summary_text,
        summary_csv_path=summary_csv_path,
        summary_txt_path=summary_txt_path,
        plot_paths=plot_paths,
    )


__all__ = [
    "DEFAULT_CASES_PATH",
    "DEFAULT_N_CASES",
    "DEFAULT_OUTPUT_DIR",
    "GAMMA_COUNT",
    "GAMMA_GRID",
    "GAMMA_MAX",
    "GAMMA_MIN",
    "LAW_DISPLAY_NAMES",
    "MAIN_MC_MAX_STEPS_DEFAULT",
    "METADATA_FILENAME",
    "PAPER_LAW_COLORS",
    "PAPER_LAW_LABELS",
    "PAPER_LAW_ORDER",
    "SUMMARY_COLUMNS",
    "SUMMARY_CSV_FILENAME",
    "SUMMARY_TXT_FILENAME",
    "SWEEP_CONV_TOL_DEFAULT",
    "SWEEP_MAX_STEPS_DEFAULT",
    "GammaPostprocessResult",
    "GammaRatios",
    "GammaSweepRunResult",
    "aggregate_gamma_rows",
    "build_dv_scatter_figure",
    "build_gamma_iqlaw_scatter_figure",
    "build_gamma_tradeoff_figure",
    "build_metric_hist_figure",
    "build_ratio_hist_figure",
    "build_success_figure",
    "build_sweep_metadata",
    "compute_eta_ratios",
    "default_gamma_grid",
    "format_summary_text",
    "gamma_metric_stats",
    "generate_gamma_plots",
    "law_csv_path",
    "law_log_path",
    "load_gamma_runs",
    "load_summary_csv",
    "load_sweep_metadata",
    "max_steps_note",
    "metadata_path_for",
    "parse_gammas",
    "postprocess_gamma_sweep",
    "resolve_laws",
    "run_gamma_sweep",
    "select_sweep_cases",
    "write_summary_csv",
    "write_sweep_metadata",
]
