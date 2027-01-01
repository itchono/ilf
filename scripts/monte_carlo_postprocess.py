"""Postprocess legacy or wide Monte Carlo CSV results.

Auto-detects the legacy 16/18-column format (preserving the historical
``total_dv < 4000`` / ``initial_lyapunov_value < 1`` filters and
``mc_results.pdf``/``mc_est.pdf`` outputs) versus the wide campaign format
(per-law summaries, failure taxonomy, ``problem_cases.csv``, aggregate
diagnostic PDFs, and bounded detailed problem-case PDFs).
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

from ilf.plotting import DEFAULT_PLOT_PERCENTILES, parse_percentiles
from ilf.studies import postprocess as _postprocess

LEGACY_COLUMNS = _postprocess.LEGACY_COLUMNS
EXTENDED_COLUMNS = _postprocess.EXTENDED_COLUMNS
REQUIRED_COLUMNS = _postprocess.REQUIRED_COLUMNS


def _percentiles_arg(value: str) -> tuple[float, float]:
    """Parse a ``lower,upper`` percentile pair for argparse."""
    try:
        return parse_percentiles(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def column_indices(columns: list[str]) -> dict[str, int]:
    """Map column names to column indices."""
    return _postprocess.column_indices(columns)


def load_runs(path: Path) -> tuple[list[str], Any]:
    """Load a legacy or extended numeric CSV (backward-compatible alias)."""
    return _postprocess.load_legacy_runs(path)


def select_valid_runs(columns: list[str], data: Any) -> tuple[Any, Any]:
    """Apply legacy finite / dv / CLF filters (backward-compatible alias)."""
    return _postprocess.select_legacy_valid_runs(columns, data)


def estimate_dv_ms(ch_kep: Any, tg_kep: Any) -> Any:
    """Estimate Q-law delta-v to go in m/s (backward-compatible alias)."""
    return _postprocess.estimate_dv_ms(ch_kep, tg_kep)


def make_plots(
    data: Any,
    columns: list[str],
    dv_est: Any,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Write legacy ``mc_results.pdf`` and ``mc_est.pdf``."""
    return _postprocess.make_legacy_plots(data, columns, dv_est, out_dir)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for legacy/wide postprocessing."""
    parser = argparse.ArgumentParser(
        description=(
            "Postprocess Monte Carlo CSV results. Auto-detects legacy "
            "16/18-column files (legacy filters and mc_results.pdf/mc_est.pdf) "
            "and wide campaign files (summary tables, taxonomy, and PDFs)."
        )
    )
    parser.add_argument("input", nargs="?", help="Input CSV path.")
    parser.add_argument(
        "--input",
        dest="input_option",
        help="Input CSV path (alternative to the positional argument).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Directory for output tables/figures. Default: next to the input "
            "CSV."
        ),
    )
    parser.add_argument(
        "--max-problem-cases",
        type=int,
        default=12,
        help=(
            "Maximum detailed problem-case PDFs to generate (default: 12; "
            "0 disables detailed reruns)."
        ),
    )
    parser.add_argument(
        "--near-tol",
        type=float,
        default=1e-3,
        help="max_steps_near_tol threshold on final_clf (default: 1e-3).",
    )
    parser.add_argument(
        "--clf-growth-factor",
        type=float,
        default=1.0,
        help=(
            "Flag clf_growth when final_clf > factor * initial_clf "
            "(default: 1.0)."
        ),
    )
    parser.add_argument(
        "--huge-dv",
        type=float,
        default=10000.0,
        help="Warn huge_dv when total_dv exceeds this m/s value (default: 10000).",
    )
    parser.add_argument(
        "--huge-tof-h",
        type=float,
        default=500.0,
        help="Warn huge_tof when total_tof exceeds this many hours (default: 500).",
    )
    parser.add_argument(
        "--near-singular-i-min-deg",
        type=float,
        default=1.0,
        help="Low-inclination near_singular threshold in degrees (default: 1).",
    )
    parser.add_argument(
        "--near-singular-i-max-deg",
        type=float,
        default=179.0,
        help="High-inclination near_singular threshold in degrees (default: 179).",
    )
    parser.add_argument(
        "--near-singular-e-min",
        type=float,
        default=1e-3,
        help="Low-eccentricity near_singular threshold (default: 1e-3).",
    )
    parser.add_argument(
        "--problem-max-steps",
        type=int,
        default=50,
        help="max_steps for detailed problem-case reruns (default: 50).",
    )
    parser.add_argument(
        "--problem-conv-tol",
        type=float,
        default=1e-6,
        help="conv_tol for detailed problem-case reruns (default: 1e-6).",
    )
    parser.add_argument(
        "--plot-percentiles",
        type=_percentiles_arg,
        default=DEFAULT_PLOT_PERCENTILES,
        metavar="LOWER,UPPER",
        help=(
            "Percentile bounds for robust plot axis limits (default: "
            f"{DEFAULT_PLOT_PERCENTILES[0]:g},"
            f"{DEFAULT_PLOT_PERCENTILES[1]:g})."
        ),
    )
    args = parser.parse_args(argv)

    if args.input is not None and args.input_option is not None:
        parser.error(
            "specify the input CSV either positionally or with --input, not both"
        )
    path = args.input_option if args.input_option is not None else args.input
    if path is None:
        parser.error("an input CSV path is required")
    args.input_path = Path(path)

    if args.max_problem_cases < 0:
        parser.error("--max-problem-cases must be >= 0")
    if args.problem_max_steps < 1:
        parser.error("--problem-max-steps must be >= 1")
    for name in (
        "near_tol",
        "clf_growth_factor",
        "huge_dv",
        "huge_tof_h",
        "near_singular_i_min_deg",
        "near_singular_i_max_deg",
        "near_singular_e_min",
        "problem_conv_tol",
    ):
        value = getattr(args, name)
        if not math.isfinite(value):
            parser.error(f"--{name.replace('_', '-')} must be finite")
    if args.near_tol <= 0.0:
        parser.error("--near-tol must be > 0")
    if args.clf_growth_factor < 0.0:
        parser.error("--clf-growth-factor must be >= 0")
    if args.huge_dv <= 0.0 or args.huge_tof_h <= 0.0:
        parser.error("--huge-dv and --huge-tof-h must be > 0")
    if args.problem_conv_tol <= 0.0:
        parser.error("--problem-conv-tol must be > 0")
    if not (
        0.0 <= args.near_singular_i_min_deg < args.near_singular_i_max_deg <= 180.0
    ):
        parser.error(
            "near-singular inclination thresholds must satisfy "
            "0 <= min < max <= 180"
        )
    if args.near_singular_e_min < 0.0:
        parser.error("--near-singular-e-min must be >= 0")
    return args


def parse_input_path(argv: Sequence[str] | None = None) -> Path:
    """Parse CLI arguments and return the input CSV path."""
    return parse_args(argv).input_path


def main(argv: Sequence[str] | None = None) -> Any:
    """Load CSV, auto-detect format, and run legacy or wide postprocessing."""
    args = parse_args(argv)
    input_path: Path = args.input_path
    csv_format = _postprocess.detect_csv_format(input_path)
    if csv_format == "legacy":
        _postprocess.run_legacy_postprocess(input_path, args.output_dir)
        return None

    output_dir = (
        input_path.parent if args.output_dir is None else args.output_dir
    )
    result = _postprocess.process_wide(
        input_path,
        output_dir,
        near_tol=args.near_tol,
        clf_growth_factor=args.clf_growth_factor,
        huge_dv=args.huge_dv,
        huge_tof_h=args.huge_tof_h,
        near_singular_i_min_deg=args.near_singular_i_min_deg,
        near_singular_i_max_deg=args.near_singular_i_max_deg,
        near_singular_e_min=args.near_singular_e_min,
        max_problem_cases=args.max_problem_cases,
        problem_max_steps=args.problem_max_steps,
        problem_conv_tol=args.problem_conv_tol,
        plot_percentiles=args.plot_percentiles,
    )
    print(result.summary_text, end="")
    print(f"Wrote {result.summary_csv_path}")
    print(f"Wrote {result.summary_txt_path}")
    print(
        f"Wrote {result.problem_cases_path} "
        f"({result.analysis.n_problem} flagged rows)"
    )
    print(
        f"Wrote {len(result.plot_paths)} aggregate PDFs and "
        f"{len(result.problem_figure_paths)} problem-case PDFs to {output_dir}"
    )
    return result


if __name__ == "__main__":
    main()
