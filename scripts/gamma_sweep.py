"""Headless gamma (LM damping) parametric sweep for discrete guidance laws.

Runs the 15-point geometric gamma grid across ICCM, IQLaw, and ImpIlgen on the
first N cases of a wide cases CSV, writing per-law wide-schema CSV checkpoints
and logs, then aggregates per-(law, gamma) summaries and generates PDF plots.
With ``--postprocess-only``, explicitly supplied ``--max-steps``/``--conv-tol``
override metadata values; omitted settings fall back to ``metadata.json``.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from ilf.plotting import DEFAULT_PLOT_PERCENTILES, parse_percentiles
from ilf.studies import gamma_sweep as _gamma_sweep
from ilf.studies.gamma_sweep import (
    DEFAULT_CASES_PATH,
    DEFAULT_N_CASES,
    DEFAULT_OUTPUT_DIR,
    GAMMA_GRID,
    LAW_NAMES,
    SWEEP_CONV_TOL_DEFAULT,
    SWEEP_MAX_STEPS_DEFAULT,
    parse_gammas,
    resolve_laws,
)

LAW_CHOICES = (*LAW_NAMES, "all")


def _law_choice(value: str) -> str:
    """Normalize and validate a CLI law selection."""
    key = value.strip().lower()
    if key not in LAW_CHOICES:
        raise argparse.ArgumentTypeError(
            f"invalid law {value!r}; choose from {', '.join(LAW_CHOICES)}"
        )
    return key


def _percentiles_arg(value: str) -> tuple[float, float]:
    """Parse a ``lower,upper`` percentile pair for argparse."""
    try:
        return parse_percentiles(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments and resolve gamma/law defaults."""
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        description=(
            "Run a gamma (LM damping) parametric sweep across ICCM, IQLaw, "
            "and ImpIlgen on shared wide cases and write summary tables/PDFs."
        )
    )
    parser.add_argument(
        "--law",
        type=_law_choice,
        default="all",
        help=(
            f"Guidance law: {', '.join(LAW_NAMES)}, or all "
            "(default: all)."
        ),
    )
    parser.add_argument(
        "--cases",
        type=Path,
        default=DEFAULT_CASES_PATH,
        help=(
            "Wide cases CSV used for all law/gamma combinations "
            f"(default: {DEFAULT_CASES_PATH})."
        ),
    )
    parser.add_argument(
        "--n-cases",
        type=int,
        default=DEFAULT_N_CASES,
        help=(
            "Number of leading cases shared by every combination "
            f"(default: {DEFAULT_N_CASES})."
        ),
    )
    parser.add_argument(
        "--gammas",
        type=str,
        default=None,
        help=(
            "Comma/space-separated gamma values; default is the 15-point "
            "geomspace from 5 to 2000 "
            f"({int(GAMMA_GRID.size)} values)."
        ),
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=SWEEP_MAX_STEPS_DEFAULT,
        help=(
            "Maximum impulses per case "
            f"(default: {SWEEP_MAX_STEPS_DEFAULT}; main wide MC default is 50)."
        ),
    )
    parser.add_argument(
        "--conv-tol",
        type=float,
        default=SWEEP_CONV_TOL_DEFAULT,
        help=(
            "CLF convergence tolerance "
            f"(default: {SWEEP_CONV_TOL_DEFAULT:g})."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=(
            "Directory for per-law CSVs/logs, metadata, summary, and PDFs "
            f"(default: {DEFAULT_OUTPUT_DIR})."
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Skip completed (case_id, law, gamma) rows and append missing "
            "rows."
        ),
    )
    parser.add_argument(
        "--postprocess-only",
        action="store_true",
        help=(
            "Skip simulations and regenerate summary tables/plots from "
            "existing per-law CSVs in --output-dir."
        ),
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
    args = parser.parse_args(raw_argv)

    def _provided(option: str) -> bool:
        return any(
            token == option or token.startswith(option + "=")
            for token in raw_argv
        )

    args.max_steps_provided = _provided("--max-steps")
    args.conv_tol_provided = _provided("--conv-tol")

    if args.n_cases < 1:
        parser.error("--n-cases must be >= 1")
    if args.max_steps < 1:
        parser.error("--max-steps must be >= 1")
    if not math.isfinite(args.conv_tol) or args.conv_tol <= 0.0:
        parser.error("--conv-tol must be positive and finite")
    try:
        args.gammas = parse_gammas(args.gammas)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        resolve_laws(args.law)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main(
    argv: Sequence[str] | None = None,
) -> _gamma_sweep.GammaPostprocessResult:
    """Run the sweep (unless postprocess-only), aggregate, and plot."""
    args = parse_args(argv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    laws = resolve_laws(args.law)

    if not args.postprocess_only:
        if not args.cases.exists():
            print(f"Cases CSV not found: {args.cases}", file=sys.stderr)
            raise SystemExit(2)
        run_result = _gamma_sweep.run_gamma_sweep(
            args.cases,
            output_dir,
            gammas=args.gammas,
            laws=laws,
            n_cases=args.n_cases,
            max_steps=args.max_steps,
            conv_tol=args.conv_tol,
            resume=args.resume,
            verbose=True,
        )
        print(
            f"Gamma sweep run summary: laws={run_result.laws} "
            f"gammas={run_result.gammas} "
            f"cases={run_result.n_cases_selected} "
            f"max_steps={run_result.max_steps} "
            f"conv_tol={run_result.conv_tol:g} "
            f"elapsed={run_result.elapsed_s:.2f}s -> {output_dir}",
            flush=True,
        )
        summary_max_steps: int | None = args.max_steps
        summary_conv_tol: float | None = args.conv_tol
    else:
        # Only forward values explicitly supplied on the command line so
        # omitted settings fall back to metadata.json.
        summary_max_steps = (
            args.max_steps if args.max_steps_provided else None
        )
        summary_conv_tol = (
            args.conv_tol if args.conv_tol_provided else None
        )

    result = _gamma_sweep.postprocess_gamma_sweep(
        output_dir,
        laws=laws,
        max_steps=summary_max_steps,
        conv_tol=summary_conv_tol,
        make_plots=True,
        plot_percentiles=args.plot_percentiles,
    )
    print(result.summary_text, end="")
    print(f"Wrote {result.summary_csv_path}")
    print(f"Wrote {result.summary_txt_path}")
    print(f"Wrote {len(result.plot_paths)} PDFs to {output_dir}")
    return result


if __name__ == "__main__":
    main()
