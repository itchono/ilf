"""Generalized Monte Carlo runner for impulsive Lyapunov guidance laws.

Runs ICCM, IQLaw, or ImpIlgen on a wide cases CSV (see
``scripts/generate_cases.py``), writing the wide CSV schema incrementally
with optional resume by ``(case_id, law, gamma)``. Legacy sampling helpers
live in :mod:`ilf.studies.legacy`.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from pathlib import Path

from ilf.studies.cases import load_cases
from ilf.studies.mc import (
    LAW_NAMES,
    parse_case_ids,
    resolve_gamma,
    run_campaign,
)


def _law_type(value: str) -> str:
    """Normalize a CLI law value."""
    key = value.strip().lower()
    if key not in LAW_NAMES:
        raise argparse.ArgumentTypeError(
            f"invalid law {value!r}; choose from {', '.join(LAW_NAMES)}"
        )
    return key


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments and resolve law-dependent defaults."""
    parser = argparse.ArgumentParser(
        description=(
            "Run a generalized wide-case Monte Carlo campaign for ICCM, "
            "IQLaw, or ImpIlgen."
        )
    )
    parser.add_argument(
        "--law",
        type=_law_type,
        default="iccm",
        help=f"Guidance law: {', '.join(LAW_NAMES)} (default: iccm).",
    )
    parser.add_argument(
        "--cases",
        type=Path,
        default=Path("results/cases_wide_10000.csv"),
        help=(
            "Wide cases CSV (default: results/cases_wide_10000.csv)."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output wide CSV path. Default: "
            "results/mc_wide/<law>_gamma<gamma>.csv."
        ),
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=None,
        help=(
            "Discrete guidance damping multiplier. Defaults per law: "
            "ICCM 200, IQLaw 100, ImpIlgen 50."
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip completed (case_id, law, gamma) rows and append new rows.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=50,
        help="Maximum impulses per case (default: 50).",
    )
    parser.add_argument(
        "--conv-tol",
        type=float,
        default=1e-6,
        help="CLF convergence tolerance (default: 1e-6).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Run only the first N selected cases (optional).",
    )
    parser.add_argument(
        "--case-ids",
        type=str,
        default=None,
        help="Comma/space-separated case IDs to run (optional).",
    )
    args = parser.parse_args(argv)

    if args.max_steps < 1:
        parser.error("--max-steps must be >= 1")
    if not math.isfinite(args.conv_tol) or args.conv_tol <= 0.0:
        parser.error("--conv-tol must be positive and finite")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be >= 1")
    try:
        args.gamma = resolve_gamma(args.law, args.gamma)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        args.case_ids = parse_case_ids(args.case_ids)
    except ValueError as exc:
        parser.error(str(exc))
    if args.output is None:
        args.output = (
            Path("results/mc_wide") / f"{args.law}_gamma{args.gamma:g}.csv"
        )
    return args


def main(argv: Sequence[str] | None = None) -> None:
    """Run the campaign CLI and print a concise summary."""
    args = parse_args(argv)
    if not args.cases.exists():
        print(f"Cases CSV not found: {args.cases}", file=sys.stderr)
        raise SystemExit(2)
    cases_data = load_cases(args.cases)
    summary = run_campaign(
        cases_data,
        args.output,
        law=args.law,
        gamma=args.gamma,
        resume=args.resume,
        max_steps=args.max_steps,
        conv_tol=args.conv_tol,
        limit=args.limit,
        case_ids=args.case_ids,
        verbose=True,
    )
    print(
        f"Campaign summary: law={summary.law} gamma={summary.gamma:g} "
        f"selected={summary.n_selected}/{summary.n_total_cases} "
        f"written={summary.n_written} skipped={summary.n_skipped} "
        f"statuses={summary.status_counts} elapsed={summary.elapsed_s:.2f}s"
    )


if __name__ == "__main__":
    main()
