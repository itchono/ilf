"""Generate wide Monte Carlo case CSV plus sidecar metadata (spec D15)."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from ilf.studies.cases import CASE_SEED_DEFAULT, write_cases


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Generate wide-baseline chaser/target Keplerian cases (CSV) and "
            "sidecar JSON metadata."
        )
    )
    parser.add_argument(
        "--n",
        type=int,
        default=10000,
        help="Number of cases to generate (default: 10000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=CASE_SEED_DEFAULT,
        help=f"Random seed (default: {CASE_SEED_DEFAULT}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/cases_wide_10000.csv"),
        help=(
            "Output CSV path; metadata is written as the sibling "
            "'<stem>.meta.json' (default: results/cases_wide_10000.csv)."
        ),
    )
    args = parser.parse_args(argv)
    if args.n < 1:
        parser.error("--n must be >= 1")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    """Generate and write cases with metadata."""
    args = parse_args(argv)
    csv_path, meta_path = write_cases(args.output, args.n, args.seed)
    print(
        f"Wrote {args.n} cases (seed={args.seed}) to {csv_path} "
        f"with metadata {meta_path}"
    )


if __name__ == "__main__":
    main()
