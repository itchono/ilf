"""Compute summary and estimator statistics for a wide Monte Carlo campaign.

Reads a combined wide campaign CSV (or a campaign directory with
``all_laws.csv`` or per-law ``<law>_gamma100.csv`` files) and writes into
``--output-dir`` (default: the input directory):

- ``summary.csv`` / ``summary.txt``: per-law status counts, success rate, and
  conditional converged plus finite-all quantiles for delta-v, time of flight,
  and impulse count.
- ``estimator_stats.csv``: per-law Q-law ``est_dv_go`` estimator statistics for
  converged rows (primary) and finite-all rows (reference).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

from ilf.studies import mc_paper

DEFAULT_INPUT_DIR = Path("results/mc_wide_g100_s200")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse and validate command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Compute per-law summary and Q-law estimator statistics for a "
            "wide Monte Carlo campaign."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=(
            "Campaign directory (with all_laws.csv or per-law CSVs) or a "
            f"combined wide CSV (default: {DEFAULT_INPUT_DIR})."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Directory for summary.csv, summary.txt, and estimator_stats.csv "
            "(default: the input directory)."
        ),
    )
    return parser.parse_args(argv)


def _campaign_settings(input_path: Path) -> dict[str, Any] | None:
    """Read summary settings from a sibling metadata.json when available."""
    metadata_path = (
        input_path / "metadata.json"
        if input_path.is_dir()
        else input_path.parent / "metadata.json"
    )
    if not metadata_path.exists():
        return None
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(metadata, dict):
        return None
    settings: dict[str, Any] = {}
    for key in (
        "cases_file",
        "seed",
        "n_cases",
        "gamma",
        "max_steps",
        "conv_tol",
    ):
        if key in metadata:
            settings[key] = metadata[key]
    if "n_cases" not in settings and "n_cases_selected" in metadata:
        settings["n_cases"] = metadata["n_cases_selected"]
    return settings or None


def _print_estimator_line(row: dict[str, Any]) -> None:
    """Print one concise estimator statistics line."""
    if math.isfinite(float(row.get("mu_g", math.nan))):
        mu_text = f"{row['mu_g']:.4f}"
    else:
        mu_text = "n/a"
    if math.isfinite(float(row.get("gsd", math.nan))):
        gsd_text = f"{row['gsd']:.4f}"
    else:
        gsd_text = "n/a"
    print(
        f"  {row['law']}: N_conv={row['n_converged']} "
        f"N_finite_all={row['n_finite_all']} "
        f"mu_g={mu_text} GSD={gsd_text}"
    )


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """Compute and write campaign summary and estimator statistics."""
    args = parse_args(argv)
    input_path = Path(args.input_dir)
    if args.output_dir is not None:
        output_dir = Path(args.output_dir)
    else:
        output_dir = input_path if input_path.is_dir() else input_path.parent
    try:
        table = mc_paper.load_campaign_table(input_path)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2) from exc

    output_dir.mkdir(parents=True, exist_ok=True)

    estimates = mc_paper.compute_estimates(table)
    summary_rows = mc_paper.compute_campaign_summary(table)
    estimator_rows = mc_paper.compute_estimator_stats(
        table, estimates=estimates
    )
    summary_csv_path = mc_paper.write_campaign_summary_csv(
        summary_rows, output_dir / mc_paper.SUMMARY_CSV_FILENAME
    )
    estimator_csv_path = mc_paper.write_estimator_stats_csv(
        estimator_rows, output_dir / mc_paper.ESTIMATOR_STATS_FILENAME
    )
    settings = _campaign_settings(input_path)
    summary_text = mc_paper.format_campaign_summary_text(
        summary_rows, estimator_rows, settings=settings
    )
    summary_txt_path = output_dir / mc_paper.SUMMARY_TXT_FILENAME
    summary_txt_path.write_text(summary_text, encoding="utf-8")

    print(f"Read {table.n} campaign rows from {input_path}")
    for row in summary_rows:
        rate = float(row["success_rate"])
        rate_text = f"{rate:.4f}" if math.isfinite(rate) else "n/a"
        print(
            f"  {row['law']}: N={row['n_total']} success_rate={rate_text} "
            f"(converged={row['n_converged']}, "
            f"max_steps={row['n_max_steps']}, "
            f"nonfinite={row['n_nonfinite']})"
        )
    print("Estimator statistics (converged primary, finite-all reference):")
    for row in estimator_rows:
        _print_estimator_line(row)
    print(f"Wrote {summary_csv_path}")
    print(f"Wrote {summary_txt_path}")
    print(f"Wrote {estimator_csv_path}")
    return {
        "input_path": input_path,
        "output_dir": output_dir,
        "summary_csv": summary_csv_path,
        "summary_txt": summary_txt_path,
        "estimator_stats_csv": estimator_csv_path,
        "summary_rows": summary_rows,
        "estimator_rows": estimator_rows,
    }


if __name__ == "__main__":
    main()
