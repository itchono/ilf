"""Generate E2 Monte Carlo estimator/CLF paper figures.

Reads a wide E2 campaign (default: ``results/mc_wide_g100_s200/`` with
``all_laws.csv`` or per-law CSVs) and writes under ``--output-dir``
(default: ``results/paper_assets/e2``):

- Per law (``iccm``, ``iqlaw``, ``impilgen``) and column, 3.5x2.5 in PDFs:
  ``mc_<law>_clf_dv.pdf`` (initial CLF vs total delta-v),
  ``mc_<law>_est_vs_actual.pdf`` (Q-law estimated vs actual delta-v), and
  ``mc_<law>_logratio.pdf`` (log-ratio histogram with normal fit).
- ``mc_grid.pdf``: combined 3x3 grid with row/column labels.

All panels use converged rows, explicit law colors (IMCCM tab:blue, IQ-law
tab:orange, IM-Ilgen tab:green), robust 0.5-99.5 percentile bounds with
clipped-count annotations, and no titles.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from ilf.plotting import DEFAULT_PLOT_PERCENTILES, parse_percentiles
from ilf.studies import mc_paper

DEFAULT_INPUT_DIR = Path("results/mc_wide_g100_s200")
DEFAULT_OUTPUT_DIR = Path("results/paper_assets/e2")


def _percentiles_arg(value: str) -> tuple[float, float]:
    """Parse a ``lower,upper`` percentile pair for argparse."""
    try:
        return parse_percentiles(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse and validate command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Generate E2 estimator/CLF paper figures from an existing wide "
            "Monte Carlo campaign."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=(
            "Campaign directory (with all_laws.csv or per-law CSVs) or "
            f"combined CSV (default: {DEFAULT_INPUT_DIR})."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for E2 PDFs (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--plot-percentiles",
        type=_percentiles_arg,
        default=DEFAULT_PLOT_PERCENTILES,
        metavar="LOWER,UPPER",
        help=(
            "Robust percentile bounds for panel axes "
            f"(default: {DEFAULT_PLOT_PERCENTILES[0]:g},"
            f"{DEFAULT_PLOT_PERCENTILES[1]:g})."
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict[str, object]:
    """Generate all E2 panel PDFs and the combined grid."""
    args = parse_args(argv)
    input_path = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    try:
        table = mc_paper.load_campaign_table(input_path)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2) from exc

    result = mc_paper.generate_e2_assets(
        table,
        output_dir,
        percentiles=args.plot_percentiles,
    )
    panel_paths = result["panel_paths"]
    stats = result["estimator_stats"]
    figures: list[Path] = []
    for law in mc_paper.PAPER_LAW_ORDER:
        law_paths = panel_paths.get(law)
        if not law_paths:
            continue
        law_stats = stats.get(law, {})
        n_text = int(law_stats.get("n_ratio", 0))
        for column in mc_paper.PANEL_COLUMNS:
            path = law_paths[column]
            figures.append(path)
            print(f"Wrote {path}")
        print(
            f"  {law}: converged ratio rows N={n_text}, "
            f"mu_g={law_stats.get('mu_g', float('nan')):.4f}, "
            f"GSD={law_stats.get('gsd', float('nan')):.4f}"
        )
    grid_path = result["grid_path"]
    figures.append(grid_path)
    print(f"Wrote {grid_path}")
    return {
        "input_path": input_path,
        "output_dir": output_dir,
        "figures": figures,
        "panel_paths": panel_paths,
        "grid_path": grid_path,
        "estimator_stats": stats,
    }


if __name__ == "__main__":
    main()
