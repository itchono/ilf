"""Generate E3 gamma-tradeoff paper figures from gamma sweep results.

Reads ``summary.csv`` and ``gamma_iqlaw.csv`` from ``--input-dir``
(``results/mc_gamma`` by default) and writes under ``--output-dir``
(``results/paper_assets/e3`` by default):

- ``gamma_tradeoff.pdf``: 1x2 median + IQR curves for total ToF and delta-v
  versus gamma for IMCCM, IQ-law, and IM-Ilgen.
- ``gamma_iqlaw_scatter.pdf``: log-log total ToF versus delta-v for converged
  IQ-law runs, colored by ``log10(gamma)`` with the colorcet rainbow map and
  robust 0.5-99.5 percentile axis bounds with clipped-count annotation.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np

from ilf.plotting import DEFAULT_PLOT_PERCENTILES, parse_percentiles
from ilf.studies import gamma_sweep

DEFAULT_INPUT_DIR = Path("results/mc_gamma")
DEFAULT_OUTPUT_DIR = Path("results/paper_assets/e3")
SUMMARY_FILENAME = "summary.csv"
IQLAW_FILENAME = "gamma_iqlaw.csv"
TRADEOFF_FILENAME = "gamma_tradeoff.pdf"
SCATTER_FILENAME = "gamma_iqlaw_scatter.pdf"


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
            "Generate E3 gamma-tradeoff and IQ-law scatter paper figures "
            "from existing gamma sweep CSV outputs."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=(
            "Directory containing summary.csv and gamma_iqlaw.csv "
            f"(default: {DEFAULT_INPUT_DIR})."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for E3 PDFs (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--plot-percentiles",
        type=_percentiles_arg,
        default=DEFAULT_PLOT_PERCENTILES,
        metavar="LOWER,UPPER",
        help=(
            "Robust percentile bounds for the scatter axes "
            f"(default: {DEFAULT_PLOT_PERCENTILES[0]:g},"
            f"{DEFAULT_PLOT_PERCENTILES[1]:g})."
        ),
    )
    return parser.parse_args(argv)


def load_iqlaw_converged(
    path: str | Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load converged IQ-law rows as ``(gamma, total_tof_h, total_dv_ms)``.

    Parameters
    ----------
    path : str or Path
        Wide-schema ``gamma_iqlaw.csv`` file.

    Returns
    -------
    tuple of numpy.ndarray
        Finite positive arrays for gamma, total ToF in hours, and total
        delta-v in m/s among rows with ``status == "converged"``.
    """
    table = gamma_sweep.load_gamma_runs([Path(path)])
    mask = table.status == "converged"
    gammas = table.numeric("gamma")[mask]
    tof_h = table.numeric("total_tof")[mask] / 3600.0
    dv_ms = table.numeric("total_dv")[mask]
    valid = (
        np.isfinite(gammas)
        & (gammas > 0.0)
        & np.isfinite(tof_h)
        & (tof_h > 0.0)
        & np.isfinite(dv_ms)
        & (dv_ms > 0.0)
    )
    return gammas[valid], tof_h[valid], dv_ms[valid]


def main(argv: Sequence[str] | None = None) -> dict[str, object]:
    """Generate both E3 PDFs and return paths plus run counts."""
    args = parse_args(argv)
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    summary_path = input_dir / SUMMARY_FILENAME
    iqlaw_path = input_dir / IQLAW_FILENAME
    for path in (summary_path, iqlaw_path):
        if not path.exists():
            print(f"Missing input file: {path}", file=sys.stderr)
            raise SystemExit(2)

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = gamma_sweep.load_summary_csv(summary_path)
    tradeoff_path = output_dir / TRADEOFF_FILENAME
    gamma_sweep.build_gamma_tradeoff_figure(
        summary_rows, save_path=tradeoff_path
    )
    print(
        f"Wrote {tradeoff_path} "
        f"(summary rows={len(summary_rows)})"
    )

    gammas, tof_h, dv_ms = load_iqlaw_converged(iqlaw_path)
    scatter_path = output_dir / SCATTER_FILENAME
    gamma_sweep.build_gamma_iqlaw_scatter_figure(
        gammas,
        tof_h,
        dv_ms,
        percentiles=args.plot_percentiles,
        save_path=scatter_path,
    )
    print(
        f"Wrote {scatter_path} "
        f"(IQ-law converged N={gammas.size})"
    )
    return {
        "output_dir": output_dir,
        "gamma_tradeoff": tradeoff_path,
        "gamma_iqlaw_scatter": scatter_path,
        "n_summary_rows": len(summary_rows),
        "n_iqlaw_converged": int(gammas.size),
    }


if __name__ == "__main__":
    main()
