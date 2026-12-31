"""Postprocess Monte Carlo ICCM CSV results.

Reads either the legacy 16-column CSV or the extended 18-column CSV written by
``scripts/monte_carlo.py``, filters out failed / outlier runs, estimates the
Q-law delta-v to go for each run, prints summary statistics, and writes
``mc_results.pdf`` and ``mc_est.pdf`` next to the input CSV.

Ported from the postprocessing block of the legacy ``scripts/monte_carlo_prev.py``.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

import jax
import jax.numpy as jnp
from matplotlib import pyplot as plt

from ilf.converters import keplerian_to_mee
from ilf.guidance.qlaw import est_dv_go
from ilf.nondim import LU, TU, nondimensionalize_elements

LEGACY_COLUMNS = [
    "ch_a",
    "ch_e",
    "ch_i",
    "ch_raan",
    "ch_argp",
    "ch_nu",
    "tg_a",
    "tg_e",
    "tg_i",
    "tg_raan",
    "tg_argp",
    "tg_nu",
    "total_dv",
    "total_tof",
    "num_steps",
    "initial_lyapunov_value",
]
EXTENDED_COLUMNS = [*LEGACY_COLUMNS, "converged", "final_clf"]
REQUIRED_COLUMNS = LEGACY_COLUMNS


def parse_input_path(argv: Sequence[str] | None = None) -> Path:
    """Parse CLI arguments and return the input CSV path."""
    parser = argparse.ArgumentParser(
        description=(
            "Postprocess Monte Carlo ICCM CSV results: compute Q-law delta-v "
            "estimates, print summary statistics, and write mc_results.pdf and "
            "mc_est.pdf next to the input CSV."
        )
    )
    parser.add_argument("input", nargs="?", help="Input CSV path.")
    parser.add_argument(
        "--input",
        dest="input_option",
        help="Input CSV path (alternative to the positional argument).",
    )
    args = parser.parse_args(argv)
    if args.input is not None and args.input_option is not None:
        parser.error(
            "specify the input CSV either positionally or with --input, not both"
        )
    path = args.input_option if args.input_option is not None else args.input
    if path is None:
        parser.error("an input CSV path is required")
    return Path(path)


def column_indices(columns: list[str]) -> dict[str, int]:
    """Map column names to column indices."""
    return {name: i for i, name in enumerate(columns)}


def load_runs(path: Path) -> tuple[list[str], np.ndarray]:
    """
    Load a legacy or extended Monte Carlo CSV safely.

    The CSV header is expected to be uncommented (as written by the legacy
    ``np.savetxt`` call and ``scripts/monte_carlo.py``). Headerless files are
    also accepted when their column count identifies the layout.

    Parameters
    ----------
    path : Path
        Path to the CSV file.

    Returns
    -------
    tuple[list[str], np.ndarray]
        Column names and numeric data array with shape ``(N, n_columns)``.
    """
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
        missing = [c for c in REQUIRED_COLUMNS if c not in columns]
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
            f"{len(LEGACY_COLUMNS)} (legacy) or {len(EXTENDED_COLUMNS)} (extended)"
        )
    return columns, data


def select_valid_runs(
    columns: list[str], data: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Filter runs to finite rows with ``total_dv < 4000`` and initial CLF < 1.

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
    state_indices = [idx[c] for c in REQUIRED_COLUMNS[:12]]
    dv = data[:, idx["total_dv"]]
    v0 = data[:, idx["initial_lyapunov_value"]]
    finite = np.all(np.isfinite(data[:, state_indices]), axis=1)
    mask = finite & np.isfinite(dv) & np.isfinite(v0) & (dv < 4000) & (v0 < 1)
    return data[mask], mask


def estimate_dv_ms(ch_kep: np.ndarray, tg_kep: np.ndarray) -> np.ndarray:
    """
    Estimate Q-law delta-v to go for arrays of Keplerian states.

    Parameters
    ----------
    ch_kep : np.ndarray
        Chaser Keplerian states ``[a, e, i, raan, argp, nu]``, shape ``(N, 6)``,
        with ``a`` in metres.
    tg_kep : np.ndarray
        Target Keplerian states, shape ``(N, 6)``, with ``a`` in metres.

    Returns
    -------
    np.ndarray
        Estimated delta-v in m/s, shape ``(N,)``.
    """
    ch_kep = np.atleast_2d(np.asarray(ch_kep, dtype=float))
    tg_kep = np.atleast_2d(np.asarray(tg_kep, dtype=float))
    if ch_kep.shape[0] == 0:
        return np.empty(0, dtype=float)

    ch_mee = jax.vmap(keplerian_to_mee)(jnp.asarray(ch_kep))
    tg_mee = jax.vmap(keplerian_to_mee)(jnp.asarray(tg_kep))
    ch_mee_nd = jax.vmap(nondimensionalize_elements)(ch_mee)
    tg_mee_nd = jax.vmap(nondimensionalize_elements)(tg_mee)
    dv_nd = jax.vmap(est_dv_go)(ch_mee_nd, tg_mee_nd)
    return np.asarray(dv_nd, dtype=float) * (LU / float(TU))


def make_plots(
    data: np.ndarray,
    columns: list[str],
    dv_est: np.ndarray,
    out_dir: Path,
) -> tuple[Path, Path]:
    """
    Write ``mc_results.pdf`` and ``mc_est.pdf`` into ``out_dir``.

    Uses the non-interactive Agg backend and never calls ``plt.show()``.
    """
    idx = column_indices(columns)
    dv = data[:, idx["total_dv"]]
    v0 = data[:, idx["initial_lyapunov_value"]]

    plt.style.use("ilf.plotstyle")

    results_path = out_dir / "mc_results.pdf"
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    ax.hexbin(v0, dv, gridsize=50, cmap="Blues", bins="log", mincnt=1)
    ax.set_xlabel("Initial Nondimensional CLF Value")
    ax.set_ylabel(r"Total $\Delta v$ (m/s)")
    fig.colorbar(ax.collections[0], ax=ax, label="Counts")
    fig.savefig(results_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    est_path = out_dir / "mc_est.pdf"
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    ax.hexbin(dv_est, dv, gridsize=50, cmap="Blues", bins="log", mincnt=1)
    ax.set_xlabel(r"Actual $\Delta v$ (m/s)")
    ax.set_ylabel(r"Q-law Estimated $\Delta v$ (m/s)")
    fig.colorbar(ax.collections[0], ax=ax, label="Counts")
    fig.savefig(est_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return results_path, est_path


def main(argv: Sequence[str] | None = None) -> None:
    """Load CSV, print summary statistics, and write PDF figures."""
    input_path = parse_input_path(argv)
    columns, data = load_runs(input_path)
    print(f"Read {len(data)} runs from {input_path}")

    valid, _ = select_valid_runs(columns, data)
    print(
        f"Filtered to {len(valid)} runs "
        f"(total_dv < 4000 m/s, initial_lyapunov_value < 1, finite)"
    )
    if len(valid) == 0:
        print("No valid runs to postprocess; skipping statistics and plots")
        return

    idx = column_indices(columns)
    dv = valid[:, idx["total_dv"]]
    ch_cols = [idx[c] for c in REQUIRED_COLUMNS[:6]]
    tg_cols = [idx[c] for c in REQUIRED_COLUMNS[6:12]]
    dv_est = estimate_dv_ms(valid[:, ch_cols], valid[:, tg_cols])

    positive = dv > 0
    ratio = dv_est[positive] / dv[positive]
    ratio = ratio[np.isfinite(ratio)]
    print(f"N valid runs: {len(valid)}")
    if ratio.size > 0:
        print(f"Mean ratio of estimated to actual delta-v: {np.mean(ratio):.3f}")
        print(
            f"Geometric standard deviation (GSD): {np.exp(np.std(np.log(ratio))):.3f}"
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

    out_dir = input_path.parent
    results_path, est_path = make_plots(valid, columns, dv_est, out_dir)
    print(f"Wrote {results_path}")
    print(f"Wrote {est_path}")


if __name__ == "__main__":
    main()
