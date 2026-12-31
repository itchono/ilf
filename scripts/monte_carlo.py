"""Monte Carlo simulation of impulsive CCM (ICCM) orbit transfers.

Ports the legacy ``scripts/monte_carlo_prev.py`` (old miro MCCM API) to the
current ilf discrete guidance simulator. Random state draws replicate the
legacy order and distributions so a given seed produces the same cases.
"""

import argparse
import csv
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ilf.converters import keplerian_to_cartesian
from ilf.guidance import ICCM
from ilf.nondim import MU_EARTH
from ilf.sim import propagate_discrete_guidance

LEGACY_CSV_COLUMNS = [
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
CSV_COLUMNS = [*LEGACY_CSV_COLUMNS, "converged", "final_clf"]


def generate_random_states(
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate random initial chaser and target Keplerian states.

    Draw order and distributions match ``scripts/monte_carlo_prev.py`` exactly.

    Parameters
    ----------
    rng : np.random.Generator
        Explicit random number generator (use ``np.random.default_rng(seed)``).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Chaser and target Keplerian elements ``[a, e, i, raan, argp, nu]`` with
        ``a`` in metres and angles in radians.
    """
    a_ch = rng.uniform(6900e3, 8000e3)
    a_tg = rng.uniform(6900e3, 8000e3)

    e_ch = rng.uniform(0, 0.03)
    e_tg = rng.uniform(0, 0.03)

    i_tg = rng.uniform(0, np.radians(90))
    i_ch = (i_tg + rng.uniform(-np.pi / 180, np.pi / 180)) % (np.pi / 2)

    raan_tg = rng.uniform(0, 2 * np.pi)
    raan_ch = (raan_tg + rng.uniform(-np.pi / 9, np.pi / 9)) % (2 * np.pi)

    argp_ch = rng.uniform(0, 2 * np.pi)
    argp_tg = rng.uniform(0, 2 * np.pi)

    nu_ch = rng.uniform(0, 2 * np.pi)
    nu_tg = rng.uniform(0, 2 * np.pi)

    chaser_state = np.array([a_ch, e_ch, i_ch, raan_ch, argp_ch, nu_ch])
    target_state = np.array([a_tg, e_tg, i_tg, raan_tg, argp_tg, nu_tg])
    return chaser_state, target_state


def run_sequence(
    guidance: ICCM,
    kep_ch: np.ndarray,
    kep_tg: np.ndarray,
    conv_tol: float = 1e-6,
    max_steps: int = 50,
) -> tuple[float, float, int, float, bool, float]:
    """
    Run one ICCM transfer from Keplerian chaser and target states.

    Parameters
    ----------
    guidance : ICCM
        Nondimensionalized ICCM guidance law (constructed once and reused).
    kep_ch : np.ndarray
        Chaser initial Keplerian elements ``[a, e, i, raan, argp, nu]``.
    kep_tg : np.ndarray
        Target Keplerian elements ``[a, e, i, raan, argp, nu]``.
    conv_tol : float
        CLF convergence tolerance.
    max_steps : int
        Maximum number of impulses.

    Returns
    -------
    tuple[float, float, int, float, bool, float]
        ``(total_dv, total_tof, num_steps, initial_lyapunov_value, converged,
        final_clf)`` with dimensional dv in m/s and tof in s.
    """
    cart_ch = keplerian_to_cartesian(kep_ch, MU_EARTH)
    cart_tg = keplerian_to_cartesian(kep_tg, MU_EARTH)

    impulses, clf_values = propagate_discrete_guidance(
        guidance=guidance,
        initial_state=cart_ch,
        target_state=cart_tg,
        conv_tol=conv_tol,
        max_steps=max_steps,
    )

    total_dv = float(np.sum(np.asarray(impulses.impulse_dvs)))
    impulse_times = np.asarray(impulses.impulse_times)
    total_tof = float(impulse_times[-1]) if impulse_times.size > 0 else 0.0
    num_steps = len(impulses)
    initial_lyapunov_value = float(clf_values[0])
    final_clf = float(clf_values[-1])
    converged = bool(final_clf < conv_tol)

    return (
        total_dv,
        total_tof,
        num_steps,
        initial_lyapunov_value,
        converged,
        final_clf,
    )


def build_row(
    kep_ch: np.ndarray,
    kep_tg: np.ndarray,
    metrics: tuple[float, float, int, float, bool, float] | None,
) -> list[float | int]:
    """
    Build a CSV row from states and metrics.

    If ``metrics`` is None (a failed case), metric columns are written as NaN
    with ``converged`` set to 0 so the row remains parseable.
    """
    state_values = [float(x) for x in kep_ch] + [float(x) for x in kep_tg]
    if metrics is None:
        return [*state_values, np.nan, np.nan, np.nan, np.nan, 0, np.nan]

    total_dv, total_tof, num_steps, initial_clf, converged, final_clf = metrics
    return [
        *state_values,
        total_dv,
        total_tof,
        int(num_steps),
        initial_clf,
        int(converged),
        final_clf,
    ]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Monte Carlo simulation of impulsive CCM (ICCM) transfers."
    )
    parser.add_argument(
        "--n-runs",
        type=int,
        default=2000,
        help="Number of random cases to simulate (default: 2000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=185217,
        help="Random seed for state generation (default: 185217).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("mc_results.csv"),
        help="Output CSV path (default: mc_results.csv).",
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
        "--gamma",
        type=float,
        default=200.0,
        help="Discrete guidance damping multiplier (default: 200.0).",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=1,
        help="Print progress every N cases (default: 1).",
    )
    args = parser.parse_args(argv)
    if args.n_runs < 0:
        parser.error("--n-runs must be non-negative")
    if args.max_steps < 1:
        parser.error("--max-steps must be at least 1")
    if args.checkpoint_every < 1:
        parser.error("--checkpoint-every must be at least 1")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    """Run the Monte Carlo simulation and write rows incrementally to CSV."""
    args = parse_args(argv)

    rng = np.random.default_rng(args.seed)
    guidance = ICCM(
        params={"k": 10, "kp": 100, "wp": 1, "rp_min": 6878e3},
        gamma=args.gamma,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    num_errors = 0
    num_converged = 0

    print(
        f"Starting Monte Carlo: n_runs={args.n_runs} seed={args.seed} "
        f"max_steps={args.max_steps} conv_tol={args.conv_tol} "
        f"gamma={args.gamma} -> {args.output}",
        flush=True,
    )

    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_COLUMNS)
        f.flush()

        for i in range(args.n_runs):
            case_start = time.perf_counter()
            kep_ch, kep_tg = generate_random_states(rng)
            metrics = None
            try:
                metrics = run_sequence(
                    guidance=guidance,
                    kep_ch=kep_ch,
                    kep_tg=kep_tg,
                    conv_tol=args.conv_tol,
                    max_steps=args.max_steps,
                )
            except Exception as exc:  # noqa: BLE001
                # Keep the run going when a single case fails.
                num_errors += 1
                print(
                    f"[{i + 1:5d}/{args.n_runs}] case failed: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
            else:
                num_converged += int(metrics[4])

            writer.writerow(build_row(kep_ch, kep_tg, metrics))
            f.flush()

            if (i + 1) % args.checkpoint_every == 0 or i + 1 == args.n_runs:
                case_dt = time.perf_counter() - case_start
                elapsed = time.perf_counter() - start
                if metrics is None:
                    print(
                        f"[{i + 1:5d}/{args.n_runs}] t={elapsed:7.1f}s "
                        f"dt={case_dt:6.3f}s status=error",
                        flush=True,
                    )
                else:
                    total_dv, _, num_steps, initial_clf, converged, final_clf = (
                        metrics
                    )
                    print(
                        f"[{i + 1:5d}/{args.n_runs}] t={elapsed:7.1f}s "
                        f"dt={case_dt:6.3f}s dv={total_dv:8.2f} m/s "
                        f"steps={num_steps:2d} clf0={initial_clf:.3e} "
                        f"clf_f={final_clf:.3e} converged={int(converged)}",
                        flush=True,
                    )

    elapsed = time.perf_counter() - start
    print(
        f"Finished {args.n_runs} cases in {elapsed:.1f}s "
        f"(converged={num_converged}, errors={num_errors}) -> {args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
