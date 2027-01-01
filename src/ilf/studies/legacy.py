"""Legacy (pre-wide) Monte Carlo sampling and row helpers.

The old campaign sampled narrow random states and wrote a 16- or 18-column
CSV. Those helpers are retained for backward-compatible postprocessing and
sampling tests; the reinterpreted campaign uses
:mod:`ilf.studies.cases` and :mod:`ilf.studies.mc` instead.
"""

from __future__ import annotations

import numpy as np

from ilf.converters import keplerian_to_cartesian
from ilf.guidance import ICCM
from ilf.nondim import MU_EARTH
from ilf.sim import propagate_discrete_guidance

LEGACY_SEED_DEFAULT = 185217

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
LEGACY_EXTENDED_CSV_COLUMNS = [*LEGACY_CSV_COLUMNS, "converged", "final_clf"]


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
        Target initial Keplerian elements ``[a, e, i, raan, argp, nu]``.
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


def build_legacy_row(
    kep_ch: np.ndarray,
    kep_tg: np.ndarray,
    metrics: tuple[float, float, int, float, bool, float] | None,
) -> list[float | int]:
    """
    Build an extended 18-column legacy CSV row from states and metrics.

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
