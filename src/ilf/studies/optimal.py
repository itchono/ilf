"""Optimization of phase-free impulsive orbit-element-matching solutions.

This module implements the E9 study formulation comparing the IQ-law
impulsive transfer with optimized impulsive solutions using the same number
of impulse slots ``N``.  The feasible-iterate parameterization is adapted from
the author's ``miro`` reference package
(``miro/optimization.py``: ``rendezvous_plan``, ``unmarshal_x``,
``optimization_objective``, ``optimization_constraints``,
``optimization_bounds``, and ``optimize_rendezvous_plan``).  The code is
ported here with attribution and modified for phase-free orbit matching:

- The target is the five modified equinoctial elements ``(a, f, g, h, k)``;
  the final true longitude ``L_f`` is a free optimization variable because
  the target phase is not constrained.
- The first ``N - 2`` impulses are free variables.  The last two impulses are
  determined by a Lambert transfer from the coast state at the ``(N - 1)``-th
  impulse epoch to the target position at ``L_f``, followed by a velocity
  match at the final epoch.
- Lambert feasibility is checked by propagating the transfer leg and
  requiring the relative position residual to be below
  ``problem.lambert_residual_tol``.
- All internal states, times, and delta-vs use ILF canonical units
  (``LU``, ``TU``, dimensionless velocity ``LU / TU``, ``mu = 1``).

The optimization variable has length ``4N - 5``::

    x = [dt_1, ..., dt_N, dv_1 (3), ..., dv_{N-2} (3), L_f]

where ``dt_i = t_i - t_{i-1}`` with ``t_0 = 0``.  Invalid or non-finite
evaluations return the penalty value ``problem.penalty`` (``1e9`` by
default), matching the feasible-iterate strategy used by ``miro``.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp
import numpy as np
from scipy.optimize import (
    Bounds,
    LinearConstraint,
    OptimizeResult,
    differential_evolution,
    minimize,
)

from ilf.converters import cartesian_to_mee, mee_to_cartesian
from ilf.lambert import solve_lambert
from ilf.nondim import LU, TU
from ilf.orbit import propagate_lagrange

# Canonical-to-SI conversion factors for the Earth scaling used by ILF.
LENGTH_UNIT = float(LU)
TIME_UNIT = float(TU)
VELOCITY_UNIT = float(LU / TU)
EARTH_RADIUS_KM = LENGTH_UNIT / 1000.0

DEFAULT_N_IMPULSES = 5
DEFAULT_MAX_DV_PER_IMPULSE_MS = 1200.0
DEFAULT_MAX_DV_PER_IMPULSE = DEFAULT_MAX_DV_PER_IMPULSE_MS / VELOCITY_UNIT
DEFAULT_LAMBERT_RESIDUAL_TOL = 1e-6
DEFAULT_PENALTY = 1e9
SLSQP_DEFAULT_MAXITER = 300
SLSQP_DEFAULT_FTOL = 1e-10
DE_DEFAULT_MAXITER = 100
DE_DEFAULT_POPSIZE = 64
DE_DEFAULT_SEED = 0
DE_DEFAULT_WORKERS = 1

_SPACECRAFT_STATE_DIM = 6
_TARGET_MEE_DIM = 5
_MIN_LAMBERT_SEGMENT = 1e-12


@dataclass(frozen=True)
class OrbitMatchingProblem:
    """Canonical phase-free impulsive orbit-element-matching problem.

    Parameters
    ----------
    initial_cart : numpy.ndarray
        Initial chaser Cartesian state ``[r, v]`` in canonical units
        (``[LU, LU/TU]``), shape ``(6,)``.
    target_mee : numpy.ndarray
        Target MEE elements ``[a, f, g, h, k]`` in canonical units (``a`` in
        ``LU``), shape ``(5,)``.  The target true longitude is free.
    t_max : float
        Upper bound on the total time of flight in canonical time units.
    n_impulses : int, optional
        Number of impulse slots ``N >= 2``.  Default is 5, matching the
        IQ-law paper-case impulse count.
    max_dv_per_impulse : float, optional
        Bound on each free delta-v component in canonical velocity units.
        Default corresponds to ``1200 m/s`` per component.  The final two
        Lambert/velocity-match impulses are not bounded by this value.
    mu : float, optional
        Gravitational parameter in canonical units.  Must be ``1.0`` because
        the canonical Lagrange propagator assumes ``mu = 1``.
    lambert_residual_tol : float, optional
        Maximum relative position residual for a valid Lambert leg.  Default
        is ``1e-6``.
    penalty : float, optional
        Objective value returned for invalid or non-finite evaluations.
        Default is ``1e9``.
    """

    initial_cart: np.ndarray
    target_mee: np.ndarray
    t_max: float
    n_impulses: int = DEFAULT_N_IMPULSES
    max_dv_per_impulse: float = DEFAULT_MAX_DV_PER_IMPULSE
    mu: float = 1.0
    lambert_residual_tol: float = DEFAULT_LAMBERT_RESIDUAL_TOL
    penalty: float = DEFAULT_PENALTY

    def __post_init__(self) -> None:
        """Validate fields and defensively copy array inputs."""
        initial = np.array(self.initial_cart, dtype=float, copy=True)
        target = np.array(self.target_mee, dtype=float, copy=True)
        if initial.shape != (_SPACECRAFT_STATE_DIM,):
            raise ValueError(
                f"initial_cart must have shape ({_SPACECRAFT_STATE_DIM},)."
            )
        if target.shape != (_TARGET_MEE_DIM,):
            raise ValueError(
                f"target_mee must have shape ({_TARGET_MEE_DIM},)."
            )
        if not np.all(np.isfinite(initial)):
            raise ValueError("initial_cart must contain only finite values.")
        if not np.all(np.isfinite(target)):
            raise ValueError("target_mee must contain only finite values.")
        if target[0] <= 0.0:
            raise ValueError("target_mee semi-major axis must be positive.")
        if target[1] ** 2 + target[2] ** 2 >= 1.0:
            raise ValueError(
                "target_mee eccentricity (f^2 + g^2) must be below 1."
            )
        if not isinstance(self.n_impulses, (int, np.integer)):
            raise TypeError("n_impulses must be an integer.")
        n_impulses = int(self.n_impulses)
        if n_impulses < 2:
            raise ValueError("n_impulses must be >= 2.")
        if not math.isfinite(float(self.t_max)) or self.t_max <= 0.0:
            raise ValueError("t_max must be positive and finite.")
        if (
            not math.isfinite(float(self.max_dv_per_impulse))
            or self.max_dv_per_impulse <= 0.0
        ):
            raise ValueError(
                "max_dv_per_impulse must be positive and finite."
            )
        if not math.isfinite(float(self.mu)) or not math.isclose(
            float(self.mu), 1.0, rel_tol=0.0, abs_tol=1e-12
        ):
            raise ValueError("mu must be 1.0 in canonical units.")
        if (
            not math.isfinite(float(self.lambert_residual_tol))
            or self.lambert_residual_tol <= 0.0
        ):
            raise ValueError(
                "lambert_residual_tol must be positive and finite."
            )
        if not math.isfinite(float(self.penalty)) or self.penalty <= 0.0:
            raise ValueError("penalty must be positive and finite.")

        object.__setattr__(self, "initial_cart", initial)
        object.__setattr__(self, "target_mee", target)
        object.__setattr__(self, "n_impulses", n_impulses)
        object.__setattr__(self, "t_max", float(self.t_max))
        object.__setattr__(
            self, "max_dv_per_impulse", float(self.max_dv_per_impulse)
        )
        object.__setattr__(self, "mu", float(self.mu))
        object.__setattr__(
            self, "lambert_residual_tol", float(self.lambert_residual_tol)
        )
        object.__setattr__(self, "penalty", float(self.penalty))

    @property
    def n_variables(self) -> int:
        """Number of optimization variables ``4N - 5``."""
        return 4 * self.n_impulses - 5

    def target_cartesian(
        self, final_true_longitude: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return target position and velocity in canonical Cartesian form."""
        lf = float(final_true_longitude)
        if not math.isfinite(lf):
            raise ValueError("final_true_longitude must be finite.")
        mee = jnp.asarray(
            np.concatenate([self.target_mee, np.array([lf], dtype=float)])
        )
        cart = np.asarray(mee_to_cartesian(mee, self.mu), dtype=float)
        return cart[:3].copy(), cart[3:].copy()


@dataclass(frozen=True)
class OrbitMatchingPlan:
    """Completed exact-target impulse plan from the feasible iterate.

    Attributes
    ----------
    impulse_times : numpy.ndarray
        Impulse epochs in canonical time units, shape ``(N,)``.
    impulse_dvs : numpy.ndarray
        All ``N`` impulse delta-v vectors in canonical velocity units,
        shape ``(N, 3)``.
    final_true_longitude : float
        Free final true longitude used for the target state, in radians.
    lambert_residual : float
        Relative position residual of the validated Lambert leg, or ``NaN``
        when ``validate=False``.
    total_dv : float
        Total impulse magnitude in canonical velocity units.
    """

    impulse_times: np.ndarray
    impulse_dvs: np.ndarray
    final_true_longitude: float
    lambert_residual: float
    total_dv: float

    def __post_init__(self) -> None:
        """Copy arrays so plans do not alias caller or optimizer buffers."""
        object.__setattr__(
            self,
            "impulse_times",
            np.array(self.impulse_times, dtype=float, copy=True),
        )
        object.__setattr__(
            self,
            "impulse_dvs",
            np.array(self.impulse_dvs, dtype=float, copy=True),
        )
        object.__setattr__(
            self, "final_true_longitude", float(self.final_true_longitude)
        )
        object.__setattr__(
            self, "lambert_residual", float(self.lambert_residual)
        )
        object.__setattr__(self, "total_dv", float(self.total_dv))


@dataclass(frozen=True)
class OrbitMatchingSolution:
    """Reconstructed optimized solution and its evaluation metrics.

    Impulse times and delta-vs are returned in SI units (seconds and m/s);
    final MEE elements are canonical so that ``a`` is in ``LU`` and angles
    are radians.
    """

    x: np.ndarray
    n_impulses: int
    n_effective_impulses: int
    impulse_times_s: np.ndarray
    impulse_dvs_ms: np.ndarray
    impulse_magnitudes_ms: np.ndarray
    total_dv_ms: float
    total_tof_s: float
    total_tof_h: float
    max_impulse_dv_ms: float
    max_component_dv_ms: float
    final_true_longitude: float
    final_L_rad: float
    final_mee: np.ndarray
    target_mee: np.ndarray
    mee_element_errors: np.ndarray
    max_scaled_mee_error: float
    lambert_residual: float
    min_radius_km: float
    min_altitude_km: float

    def __post_init__(self) -> None:
        """Copy array fields for boundary isolation."""
        for name in (
            "x",
            "impulse_times_s",
            "impulse_dvs_ms",
            "impulse_magnitudes_ms",
            "final_mee",
            "target_mee",
            "mee_element_errors",
        ):
            object.__setattr__(
                self, name, np.array(getattr(self, name), dtype=float, copy=True)
            )
        object.__setattr__(self, "n_impulses", int(self.n_impulses))
        object.__setattr__(
            self, "n_effective_impulses", int(self.n_effective_impulses)
        )
        for name in (
            "total_dv_ms",
            "total_tof_s",
            "total_tof_h",
            "max_impulse_dv_ms",
            "max_component_dv_ms",
            "final_true_longitude",
            "final_L_rad",
            "max_scaled_mee_error",
            "lambert_residual",
            "min_radius_km",
            "min_altitude_km",
        ):
            object.__setattr__(self, name, float(getattr(self, name)))


@dataclass(frozen=True)
class OrbitMatchingDEResult:
    """Differential-evolution result with explicit SLSQP polish data.

    Attributes
    ----------
    raw : scipy.optimize.OptimizeResult
        Raw differential-evolution result (``polish=False``).
    polished : scipy.optimize.OptimizeResult or None
        SLSQP polish result started from ``raw.x`` with the same bounds and
        linear constraint, or ``None`` when polishing was disabled.
    bounds : scipy.optimize.Bounds
        Bounds used for both optimization stages.
    constraint : scipy.optimize.LinearConstraint
        Total-time linear constraint used for both stages.
    de_runtime_s : float
        Wall time of the raw differential-evolution stage in seconds.
    polish_runtime_s : float
        Wall time of the SLSQP polish stage in seconds.
    """

    raw: OptimizeResult
    polished: OptimizeResult | None
    bounds: Bounds
    constraint: LinearConstraint
    de_runtime_s: float
    polish_runtime_s: float

    @property
    def total_runtime_s(self) -> float:
        """Total wall time of DE and polish stages in seconds."""
        return float(self.de_runtime_s + self.polish_runtime_s)

    @property
    def polish_accepted(self) -> bool:
        """Whether the polish result improves on DE and is feasible."""
        if self.polished is None:
            return False
        return _accept_polish(
            self.raw, self.polished, self.bounds, self.constraint
        )

    @property
    def best(self) -> OptimizeResult:
        """Return the accepted polished result, or the raw DE result."""
        if self.polish_accepted:
            assert self.polished is not None
            return self.polished
        return self.raw


def dimensional_to_canonical_impulses(
    impulse_times_s: np.ndarray, impulse_dvs_ms: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Convert SI impulse times (s) and delta-vs (m/s) to canonical units."""
    times = np.asarray(impulse_times_s, dtype=float) / TIME_UNIT
    dvs = np.asarray(impulse_dvs_ms, dtype=float) / VELOCITY_UNIT
    return times, dvs


def canonical_to_dimensional_impulses(
    impulse_times: np.ndarray, impulse_dvs: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Convert canonical impulse times and delta-vs to SI (s, m/s)."""
    times_s = np.asarray(impulse_times, dtype=float) * TIME_UNIT
    dvs_ms = np.asarray(impulse_dvs, dtype=float) * VELOCITY_UNIT
    return times_s, dvs_ms


def unmarshal_x(
    x: np.ndarray, n_impulses: int
) -> tuple[np.ndarray, np.ndarray, float]:
    """Unmarshal an optimization vector into times, free delta-vs, and ``L_f``.

    Parameters
    ----------
    x : array-like
        Optimization vector of length ``4N - 5``.
    n_impulses : int
        Number of impulse slots ``N``.

    Returns
    -------
    impulse_times : numpy.ndarray
        Cumulative impulse times in canonical time units, shape ``(N,)``.
    nm2_impulse_dvs : numpy.ndarray
        Free delta-vs for the first ``N - 2`` impulses, shape ``(N - 2, 3)``.
    final_true_longitude : float
        Free final true longitude ``L_f`` in radians.

    Raises
    ------
    ValueError
        If ``n_impulses < 2`` or ``x`` has the wrong shape.
    """
    n = int(n_impulses)
    if n < 2:
        raise ValueError("n_impulses must be >= 2.")
    arr = np.asarray(x, dtype=float)
    expected = 4 * n - 5
    if arr.ndim != 1 or arr.size != expected:
        raise ValueError(
            f"x must be a 1D array of length {expected} for N={n}."
        )
    delta_times = arr[:n]
    impulse_times = np.cumsum(delta_times)
    free_dvs = arr[n : n + 3 * (n - 2)].reshape(n - 2, 3)
    final_true_longitude = float(arr[-1])
    return impulse_times, free_dvs, final_true_longitude


def marshal_x(
    impulse_times: np.ndarray,
    nm2_impulse_dvs: np.ndarray,
    final_true_longitude: float,
) -> np.ndarray:
    """Build an optimization vector from times, free delta-vs, and ``L_f``."""
    times = np.asarray(impulse_times, dtype=float)
    free_dvs = np.asarray(nm2_impulse_dvs, dtype=float)
    if times.ndim != 1 or times.size < 2:
        raise ValueError("impulse_times must be a 1D array with N >= 2.")
    n = times.size
    if free_dvs.shape != (n - 2, 3):
        raise ValueError(
            f"nm2_impulse_dvs must have shape ({n - 2}, 3)."
        )
    delta_times = np.diff(times, prepend=0.0)
    lf = float(final_true_longitude)
    if not math.isfinite(lf):
        raise ValueError("final_true_longitude must be finite.")
    return np.concatenate(
        [delta_times, free_dvs.ravel(), np.array([lf], dtype=float)]
    )


def _propagate_canonical(
    dt: float, r: np.ndarray, v: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate a canonical Cartesian state with the Lagrange solver."""
    r_next, v_next = propagate_lagrange(float(dt), r, v)
    return (
        np.asarray(r_next, dtype=float),
        np.asarray(v_next, dtype=float),
    )


def target_state(
    problem: OrbitMatchingProblem, final_true_longitude: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return target position and velocity for a given free ``L_f``."""
    return problem.target_cartesian(final_true_longitude)


def orbit_matching_plan(
    problem: OrbitMatchingProblem,
    impulse_times: np.ndarray,
    nm2_impulse_dvs: np.ndarray,
    final_true_longitude: float,
    *,
    validate: bool = True,
) -> OrbitMatchingPlan:
    """Complete a phase-free orbit-matching impulse plan.

    Propagates the initial state through the first ``N - 2`` free impulses
    and coasts to the ``(N - 1)``-th impulse epoch, solves Lambert's problem
    from that position to the target position at ``final_true_longitude``
    over the final segment, and appends the Lambert departure impulse and the
    terminal velocity-match impulse.

    Parameters
    ----------
    problem : OrbitMatchingProblem
        Canonical orbit-matching problem definition.
    impulse_times : array-like
        Non-decreasing impulse epochs in canonical time units, shape ``(N,)``.
    nm2_impulse_dvs : array-like
        Free delta-v vectors for the first ``N - 2`` impulses in canonical
        velocity units, shape ``(N - 2, 3)``.
    final_true_longitude : float
        Target true longitude ``L_f`` in radians (free phase variable).
    validate : bool, optional
        If ``True`` (default), propagate the Lambert leg and reject plans
        whose relative position residual exceeds
        ``problem.lambert_residual_tol``.

    Returns
    -------
    OrbitMatchingPlan
        Completed impulse plan with all ``N`` delta-v vectors and the
        Lambert residual.

    Raises
    ------
    ValueError
        If inputs are non-finite or malformed, impulse times decrease or are
        negative, the final Lambert segment is nonpositive, Lambert returns
        non-finite velocities, or validation fails.
    """
    n = problem.n_impulses
    times = np.asarray(impulse_times, dtype=float)
    free_dvs = np.asarray(nm2_impulse_dvs, dtype=float)
    lf = float(final_true_longitude)
    if times.shape != (n,):
        raise ValueError(f"impulse_times must have shape ({n},).")
    if free_dvs.shape != (n - 2, 3):
        raise ValueError(
            f"nm2_impulse_dvs must have shape ({n - 2}, 3)."
        )
    if (
        not np.all(np.isfinite(times))
        or not np.all(np.isfinite(free_dvs))
        or not math.isfinite(lf)
    ):
        raise ValueError(
            "impulse times, delta-vs, and L_f must be finite."
        )

    deltas = np.diff(times, prepend=0.0)
    if np.any(deltas < 0.0):
        raise ValueError(
            "impulse times must be non-decreasing with t_0 >= 0."
        )
    if times[-1] <= _MIN_LAMBERT_SEGMENT:
        raise ValueError("total time of flight must be positive.")
    dt_final = float(times[-1] - times[-2])
    if not math.isfinite(dt_final) or dt_final <= _MIN_LAMBERT_SEGMENT:
        raise ValueError(
            "final Lambert segment time of flight must be positive."
        )

    r = problem.initial_cart[:3].copy()
    v = problem.initial_cart[3:].copy()
    t_prev = 0.0
    for index in range(n - 2):
        dt = float(times[index] - t_prev)
        if dt > 0.0:
            r, v = _propagate_canonical(dt, r, v)
        v = v + free_dvs[index]
        t_prev = float(times[index])
    dt_depart = float(times[n - 2] - t_prev)
    if dt_depart > 0.0:
        r, v = _propagate_canonical(dt_depart, r, v)

    r_target, v_target = target_state(problem, lf)
    v_depart_jax, v_arrive_jax = solve_lambert(
        jnp.asarray(r),
        jnp.asarray(r_target),
        dt_final,
        problem.mu,
    )
    v_depart = np.asarray(v_depart_jax, dtype=float)
    v_arrive = np.asarray(v_arrive_jax, dtype=float)
    if (
        v_depart.shape != (3,)
        or v_arrive.shape != (3,)
        or not np.all(np.isfinite(v_depart))
        or not np.all(np.isfinite(v_arrive))
    ):
        raise ValueError("Lambert solver returned non-finite velocities.")

    dvs = np.vstack(
        [
            free_dvs,
            (v_depart - v).reshape(1, 3),
            (v_target - v_arrive).reshape(1, 3),
        ]
    )
    if not np.all(np.isfinite(dvs)):
        raise ValueError("completed impulse sequence is non-finite.")

    residual = float("nan")
    if validate:
        r_arrive, _ = _propagate_canonical(dt_final, r, v_depart)
        target_norm = float(np.linalg.norm(r_target))
        if target_norm <= 0.0 or not math.isfinite(target_norm):
            raise ValueError("target position norm is not positive/finite.")
        residual = float(
            np.linalg.norm(r_arrive - r_target) / target_norm
        )
        if (
            not math.isfinite(residual)
            or residual > problem.lambert_residual_tol
        ):
            raise ValueError(
                "Lambert leg propagation residual "
                f"{residual:.3e} exceeds tolerance "
                f"{problem.lambert_residual_tol:.3e}."
            )

    magnitudes = np.linalg.norm(dvs, axis=1)
    total_dv = float(np.sum(magnitudes))
    if not math.isfinite(total_dv) or not np.all(np.isfinite(magnitudes)):
        raise ValueError("total delta-v is non-finite.")
    return OrbitMatchingPlan(
        impulse_times=times,
        impulse_dvs=dvs,
        final_true_longitude=lf,
        lambert_residual=residual,
        total_dv=total_dv,
    )


def optimization_objective(
    x: np.ndarray, problem: OrbitMatchingProblem
) -> float:
    """Evaluate total delta-v for optimization vector ``x``.

    Invalid, non-finite, or Lambert-infeasible evaluations return
    ``problem.penalty`` instead of raising so derivative-free and SLSQP
    searches can step back into the feasible region.
    """
    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            times, free_dvs, final_l = unmarshal_x(x, problem.n_impulses)
            plan = orbit_matching_plan(
                problem, times, free_dvs, final_l, validate=True
            )
    except (ValueError, FloatingPointError, OverflowError):
        return float(problem.penalty)
    if not math.isfinite(plan.total_dv):
        return float(problem.penalty)
    return float(plan.total_dv)


def optimization_bounds(problem: OrbitMatchingProblem) -> Bounds:
    """Return variable bounds for ``[dt_1..dt_N, free dv, L_f]``."""
    n = problem.n_impulses
    lower = np.concatenate(
        [
            np.zeros(n, dtype=float),
            np.full(3 * (n - 2), -problem.max_dv_per_impulse, dtype=float),
            np.zeros(1, dtype=float),
        ]
    )
    upper = np.concatenate(
        [
            np.full(n, problem.t_max, dtype=float),
            np.full(3 * (n - 2), problem.max_dv_per_impulse, dtype=float),
            np.full(1, 2.0 * np.pi, dtype=float),
        ]
    )
    return Bounds(lower, upper)


def optimization_constraints(
    problem: OrbitMatchingProblem,
) -> LinearConstraint:
    """Return the total-time linear constraint ``sum(dt) <= t_max``."""
    matrix = np.zeros((1, problem.n_variables), dtype=float)
    matrix[0, : problem.n_impulses] = 1.0
    return LinearConstraint(matrix, -np.inf, problem.t_max)


def project_iqlaw_seed(
    problem: OrbitMatchingProblem,
    impulse_times: np.ndarray,
    impulse_dvs: np.ndarray,
    final_true_longitude: float,
) -> np.ndarray:
    """Project an IQ-law solution onto the feasible orbit-matching vector.

    Keeps all ``N`` IQ-law wait times and the first ``N - 2`` impulse delta-vs
    as free variables, uses ``final_true_longitude`` as ``L_f``, and lets
    :func:`orbit_matching_plan` replace the last two impulses with the exact
    Lambert/velocity-match pair.  All inputs are canonical.

    Parameters
    ----------
    problem : OrbitMatchingProblem
        Target problem with ``N`` impulse slots.
    impulse_times : array-like
        IQ-law impulse times in canonical time units, shape ``(N,)``.
    impulse_dvs : array-like
        IQ-law delta-v vectors in canonical velocity units, shape ``(N, 3)``.
    final_true_longitude : float
        IQ-law final true longitude in radians, used as free ``L_f``.

    Returns
    -------
    numpy.ndarray
        Projected optimization vector ``x`` of length ``4N - 5``.

    Raises
    ------
    ValueError
        If shapes are wrong, values are non-finite, or the projected plan is
        Lambert-infeasible.
    """
    times = np.asarray(impulse_times, dtype=float)
    dvs = np.asarray(impulse_dvs, dtype=float)
    n = problem.n_impulses
    if times.shape != (n,):
        raise ValueError(f"impulse_times must have shape ({n},).")
    if dvs.shape != (n, 3):
        raise ValueError(f"impulse_dvs must have shape ({n}, 3).")
    if not np.all(np.isfinite(times)) or not np.all(np.isfinite(dvs)):
        raise ValueError("impulse times and delta-vs must be finite.")
    x = marshal_x(times, dvs[: n - 2], final_true_longitude)
    projected_times, projected_free, projected_lf = unmarshal_x(x, n)
    orbit_matching_plan(
        problem,
        projected_times,
        projected_free,
        projected_lf,
        validate=True,
    )
    return x


def optimize_orbit_matching_slsqp(
    problem: OrbitMatchingProblem,
    x0: np.ndarray,
    *,
    maxiter: int = SLSQP_DEFAULT_MAXITER,
    ftol: float = SLSQP_DEFAULT_FTOL,
) -> OptimizeResult:
    """Optimize the orbit-matching vector with SLSQP from initial guess ``x0``."""
    x0_arr = np.asarray(x0, dtype=float)
    if x0_arr.shape != (problem.n_variables,):
        raise ValueError(
            f"x0 must have shape ({problem.n_variables},)."
        )
    if not np.all(np.isfinite(x0_arr)):
        raise ValueError("x0 must contain only finite values.")
    if not math.isfinite(float(ftol)) or ftol <= 0.0:
        raise ValueError("ftol must be positive and finite.")
    if int(maxiter) < 1:
        raise ValueError("maxiter must be >= 1.")
    return minimize(
        optimization_objective,
        x0_arr,
        args=(problem,),
        method="SLSQP",
        bounds=optimization_bounds(problem),
        constraints=optimization_constraints(problem),
        options={
            "disp": False,
            "maxiter": int(maxiter),
            "ftol": float(ftol),
        },
    )


def _accept_polish(
    raw: OptimizeResult,
    polished: OptimizeResult,
    bounds: Bounds,
    constraint: LinearConstraint,
    *,
    constraint_tol: float = 1e-8,
) -> bool:
    """Return whether ``polished`` beats ``raw`` while remaining feasible."""
    if polished is None or not np.isfinite(polished.fun):
        return False
    if not np.isfinite(raw.fun) or not (polished.fun < raw.fun):
        return False
    if not bool(polished.success):
        return False
    x = np.asarray(polished.x, dtype=float)
    if not np.all(np.isfinite(x)):
        return False
    if not (
        np.all(x >= bounds.lb - 1e-12) and np.all(x <= bounds.ub + 1e-12)
    ):
        return False
    lower_residual, upper_residual = constraint.residual(x)
    lower_violation = float(np.max(-lower_residual, initial=0.0))
    upper_violation = float(np.max(-upper_residual, initial=0.0))
    return max(lower_violation, upper_violation) <= constraint_tol


def optimize_orbit_matching_de(
    problem: OrbitMatchingProblem,
    *,
    maxiter: int = DE_DEFAULT_MAXITER,
    popsize: int = DE_DEFAULT_POPSIZE,
    seed: int | None = DE_DEFAULT_SEED,
    workers: int = DE_DEFAULT_WORKERS,
    polish: bool = True,
    polish_maxiter: int = SLSQP_DEFAULT_MAXITER,
    polish_ftol: float = SLSQP_DEFAULT_FTOL,
) -> OrbitMatchingDEResult:
    """Optimize the orbit-matching vector with differential evolution.

    Follows the ``miro`` intended defaults (``init="sobol"``,
    ``popsize=64``, ``maxiter=100``, ``updating="deferred"``, and the scipy
    default strategy/mutation/recombination/tolerance) with single-process
    workers and a fixed RNG seed.  Because ``miro``'s custom polish callable
    did not reliably forward bounds/constraints across scipy versions, the
    raw DE stage runs with ``polish=False`` and an explicit SLSQP polish stage
    is then applied from the raw best point using the same bounds and linear
    constraint.

    Parameters
    ----------
    problem : OrbitMatchingProblem
        Canonical orbit-matching problem definition.
    maxiter : int, optional
        Maximum DE generations.  Default is 100.
    popsize : int, optional
        DE population multiplier (scipy population size is
        ``popsize * n_variables``).  Default is 64.
    seed : int or None, optional
        RNG seed passed as ``rng=seed`` to scipy.  Default is 0 for
        deterministic runs; ``None`` uses scipy's default randomness.
    workers : int, optional
        Number of DE workers.  Default is 1; negative values are rejected
        because JAX is not forked safely with ``workers=-1``.
    polish : bool, optional
        If ``True`` (default), run SLSQP polish from the raw DE best point.
    polish_maxiter : int, optional
        Maximum SLSQP iterations for the polish stage.  Default is 300.
    polish_ftol : float, optional
        SLSQP objective tolerance for the polish stage.  Default is
        ``1e-10``.

    Returns
    -------
    OrbitMatchingDEResult
        Container with the raw DE result, optional SLSQP polish result,
        shared bounds/constraint, and stage wall times.
    """
    if int(maxiter) < 1:
        raise ValueError("maxiter must be >= 1.")
    if int(popsize) < 1:
        raise ValueError("popsize must be >= 1.")
    if int(workers) < 1:
        raise ValueError(
            "workers must be >= 1 (do not use workers=-1 with JAX)."
        )
    if seed is not None and not isinstance(seed, (int, np.integer)):
        raise TypeError("seed must be an integer or None.")
    bounds = optimization_bounds(problem)
    constraint = optimization_constraints(problem)

    start = time.perf_counter()
    raw = differential_evolution(
        optimization_objective,
        bounds=bounds,
        args=(problem,),
        constraints=constraint,
        maxiter=int(maxiter),
        popsize=int(popsize),
        init="sobol",
        updating="deferred",
        polish=False,
        workers=int(workers),
        rng=seed,
    )
    de_runtime = time.perf_counter() - start

    polished: OptimizeResult | None = None
    polish_runtime = 0.0
    if polish:
        polish_start = time.perf_counter()
        polished = optimize_orbit_matching_slsqp(
            problem,
            raw.x,
            maxiter=polish_maxiter,
            ftol=polish_ftol,
        )
        polish_runtime = time.perf_counter() - polish_start

    return OrbitMatchingDEResult(
        raw=raw,
        polished=polished,
        bounds=bounds,
        constraint=constraint,
        de_runtime_s=float(de_runtime),
        polish_runtime_s=float(polish_runtime),
    )


def propagate_impulses(
    initial_cart: np.ndarray,
    impulse_times: np.ndarray,
    impulse_dvs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate a canonical state through an impulsive sequence.

    Parameters
    ----------
    initial_cart : array-like
        Initial Cartesian state in canonical units, shape ``(6,)``.
    impulse_times : array-like
        Non-decreasing impulse epochs in canonical time units, shape ``(N,)``.
    impulse_dvs : array-like
        Delta-v vectors in canonical velocity units, shape ``(N, 3)``.

    Returns
    -------
    r_final, v_final : numpy.ndarray
        Final position and velocity in canonical units, each shape ``(3,)``.
    """
    initial = np.asarray(initial_cart, dtype=float)
    times = np.asarray(impulse_times, dtype=float)
    dvs = np.asarray(impulse_dvs, dtype=float)
    if initial.shape != (_SPACECRAFT_STATE_DIM,):
        raise ValueError(
            f"initial_cart must have shape ({_SPACECRAFT_STATE_DIM},)."
        )
    if times.ndim != 1 or dvs.shape != (times.size, 3):
        raise ValueError(
            "impulse_times must be 1D and impulse_dvs must have shape "
            "(len(impulse_times), 3)."
        )
    if (
        not np.all(np.isfinite(initial))
        or not np.all(np.isfinite(times))
        or not np.all(np.isfinite(dvs))
    ):
        raise ValueError("initial state, times, and delta-vs must be finite.")
    if np.any(np.diff(times, prepend=0.0) < 0.0):
        raise ValueError(
            "impulse times must be non-decreasing with t_0 >= 0."
        )

    r = initial[:3].copy()
    v = initial[3:].copy()
    t_prev = 0.0
    for t_i, dv_i in zip(times, dvs, strict=True):
        dt = float(t_i) - t_prev
        if dt > 0.0:
            r, v = _propagate_canonical(dt, r, v)
        v = v + dv_i
        t_prev = float(t_i)
    return r, v


def minimum_radius_km(
    initial_cart: np.ndarray,
    impulse_times: np.ndarray,
    impulse_dvs: np.ndarray,
    *,
    samples_per_segment: int = 25,
) -> float:
    """Return minimum sampled geocentric radius along an impulse sequence.

    Each constant-velocity segment between impulses is sampled analytically
    with the Lagrange propagator using ``samples_per_segment`` sub-intervals
    (including segment endpoints).  The initial radius is always included.
    """
    if int(samples_per_segment) < 2:
        raise ValueError("samples_per_segment must be >= 2.")
    initial = np.asarray(initial_cart, dtype=float)
    times = np.asarray(impulse_times, dtype=float)
    dvs = np.asarray(impulse_dvs, dtype=float)
    if initial.shape != (_SPACECRAFT_STATE_DIM,):
        raise ValueError(
            f"initial_cart must have shape ({_SPACECRAFT_STATE_DIM},)."
        )
    if times.ndim != 1 or dvs.shape != (times.size, 3):
        raise ValueError(
            "impulse_times must be 1D and impulse_dvs must have shape "
            "(len(impulse_times), 3)."
        )
    if (
        not np.all(np.isfinite(initial))
        or not np.all(np.isfinite(times))
        or not np.all(np.isfinite(dvs))
    ):
        raise ValueError("initial state, times, and delta-vs must be finite.")
    if np.any(np.diff(times, prepend=0.0) < 0.0):
        raise ValueError(
            "impulse times must be non-decreasing with t_0 >= 0."
        )

    r = initial[:3].copy()
    v = initial[3:].copy()
    min_r = float(np.linalg.norm(r))
    t_prev = 0.0
    fractions = np.linspace(
        0.0, 1.0, int(samples_per_segment) + 1, dtype=float
    )[1:]
    for t_i, dv_i in zip(times, dvs, strict=True):
        dt = float(t_i) - t_prev
        if dt > 0.0:
            for fraction in fractions:
                r_sample, _ = _propagate_canonical(
                    dt * float(fraction), r, v
                )
                min_r = min(min_r, float(np.linalg.norm(r_sample)))
            r, v = _propagate_canonical(dt, r, v)
        v = v + dv_i
        t_prev = float(t_i)
    return float(min_r * LENGTH_UNIT / 1000.0)


def _normalized_mee_error(
    final_mee: np.ndarray, target_mee: np.ndarray
) -> np.ndarray:
    """Return ``[da/a_t, df, dg, dh, dk]`` for canonical MEE vectors."""
    final = np.asarray(final_mee, dtype=float)
    target = np.asarray(target_mee, dtype=float)
    if final.ndim != 1 or final.size < _TARGET_MEE_DIM:
        raise ValueError("final_mee must be a 1D array with >= 5 elements.")
    if target.ndim != 1 or target.size < _TARGET_MEE_DIM:
        raise ValueError("target_mee must be a 1D array with >= 5 elements.")
    if target[0] == 0.0 or not np.isfinite(target[0]):
        raise ValueError("target semi-major axis must be positive/finite.")
    error = np.empty(_TARGET_MEE_DIM, dtype=float)
    error[0] = (final[0] - target[0]) / target[0]
    error[1:] = final[1:5] - target[1:5]
    return error


def scaled_mee_error(
    final_mee: np.ndarray, target_mee: np.ndarray
) -> float:
    """Return ``e_max = max(|da|/a_t, |df|, |dg|, |dh|, |dk|)``."""
    error = _normalized_mee_error(final_mee, target_mee)
    return float(np.max(np.abs(error)))


def wrap_true_longitude(angle_rad: float) -> float:
    """Wrap a true-longitude angle in radians to ``[0, 2*pi)``."""
    value = float(angle_rad)
    if not math.isfinite(value):
        raise ValueError("angle_rad must be finite.")
    wrapped = float(np.mod(value, 2.0 * np.pi))
    if wrapped >= 2.0 * np.pi:
        wrapped = 0.0
    return wrapped


def reconstruct_solution(
    problem: OrbitMatchingProblem,
    x: np.ndarray,
    *,
    validate: bool = True,
    samples_per_segment: int = 25,
) -> OrbitMatchingSolution:
    """Reconstruct an optimization vector and compute its evaluation metrics.

    Parameters
    ----------
    problem : OrbitMatchingProblem
        Canonical orbit-matching problem definition.
    x : array-like
        Optimization vector of length ``4N - 5``.
    validate : bool, optional
        Forwarded to :func:`orbit_matching_plan` (default ``True``).
    samples_per_segment : int, optional
        Sampling density for the minimum-radius estimate.  Default is 25.

    Returns
    -------
    OrbitMatchingSolution
        Completed impulse sequence in SI units plus canonical final MEE
        state, normalized element errors, Lambert residual, effective impulse
        count, and minimum radius/altitude.

    Raises
    ------
    ValueError
        If ``x`` is invalid, the Lambert leg fails validation, or the
        reconstructed sequence is not finite.
    """
    x_arr = np.asarray(x, dtype=float)
    times, free_dvs, final_l = unmarshal_x(x_arr, problem.n_impulses)
    plan = orbit_matching_plan(
        problem, times, free_dvs, final_l, validate=validate
    )
    r_final, v_final = propagate_impulses(
        problem.initial_cart, plan.impulse_times, plan.impulse_dvs
    )
    final_cart = jnp.asarray(np.concatenate([r_final, v_final]))
    final_mee = np.asarray(
        cartesian_to_mee(final_cart, problem.mu), dtype=float
    )
    if not np.all(np.isfinite(final_mee)):
        raise ValueError("reconstructed final MEE elements are non-finite.")

    normalized_error = _normalized_mee_error(
        final_mee, problem.target_mee
    )
    max_scaled_error = float(np.max(np.abs(normalized_error)))
    times_s, dvs_ms = canonical_to_dimensional_impulses(
        plan.impulse_times, plan.impulse_dvs
    )
    magnitudes_ms = np.linalg.norm(dvs_ms, axis=1)
    total_dv_ms = float(np.sum(magnitudes_ms))
    total_tof_s = float(times_s[-1])
    min_radius_km = minimum_radius_km(
        problem.initial_cart,
        plan.impulse_times,
        plan.impulse_dvs,
        samples_per_segment=samples_per_segment,
    )
    return OrbitMatchingSolution(
        x=x_arr,
        n_impulses=problem.n_impulses,
        n_effective_impulses=int(np.sum(magnitudes_ms > 1.0)),
        impulse_times_s=times_s,
        impulse_dvs_ms=dvs_ms,
        impulse_magnitudes_ms=magnitudes_ms,
        total_dv_ms=total_dv_ms,
        total_tof_s=total_tof_s,
        total_tof_h=total_tof_s / 3600.0,
        max_impulse_dv_ms=float(np.max(magnitudes_ms)),
        max_component_dv_ms=float(np.max(np.abs(dvs_ms))),
        final_true_longitude=plan.final_true_longitude,
        final_L_rad=wrap_true_longitude(final_mee[5]),
        final_mee=final_mee,
        target_mee=problem.target_mee,
        mee_element_errors=normalized_error,
        max_scaled_mee_error=max_scaled_error,
        lambert_residual=plan.lambert_residual,
        min_radius_km=min_radius_km,
        min_altitude_km=min_radius_km - EARTH_RADIUS_KM,
    )


def solution_to_dict(solution: OrbitMatchingSolution) -> dict[str, Any]:
    """Return a JSON-friendly dictionary of solution fields and arrays."""
    return {
        "x": np.asarray(solution.x, dtype=float).tolist(),
        "n_impulses": int(solution.n_impulses),
        "n_effective_impulses": int(solution.n_effective_impulses),
        "impulse_times_s": np.asarray(
            solution.impulse_times_s, dtype=float
        ).tolist(),
        "impulse_dvs_ms": np.asarray(
            solution.impulse_dvs_ms, dtype=float
        ).tolist(),
        "impulse_magnitudes_ms": np.asarray(
            solution.impulse_magnitudes_ms, dtype=float
        ).tolist(),
        "total_dv_ms": float(solution.total_dv_ms),
        "total_tof_s": float(solution.total_tof_s),
        "total_tof_h": float(solution.total_tof_h),
        "max_impulse_dv_ms": float(solution.max_impulse_dv_ms),
        "max_component_dv_ms": float(solution.max_component_dv_ms),
        "final_true_longitude": float(solution.final_true_longitude),
        "final_L_rad": float(solution.final_L_rad),
        "final_mee": np.asarray(solution.final_mee, dtype=float).tolist(),
        "target_mee": np.asarray(solution.target_mee, dtype=float).tolist(),
        "mee_element_errors": np.asarray(
            solution.mee_element_errors, dtype=float
        ).tolist(),
        "max_scaled_mee_error": float(solution.max_scaled_mee_error),
        "lambert_residual": float(solution.lambert_residual),
        "min_radius_km": float(solution.min_radius_km),
        "min_altitude_km": float(solution.min_altitude_km),
    }


__all__ = [
    "DEFAULT_LAMBERT_RESIDUAL_TOL",
    "DEFAULT_MAX_DV_PER_IMPULSE",
    "DEFAULT_MAX_DV_PER_IMPULSE_MS",
    "DEFAULT_N_IMPULSES",
    "DEFAULT_PENALTY",
    "DE_DEFAULT_MAXITER",
    "DE_DEFAULT_POPSIZE",
    "DE_DEFAULT_SEED",
    "DE_DEFAULT_WORKERS",
    "EARTH_RADIUS_KM",
    "LENGTH_UNIT",
    "SLSQP_DEFAULT_FTOL",
    "SLSQP_DEFAULT_MAXITER",
    "TIME_UNIT",
    "VELOCITY_UNIT",
    "OrbitMatchingDEResult",
    "OrbitMatchingPlan",
    "OrbitMatchingProblem",
    "OrbitMatchingSolution",
    "canonical_to_dimensional_impulses",
    "dimensional_to_canonical_impulses",
    "marshal_x",
    "minimum_radius_km",
    "optimization_bounds",
    "optimization_constraints",
    "optimization_objective",
    "optimize_orbit_matching_de",
    "optimize_orbit_matching_slsqp",
    "orbit_matching_plan",
    "project_iqlaw_seed",
    "propagate_impulses",
    "reconstruct_solution",
    "scaled_mee_error",
    "solution_to_dict",
    "target_state",
    "unmarshal_x",
    "wrap_true_longitude",
]
