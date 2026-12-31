"""Continuous-thrust guidance simulator.

Integrates modified equinoctial element (MEE) dynamics

``x_dot = A(x) @ (u_thrust + u_j2) + b(x)``

with diffrax adaptive integration. The guidance law's state representation
(``cartesian``, ``kep``, or ``mee``) is converted from the internal canonical
MEE state on every right-hand-side evaluation. Inputs and outputs use
dimensional SI units at the boundary; the ODE itself runs in ILF canonical
units (``mu = 1``).

Notes
-----
- The thrust magnitude is constant (``max_accel`` in m/s^2); no mass model is
  included. The control stored in the trajectory is the commanded LVLH thrust
  acceleration ``u_thrust`` in m/s^2, excluding the J2 perturbation.
- The target state is held fixed unless ``propagate_target=True``, in which
  case it passively follows two-body + J2 dynamics.
- ``total_dv`` and ``thrust_duration`` are trapezoidal integrals over the saved
  adaptive step points (or the user-supplied ``t_eval`` samples). For smooth
  controls this is accurate to the integration tolerance, but it is a
  quadrature approximation rather than a dense-output integral.
- ``thrust_duration`` is the effective full-throttle duration
  ``integral(||u_thrust|| / max_accel) dt``; it equals elapsed time while the
  control has unit magnitude.
- The convergence event is a boolean diffrax event evaluated at accepted step
  endpoints; initial convergence is checked separately before solving and
  returns a single-point trajectory. The step endpoint that first satisfies
  ``clf <= conv_tol`` is saved as the final trajectory sample.
- ``QLawDef`` contains a deadband indicator built with ``jnp.where``. For a
  zero deadband the indicator is effectively non-differentiable already
  (JAX assigns zero derivative to the boolean condition), so the law is used
  without modification. The discontinuity at exact element equality remains
  documented; use nonzero deadbands if chattering suppression is desired.
"""

from dataclasses import dataclass
from typing import Any

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np

import ilf.nondim as nd

from ..guidance.framework import ContinuousGuidance
from ..gve import gve_mee
from ..j2 import J2_EARTH, mee_j2_lvlh
from ..states import (
    dimensionalize_state,
    from_mee,
    nondimensionalize_state,
    to_mee,
)
from ..trajectory import Trajectory

_ACCEL_SCALE = nd.LU / nd.TU**2  # m/s^2 per canonical acceleration unit

_SOLVERS = {
    "Tsit5": dfx.Tsit5,
    "Dopri5": dfx.Dopri5,
    "Dopri8": dfx.Dopri8,
    "Bosh3": dfx.Bosh3,
}

_RESULT_MAX_TIME = 0
_RESULT_CONVERGED = 1
_RESULT_MAX_STEPS = 2
_RESULT_NONFINITE = 3
_RESULT_SOLVER_FAILED = 4

_RESULT_NAMES = {
    _RESULT_MAX_TIME: "max_time",
    _RESULT_CONVERGED: "converged",
    _RESULT_MAX_STEPS: "max_steps",
    _RESULT_NONFINITE: "nonfinite",
    _RESULT_SOLVER_FAILED: "solver_failed",
}


@dataclass
class ContinuousResult:
    """
    Result of a continuous-thrust guidance simulation.

    Attributes
    ----------
    trajectory : Trajectory
        Chaser trajectory in SI units. States are modified equinoctial elements
        ``[a, f, g, h, k, L]`` with ``a`` in metres and angles in radians.
        Controls are LVLH thrust accelerations in m/s^2 with
        ``control_type="accel_lvlh"``.
    target_trajectory : Trajectory
        Target trajectory in SI MEE units sampled at the same times (constant
        when ``propagate_target=False``).
    clf_values : np.ndarray
        Guidance CLF values at the trajectory sample times.
    converged : bool
        True when the simulation stopped because ``clf <= conv_tol``.
    status : str
        One of ``"converged"``, ``"max_time"``, ``"max_steps"``,
        ``"nonfinite"``, or ``"solver_failed"``.
    final_clf : float
        CLF at the final trajectory sample.
    total_dv : float
        Integrated thrust delta-v in m/s (trapezoidal quadrature over saved
        controls).
    thrust_duration : float
        Effective full-throttle duration in seconds.
    n_steps : int
        Total diffrax solver steps (accepted plus rejected).
    n_accepted_steps : int
        Accepted solver steps.
    n_rejected_steps : int
        Rejected solver steps.
    metadata : dict[str, Any]
        Run settings and diagnostics (guidance parameters, tolerances, J2 and
        target-propagation flags).
    solver_stats : dict[str, Any]
        Raw solver statistics dictionary (integer counts).
    """

    trajectory: Trajectory
    target_trajectory: Trajectory
    clf_values: np.ndarray
    converged: bool
    status: str
    final_clf: float
    total_dv: float
    thrust_duration: float
    n_steps: int
    n_accepted_steps: int
    n_rejected_steps: int
    metadata: dict[str, Any]
    solver_stats: dict[str, Any]

    @property
    def initial_clf(self) -> float:
        """CLF at the initial sample."""
        return float(self.clf_values[0])

    @property
    def total_tof(self) -> float:
        """Elapsed time of the trajectory in seconds."""
        return float(self.trajectory.total_tof)

    @property
    def final_state(self) -> np.ndarray:
        """Final chaser state (SI MEE) as a copy."""
        return self.trajectory.states[-1].copy()

    @property
    def final_target_state(self) -> np.ndarray:
        """Final target state (SI MEE) as a copy."""
        return self.target_trajectory.states[-1].copy()


def _law_state(mee: jax.Array, state_type: str) -> jax.Array:
    """Convert canonical MEE to the guidance law's state representation."""
    if state_type == "mee":
        return mee
    if state_type == "kep":
        return from_mee(mee, "kep")
    if state_type == "cartesian":
        return from_mee(mee, "cartesian", mu=1.0)
    raise ValueError(
        f"Unknown guidance state_type {state_type!r}; expected "
        "'cartesian', 'kep', or 'mee'."
    )


def _clf_from_mee(
    guidance: ContinuousGuidance, chaser_mee: jax.Array, target_mee: jax.Array
) -> jax.Array:
    """Evaluate the guidance CLF at canonical MEE chaser/target states."""
    state_type = guidance.state_type
    law_chaser = _law_state(chaser_mee, state_type)
    law_target = _law_state(target_mee, state_type)
    return guidance.clf(law_chaser, law_target)


def _dimensional_to_canonical_mee(
    state: jax.Array, state_type: str
) -> jax.Array:
    """Convert a dimensional state to canonical MEE (``mu = 1``)."""
    state_array = jnp.asarray(state, dtype=float)
    if state_array.shape != (6,):
        raise ValueError("State vectors must have shape (6,).")
    if not bool(jnp.all(jnp.isfinite(state_array))):
        raise ValueError("State vectors must be finite.")
    state_nd = nondimensionalize_state(state_array, state_type)
    return to_mee(state_nd, state_type, mu=1.0)


def _validate_orbit_mee(mee: jax.Array, name: str) -> None:
    """Validate that an MEE state describes a bound elliptic orbit."""
    a = float(mee[0])
    e_sq = float(mee[1] ** 2 + mee[2] ** 2)
    if not np.isfinite(a) or a <= 0.0:
        raise ValueError(f"{name} semi-major axis must be positive and finite.")
    if not np.isfinite(e_sq) or e_sq >= 1.0:
        raise ValueError(
            f"{name} eccentricity must be below 1 for MEE dynamics (got "
            f"e^2 = {e_sq:.6g})."
        )


def _parse_t_eval(t_eval: Any, max_time_s: float) -> np.ndarray | None:
    """Validate dimensional ``t_eval`` samples and include t=0 if needed."""
    if t_eval is None:
        return None
    times = np.atleast_1d(np.asarray(t_eval, dtype=float))
    if times.ndim != 1 or times.size == 0:
        raise ValueError("t_eval must be a non-empty 1D array of times in seconds.")
    if not np.all(np.isfinite(times)):
        raise ValueError("t_eval must be finite.")
    if np.any(times < 0.0):
        raise ValueError("t_eval times must be >= 0.")
    if np.any(times > max_time_s * (1.0 + 1e-12)):
        raise ValueError("t_eval times must not exceed max_time.")
    if times.size > 1 and np.any(np.diff(times) <= 0.0):
        raise ValueError("t_eval must be strictly increasing.")
    if times[0] > 0.0:
        times = np.concatenate([[0.0], times])
    return times


def _trapezoid(values: np.ndarray, times: np.ndarray) -> float:
    """Trapezoidal integral, returning zero for fewer than two samples."""
    if times.size < 2:
        return 0.0
    return float(np.trapezoid(values, times))


def _trim_saved_samples(
    ts: np.ndarray,
    chaser: np.ndarray,
    target: np.ndarray,
    control: np.ndarray,
    clf: np.ndarray,
    result_code: int,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int
]:
    """
    Trim diffrax padding and flag genuine nonfinite saved rows.

    Diffrax pads ``SaveAt`` outputs with ``inf`` timestamps and values, and
    its event handling replaces post-event samples with ``inf``. Those rows
    are expected padding and do not change the solver status. A row with a
    finite (or NaN) timestamp but a non-finite state/control/CLF is a genuine
    nonfinite output: it is trimmed and forces ``_RESULT_NONFINITE``.
    """
    ts_arr = np.asarray(ts, dtype=float)
    chaser_arr = np.asarray(chaser, dtype=float)
    target_arr = np.asarray(target, dtype=float)
    control_arr = np.asarray(control, dtype=float)
    clf_arr = np.asarray(clf, dtype=float)

    rows_finite = (
        np.isfinite(ts_arr)
        & np.all(np.isfinite(chaser_arr), axis=1)
        & np.all(np.isfinite(target_arr), axis=1)
        & np.all(np.isfinite(control_arr), axis=1)
        & np.isfinite(clf_arr)
    )
    padding_rows = np.isinf(ts_arr) & (ts_arr > 0.0)
    genuine_nonfinite = (~rows_finite) & (~padding_rows)
    if np.any(genuine_nonfinite):
        result_code = _RESULT_NONFINITE

    bad_indices = np.flatnonzero(~rows_finite)
    stop = int(bad_indices[0]) if bad_indices.size else ts_arr.size
    if stop == 0:
        empty_state = np.empty((0, 6), dtype=float)
        return (
            np.empty((0,), dtype=float),
            empty_state,
            empty_state,
            np.empty((0, 3), dtype=float),
            np.empty((0,), dtype=float),
            result_code,
        )
    return (
        ts_arr[:stop],
        chaser_arr[:stop],
        target_arr[:stop],
        control_arr[:stop],
        clf_arr[:stop],
        result_code,
    )


def _make_result_metadata(
    guidance: ContinuousGuidance,
    *,
    max_accel: float,
    max_time: float,
    conv_tol: float,
    rtol: float,
    atol: float,
    max_steps: int,
    solver: str,
    j2_enabled: bool,
    propagate_target: bool,
) -> dict[str, Any]:
    """Build the common metadata dictionary for results."""
    return {
        "guidance": type(guidance).__name__,
        "guidance_params": guidance.params,
        "state_type": guidance.state_type,
        "max_accel": float(max_accel),
        "max_time": float(max_time),
        "conv_tol": float(conv_tol),
        "rtol": float(rtol),
        "atol": float(atol),
        "max_steps": int(max_steps),
        "solver": solver,
        "j2_enabled": bool(j2_enabled),
        "propagate_target": bool(propagate_target),
    }


def _single_point_result(
    initial_mee_nd: jax.Array,
    target_mee_nd: jax.Array,
    initial_clf: float,
    metadata: dict[str, Any],
    *,
    status: str,
    n_steps: int = 0,
    n_accepted_steps: int = 0,
    n_rejected_steps: int = 0,
    solver_stats: dict[str, Any] | None = None,
) -> ContinuousResult:
    """Build a one-sample result (used for initial convergence/failures)."""
    chaser_si = np.asarray(
        dimensionalize_state(initial_mee_nd, "mee"), dtype=float
    ).reshape(1, 6)
    target_si = np.asarray(
        dimensionalize_state(target_mee_nd, "mee"), dtype=float
    ).reshape(1, 6)
    times = np.array([0.0], dtype=float)
    controls = np.zeros((1, 3), dtype=float)
    clf_values = np.array([float(initial_clf)], dtype=float)
    metadata = {**metadata, "status": status}
    trajectory = Trajectory(
        times=times,
        states=chaser_si,
        state_type="mee",
        controls=controls,
        control_type="accel_lvlh",
        metadata=metadata,
    )
    target_trajectory = Trajectory(
        times=times,
        states=target_si,
        state_type="mee",
        metadata=metadata,
    )
    stats = solver_stats or {
        "num_steps": int(n_steps),
        "num_accepted_steps": int(n_accepted_steps),
        "num_rejected_steps": int(n_rejected_steps),
    }
    return ContinuousResult(
        trajectory=trajectory,
        target_trajectory=target_trajectory,
        clf_values=clf_values,
        converged=status == "converged",
        status=status,
        final_clf=float(initial_clf),
        total_dv=0.0,
        thrust_duration=0.0,
        n_steps=int(n_steps),
        n_accepted_steps=int(n_accepted_steps),
        n_rejected_steps=int(n_rejected_steps),
        metadata=metadata,
        solver_stats={**stats, "result": status},
    )


@jax.jit(
    static_argnames=(
        "conv_tol",
        "rtol",
        "atol",
        "max_steps",
        "solver",
    )
)
def _solve_continuous_jit(
    guidance: ContinuousGuidance,
    initial_mee_nd: jax.Array,
    target_mee_nd: jax.Array,
    max_accel_nd: jax.Array,
    max_time_nd: jax.Array,
    j2_coeff: jax.Array,
    propagate_target_flag: jax.Array,
    t_eval_nd: jax.Array | None,
    *,
    conv_tol: float,
    rtol: float,
    atol: float,
    max_steps: int,
    solver: str,
) -> tuple:
    """
    JIT-solve one continuous-thrust guidance problem in canonical MEE units.

    Returns padded arrays ``(ts, chaser, target, control, clf, n_steps,
    n_accepted_steps, n_rejected_steps, result_code)``; the Python wrapper
    trims padding and converts to SI.
    """
    y0 = jnp.concatenate([initial_mee_nd, target_mee_nd])
    state_type = guidance.state_type

    def rhs(t: jax.Array, y: jax.Array, args: tuple) -> jax.Array:
        del t
        guidance_arg, max_accel_arg, j2_arg, propagate_flag = args
        chaser_mee = y[:6]
        target_mee = y[6:]

        law_chaser = _law_state(chaser_mee, state_type)
        law_target = _law_state(target_mee, state_type)
        u_thrust = max_accel_arg * guidance_arg.thrust_direction(
            law_chaser, law_target
        )

        A_c, b_c = gve_mee(chaser_mee)
        u_j2_c = mee_j2_lvlh(chaser_mee, j2=j2_arg)
        chaser_dot = A_c @ (u_thrust + u_j2_c) + b_c

        A_t, b_t = gve_mee(target_mee)
        u_j2_t = mee_j2_lvlh(target_mee, j2=j2_arg)
        target_dot = propagate_flag * (A_t @ u_j2_t + b_t)

        return jnp.concatenate([chaser_dot, target_dot])

    def save_fn(t: jax.Array, y: jax.Array, args: tuple) -> dict[str, jax.Array]:
        del t
        guidance_arg, max_accel_arg, _, _ = args
        chaser_mee = y[:6]
        target_mee = y[6:]
        law_chaser = _law_state(chaser_mee, state_type)
        law_target = _law_state(target_mee, state_type)
        control = max_accel_arg * guidance_arg.thrust_direction(
            law_chaser, law_target
        )
        clf = guidance_arg.clf(law_chaser, law_target)
        return {
            "chaser": chaser_mee,
            "target": target_mee,
            "control": control,
            "clf": clf,
        }

    def event_fn(t: jax.Array, y: jax.Array, args: tuple, **_: object) -> jax.Array:
        del t
        guidance_arg = args[0]
        chaser_mee = y[:6]
        target_mee = y[6:]
        return _clf_from_mee(guidance_arg, chaser_mee, target_mee) <= conv_tol

    a0 = initial_mee_nd[0]
    period = 2.0 * jnp.pi * jnp.sqrt(jnp.maximum(a0, 1e-12) ** 3)
    dt0 = jnp.minimum(period / 10.0, max_time_nd)
    dt0 = jnp.where(dt0 > 0.0, dt0, period / 10.0)

    if t_eval_nd is None:
        saveat = dfx.SaveAt(t0=True, steps=True, fn=save_fn)
    else:
        # t_eval_nd includes t=0; t1=True appends the true final state
        # (event epoch or max_time), including when an event stops the solve.
        saveat = dfx.SaveAt(ts=t_eval_nd, t1=True, fn=save_fn)

    controller = dfx.PIDController(
        rtol=rtol, atol=atol, pcoeff=0.2, icoeff=0.4
    )
    args = (
        guidance,
        max_accel_nd,
        j2_coeff,
        propagate_target_flag,
    )

    sol = dfx.diffeqsolve(
        dfx.ODETerm(rhs),
        _SOLVERS[solver](),
        jnp.asarray(0.0),
        max_time_nd,
        dt0,
        y0,
        args=args,
        saveat=saveat,
        stepsize_controller=controller,
        event=dfx.Event(event_fn),
        max_steps=max_steps,
        throw=False,
    )

    result = sol.result
    is_event = result == dfx.RESULTS.event_occurred
    is_success = result == dfx.RESULTS.successful
    is_max_steps = result == dfx.RESULTS.max_steps_reached
    is_nonfinite = result == dfx.RESULTS.nonfinite
    result_code = jnp.where(
        is_event,
        jnp.int32(_RESULT_CONVERGED),
        jnp.where(
            is_success,
            jnp.int32(_RESULT_MAX_TIME),
            jnp.where(
                is_max_steps,
                jnp.int32(_RESULT_MAX_STEPS),
                jnp.where(
                    is_nonfinite,
                    jnp.int32(_RESULT_NONFINITE),
                    jnp.int32(_RESULT_SOLVER_FAILED),
                ),
            ),
        ),
    )

    return (
        sol.ts,
        sol.ys["chaser"],
        sol.ys["target"],
        sol.ys["control"],
        sol.ys["clf"],
        jnp.asarray(sol.stats["num_steps"], dtype=jnp.int32),
        jnp.asarray(sol.stats["num_accepted_steps"], dtype=jnp.int32),
        jnp.asarray(sol.stats["num_rejected_steps"], dtype=jnp.int32),
        result_code,
    )


def propagate_continuous_guidance(
    guidance: ContinuousGuidance,
    initial_state: jax.Array,
    target_state: jax.Array,
    *,
    conv_tol: float,
    max_accel: float,
    max_time: float,
    j2_enabled: bool = False,
    propagate_target: bool = False,
    rtol: float = 1e-6,
    atol: float = 1e-6,
    max_steps: int = 16384,
    solver: str = "Tsit5",
    t_eval: Any = None,
) -> ContinuousResult:
    """
    Propagate a continuous-thrust guidance law to (or toward) a target orbit.

    Parameters
    ----------
    guidance : ContinuousGuidance
        Instantiated (nondimensionalized) continuous guidance law.
    initial_state : array-like, shape (6,)
        Dimensional chaser state in ``guidance.state_type`` (Cartesian in m and
        m/s, or Keplerian/MEE elements with ``a`` in m and angles in radians).
    target_state : array-like, shape (6,)
        Dimensional target state in ``guidance.state_type``.
    conv_tol : float
        Convergence tolerance on the guidance CLF. The solve stops when
        ``clf <= conv_tol``. Static for JIT; must be positive.
    max_accel : float
        Constant thrust acceleration in m/s^2 (``>= 0``; zero gives ballistic
        propagation).
    max_time : float
        Maximum simulation duration in seconds (``> 0``).
    j2_enabled : bool, optional
        Include Earth J2 perturbation in the MEE dynamics. Default is False.
    propagate_target : bool, optional
        Passively propagate the target under two-body (and J2 when enabled)
        dynamics. When False the target is held fixed. Default is False.
    rtol : float, optional
        Diffrax relative tolerance. Static for JIT. Default is 1e-6.
    atol : float, optional
        Diffrax absolute tolerance. Static for JIT. Default is 1e-6.
    max_steps : int, optional
        Maximum diffrax solver steps. Static for JIT. Default is 16384.
    solver : {"Tsit5", "Dopri5", "Dopri8", "Bosh3"}, optional
        Diffrax explicit Runge-Kutta solver name. Static for JIT. Default is
        ``"Tsit5"``.
    t_eval : array-like, optional
        Optional dimensional sample times in seconds. When omitted, samples
        are saved at the adaptive solver steps (including ``t=0``). When given,
        the initial time is prepended if absent and the true final state is
        appended; samples after an event are dropped.

    Returns
    -------
    ContinuousResult
        SI trajectory/control history, convergence status, CLF history,
        integrated delta-v, effective thrust duration, solver statistics, and
        metadata.

    Raises
    ------
    ValueError
        If parameters are invalid, ``guidance`` is still dimensional, the
        inputs are not bound elliptic orbits, or ``t_eval`` is invalid.
    """
    if not isinstance(guidance, ContinuousGuidance):
        raise TypeError("guidance must be a ContinuousGuidance instance.")
    if getattr(guidance, "_is_dimensional", False):
        raise ValueError(
            "guidance must be nondimensionalized before simulation "
            "(construct it via the ilf.guidance law classes)."
        )
    if not np.isfinite(conv_tol) or conv_tol <= 0.0:
        raise ValueError("conv_tol must be positive and finite.")
    if not np.isfinite(max_accel) or max_accel < 0.0:
        raise ValueError("max_accel must be finite and >= 0.")
    if not np.isfinite(max_time) or max_time <= 0.0:
        raise ValueError("max_time must be positive and finite.")
    if not np.isfinite(rtol) or rtol <= 0.0:
        raise ValueError("rtol must be positive and finite.")
    if not np.isfinite(atol) or atol <= 0.0:
        raise ValueError("atol must be positive and finite.")
    if max_steps < 1:
        raise ValueError("max_steps must be >= 1")
    if solver not in _SOLVERS:
        raise ValueError(
            f"Unknown solver {solver!r}; expected one of {tuple(_SOLVERS)}."
        )

    state_type = guidance.state_type
    initial_mee_nd = _dimensional_to_canonical_mee(initial_state, state_type)
    target_mee_nd = _dimensional_to_canonical_mee(target_state, state_type)
    _validate_orbit_mee(initial_mee_nd, "initial_state")
    _validate_orbit_mee(target_mee_nd, "target_state")

    t_eval_s = _parse_t_eval(t_eval, float(max_time))
    metadata = _make_result_metadata(
        guidance,
        max_accel=max_accel,
        max_time=max_time,
        conv_tol=conv_tol,
        rtol=rtol,
        atol=atol,
        max_steps=max_steps,
        solver=solver,
        j2_enabled=j2_enabled,
        propagate_target=propagate_target,
    )

    initial_clf = float(
        _clf_from_mee(guidance, initial_mee_nd, target_mee_nd)
    )
    if not np.isfinite(initial_clf):
        raise ValueError("Initial CLF is not finite for the supplied states.")

    if initial_clf <= float(conv_tol):
        return _single_point_result(
            initial_mee_nd,
            target_mee_nd,
            initial_clf,
            metadata,
            status="converged",
        )

    max_accel_nd = jnp.asarray(max_accel, dtype=float) / _ACCEL_SCALE
    max_time_nd = jnp.asarray(max_time, dtype=float) / nd.TU
    j2_coeff = jnp.asarray(
        J2_EARTH if j2_enabled else 0.0, dtype=float
    )
    propagate_flag = jnp.asarray(1.0 if propagate_target else 0.0, dtype=float)
    t_eval_nd = (
        None
        if t_eval_s is None
        else jnp.asarray(t_eval_s, dtype=float) / nd.TU
    )

    (
        sol_ts,
        sol_chaser,
        sol_target,
        sol_control,
        sol_clf,
        n_steps,
        n_accepted_steps,
        n_rejected_steps,
        result_code,
    ) = _solve_continuous_jit(
        guidance,
        initial_mee_nd,
        target_mee_nd,
        max_accel_nd,
        max_time_nd,
        j2_coeff,
        propagate_flag,
        t_eval_nd,
        conv_tol=float(conv_tol),
        rtol=float(rtol),
        atol=float(atol),
        max_steps=int(max_steps),
        solver=solver,
    )

    ts_np = np.asarray(sol_ts, dtype=float)
    chaser_np = np.asarray(sol_chaser, dtype=float)
    target_np = np.asarray(sol_target, dtype=float)
    control_np = np.asarray(sol_control, dtype=float)
    clf_np = np.asarray(sol_clf, dtype=float)
    code = int(np.asarray(result_code))
    n_steps_i = int(np.asarray(n_steps))
    n_accepted_i = int(np.asarray(n_accepted_steps))
    n_rejected_i = int(np.asarray(n_rejected_steps))

    # Trim diffrax padding (inf) and flag genuine nonfinite saved rows.
    (
        ts_np,
        chaser_np,
        target_np,
        control_np,
        clf_np,
        code,
    ) = _trim_saved_samples(
        ts_np, chaser_np, target_np, control_np, clf_np, code
    )
    if ts_np.size == 0:
        status = (
            "nonfinite"
            if code == _RESULT_NONFINITE
            else _RESULT_NAMES[code]
        )
        return _single_point_result(
            initial_mee_nd,
            target_mee_nd,
            initial_clf,
            metadata,
            status=status,
            n_steps=n_steps_i,
            n_accepted_steps=n_accepted_i,
            n_rejected_steps=n_rejected_i,
        )

    # Drop exact duplicate sample times (t1 save can coincide with t_eval).
    if ts_np.size > 1:
        keep = np.concatenate([[True], np.diff(ts_np) > 0.0])
        ts_np = ts_np[keep]
        chaser_np = chaser_np[keep]
        target_np = target_np[keep]
        control_np = control_np[keep]
        clf_np = clf_np[keep]

    status = _RESULT_NAMES[code]
    final_clf = float(clf_np[-1])
    if status == "converged" and final_clf > float(conv_tol):
        status = "solver_failed"
    converged = status == "converged"

    times_s = ts_np * float(nd.TU)
    chaser_si = np.array(chaser_np, dtype=float, copy=True)
    target_si = np.array(target_np, dtype=float, copy=True)
    # ``dimensionalize_elements`` operates on a single 1D state; scale the
    # semi-major-axis column for the full sample history directly.
    chaser_si[:, 0] *= float(nd.LU)
    target_si[:, 0] *= float(nd.LU)
    controls_si = control_np * float(_ACCEL_SCALE)

    control_norm = np.linalg.norm(controls_si, axis=1)
    total_dv = _trapezoid(control_norm, times_s)
    if max_accel > 0.0:
        thrust_duration = _trapezoid(control_norm / float(max_accel), times_s)
    else:
        thrust_duration = 0.0

    metadata = {**metadata, "status": status}
    solver_stats = {
        "num_steps": n_steps_i,
        "num_accepted_steps": n_accepted_i,
        "num_rejected_steps": n_rejected_i,
        "result": status,
    }
    trajectory = Trajectory(
        times=times_s,
        states=chaser_si,
        state_type="mee",
        controls=controls_si,
        control_type="accel_lvlh",
        metadata=metadata,
    )
    target_trajectory = Trajectory(
        times=times_s,
        states=target_si,
        state_type="mee",
        metadata=metadata,
    )
    return ContinuousResult(
        trajectory=trajectory,
        target_trajectory=target_trajectory,
        clf_values=clf_np,
        converged=converged,
        status=status,
        final_clf=final_clf,
        total_dv=total_dv,
        thrust_duration=thrust_duration,
        n_steps=n_steps_i,
        n_accepted_steps=n_accepted_i,
        n_rejected_steps=n_rejected_i,
        metadata=metadata,
        solver_stats=solver_stats,
    )


__all__ = ["ContinuousResult", "propagate_continuous_guidance"]
