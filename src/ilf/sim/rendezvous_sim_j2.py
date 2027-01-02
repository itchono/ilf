"""Discrete guidance simulator for moving-target rendezvous under J2.

This mirrors :mod:`ilf.sim.rendezvous_sim` but propagates both the chaser and
the moving target under two-body + J2 dynamics with adaptive diffrax
integration (:func:`ilf.j2.propagate_j2`). When ``j2_enabled`` is ``False``
the same code path runs with the J2 coefficient set to zero (zero-J2 adaptive
propagation), which reproduces the analytic two-body rendezvous behavior for
guidance laws whose CLF/impulse depends only on the target osculating elements
(e.g. the MEE Q-law).

Conventions
-----------
States and targets accepted by :func:`propagate_discrete_guidance_rendezvous_j2`
are dimensionful in the guidance law's ``state_type`` (Cartesian in metres and
metres per second; Keplerian/MEE with semi-major axis in metres and angles in
radians). Returned sequences, trajectories, and diagnostics are in SI units
(seconds, metres, metres per second) and radians. Internally all propagation
and guidance math is canonical (``mu = 1``, :mod:`ilf.nondim`).

Wait selection uses the guidance law's existing two-body effectivity method
with the **step-start target** (augmented at the step start when
``phasing_k > 0``). This is a deliberate two-body effectivity approximation.
After propagating both chaser and target over the selected wait (under J2, or
zero-J2 when disabled), the impulse is computed against the **impulse-epoch
target**. When ``phasing_k > 0`` the Naasz target-SMA augmentation is
recomputed at the impulse epoch from the propagated chaser and target MEE
states and that augmented target is used consistently for the impulse and the
post-impulse CLF. The step-start target (augmented when phasing) is used for
wait selection and the pre-impulse/current CLF check. This intentionally
differs from the legacy two-body simulator, which holds the step-start target
fixed for impulse computation as well.

Termination
-----------
For the IQLaw stage (``phase_tol is None``) the loop stops when the current
CLF against the step target is at most ``conv_tol`` or after ``max_steps``
impulses. For direct phase-aware operation pass a finite ``phase_tol`` (the
study script defaults to 0.01 rad): the loop then stops only when both
``clf <= conv_tol`` (against the augmented target when phasing is active) and
the actual wrapped true-longitude difference satisfies
``|wrap(L_chaser - L_target)| <= phase_tol``; otherwise it runs to
``max_steps``. Both the CLF and phase convergence flags, the termination
reason, and the actual final separation/phase/relative-velocity error are
always reported, and ``converged`` is never claimed when the phase gate is
not met.

If any propagation fails, active continuation stops at that step, no impulse
is applied for the failed step, the failure status is reported, and
``converged`` is false. Trajectories are always sampled with J2-aware
propagation (:func:`ilf.j2.sample_j2_trajectory`), never by two-body
interpolation of the impulse sequence.

``physical_converged`` is an honesty diagnostic distinct from the guidance
CLF: it is true only when the actual final separation is at most
``sqrt(conv_tol) * LU``, the actual final velocity error is at most
``sqrt(conv_tol) * LU / TU``, and the final wrapped phase error meets the
effective phase tolerance (``phase_tol`` when supplied, else 0.01 rad).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

import ilf.nondim as nd

from ..guidance.framework import DiscreteGuidance
from ..guidance.phasing import augment_target_naasz, delta_angle
from ..j2 import (
    J2_EARTH,
    STATUS_MAX_STEPS,
    propagate_j2,
    sample_j2_trajectory,
    status_name,
)
from ..sequence import ImpulseSequence
from ..states import (
    apply_impulse,
    from_cartesian,
    from_mee,
    nondimensionalize_state,
    to_cartesian,
    to_mee,
)
from ..trajectory import DiscreteResult

DEFAULT_PHASE_TOL = 0.01


def _trajectory_times(total_tof: float, trajectory_samples: int) -> np.ndarray:
    """Return sample epochs covering ``[0, total_tof]``."""
    if total_tof > 0.0:
        if trajectory_samples < 2:
            raise ValueError("trajectory_samples must be >= 2 for positive ToF.")
        return np.linspace(0.0, total_tof, int(trajectory_samples))
    return np.array([0.0], dtype=float)


def _canonical_mee_to_si(states: jax.Array | np.ndarray) -> np.ndarray:
    """Scale canonical MEE states (a in LU) to SI (a in metres)."""
    arr = np.array(np.asarray(states, dtype=float), copy=True)
    arr[..., 0] *= float(nd.LU)
    return arr


def _canonical_cart_to_si(states: jax.Array | np.ndarray) -> np.ndarray:
    """Scale canonical Cartesian states (LU, LU/TU) to SI (m, m/s)."""
    arr = np.array(np.asarray(states, dtype=float), copy=True)
    arr[..., :3] *= float(nd.LU)
    arr[..., 3:6] *= float(nd.LU) / float(nd.TU)
    return arr


def propagate_discrete_guidance_rendezvous_j2(
    guidance: DiscreteGuidance,
    initial_state: jax.Array,
    target_state: jax.Array,
    conv_tol: float,
    max_steps: int = 50,
    phasing_k: float = 0.0,
    j2_enabled: bool = True,
    phase_tol: float | None = None,
    j2_rtol: float = 1e-8,
    j2_atol: float = 1e-8,
    j2_max_steps: int = 4096,
    j2_solver: str = "Tsit5",
    trajectory_samples: int = 500,
) -> DiscreteResult:
    """
    Propagate a discrete guidance law against a moving target under J2.

    Parameters
    ----------
    guidance : DiscreteGuidance
        Nondimensional guidance law (``_is_dimensional`` must be ``False``).
    initial_state : jax.Array
        Dimensional initial chaser state in the guidance law's ``state_type``.
    target_state : jax.Array
        Dimensional initial target state in the guidance law's ``state_type``.
    conv_tol : float
        CLF convergence tolerance (static for JIT).
    max_steps : int, optional
        Maximum number of impulses (static for JIT). Default is 50.
    phasing_k : float, optional
        Naasz phasing gain; ``0.0`` disables phasing. Default is 0.0.
    j2_enabled : bool, optional
        Include J2 in both chaser and target propagation when true; false uses
        the same adaptive path with the J2 coefficient set to zero. Default is
        True.
    phase_tol : float or None, optional
        Phase-aware stopping tolerance in radians. ``None`` (default) selects
        the IQLaw orbit-matching stage contract: stopping is CLF-only and the
        phase gate is disabled (``phase_required=False``). Direct phase-aware
        operation requires passing a finite positive value (the study script
        defaults to ``0.01`` rad): stopping then requires both the CLF
        condition and the actual wrapped phase difference to hold. The
        physical convergence diagnostic uses ``0.01`` rad as its phase
        threshold when this is ``None``.
    j2_rtol : float, optional
        Relative tolerance of the adaptive J2 propagator (static). Default is
        1e-8.
    j2_atol : float, optional
        Absolute tolerance of the adaptive J2 propagator (static). Default is
        1e-8.
    j2_max_steps : int, optional
        Maximum solver steps per propagation (static). Default is 4096.
    j2_solver : str, optional
        Diffrax explicit Runge-Kutta solver name (static). Default is
        ``"Tsit5"``.
    trajectory_samples : int, optional
        Number of dense chaser/target trajectory samples across the run.
        Default is 500.

    Returns
    -------
    DiscreteResult
        Result with the trimmed dimensional ``sequence``, Cartesian SI chaser
        ``trajectory`` and moving-target ``target_trajectory`` (both sampled
        with :func:`ilf.j2.sample_j2_trajectory`), ``clf_values`` of length
        ``len(sequence) + 1``, and ``extras``/``metadata`` carrying SI/radian
        per-impulse states (chaser pre/post, target at impulse, Cartesian and
        MEE), step-start and impulse-epoch target/augmented-target states,
        phase/separation, CLF before/after, convergence flags, termination
        reason, final physical errors, J2 flag, and solver statistics.
    """
    if max_steps < 1:
        raise ValueError("max_steps must be >= 1")
    if j2_max_steps < 1:
        raise ValueError("j2_max_steps must be >= 1")
    if j2_rtol <= 0.0 or j2_atol <= 0.0:
        raise ValueError("j2_rtol and j2_atol must be > 0")
    if trajectory_samples < 2:
        raise ValueError("trajectory_samples must be >= 2")
    if (
        phase_tol is not None
        and (not np.isfinite(float(phase_tol)) or float(phase_tol) <= 0.0)
    ):
        raise ValueError("phase_tol must be finite and positive or None.")
    if not np.isfinite(float(phasing_k)):
        raise ValueError("phasing_k must be finite.")
    if not np.isfinite(float(conv_tol)) or float(conv_tol) < 0.0:
        raise ValueError("conv_tol must be finite and non-negative.")

    phase_required = phase_tol is not None
    phase_tol_effective = (
        float(phase_tol) if phase_tol is not None else DEFAULT_PHASE_TOL
    )
    j2_coeff = float(J2_EARTH) if j2_enabled else 0.0

    (
        wait_times_nd,
        delta_vs_nd,
        clf_after,
        active,
        phase_before,
        phase_imp,
        sep_before_nd,
        sep_imp_nd,
        ch_mee_pre,
        ch_mee_post,
        tg_mee_imp,
        step_target_mee_before,
        impulse_target_mee,
        aug_mee_before,
        ch_cart_pre,
        ch_cart_post,
        tg_cart_imp,
        impulse_target_cart,
        clf_before,
        step_status_codes,
        step_n_propagations,
        step_solver_steps,
        step_max_solver_steps,
        step_rejected_steps,
        tg_mee_before,
        ch_mee_initial,
        tg_mee_initial,
        ch_mee_final,
        tg_mee_final,
        ch_cart_initial,
        tg_cart_initial,
        ch_cart_final,
        tg_cart_final,
        initial_clf_actual,
        final_clf,
        final_phase,
        failed_flag,
    ) = _j2_rendezvous_jit(
        guidance,
        initial_state,
        target_state,
        conv_tol,
        max_steps,
        phasing_k,
        phase_required,
        phase_tol_effective,
        j2_coeff,
        j2_rtol,
        j2_atol,
        j2_max_steps,
        j2_solver,
    )

    active_np = np.asarray(active, dtype=bool)
    n = int(np.count_nonzero(active_np))

    all_codes = np.asarray(step_status_codes)
    failure_codes = all_codes[all_codes >= STATUS_MAX_STEPS]
    propagation_status = (
        status_name(int(failure_codes.max())) if failure_codes.size else "ok"
    )
    n_propagations = int(np.sum(np.asarray(step_n_propagations)))
    total_solver_steps = int(np.sum(np.asarray(step_solver_steps)))
    all_max_solver_steps = np.asarray(step_max_solver_steps)
    max_solver_steps = (
        int(np.max(all_max_solver_steps)) if all_max_solver_steps.size else 0
    )
    total_rejected_steps = int(np.sum(np.asarray(step_rejected_steps)))

    wait_times_np = np.asarray(wait_times_nd)[:n]
    impulse_times = np.cumsum(wait_times_np) * float(nd.TU)
    impulse_vals = np.asarray(delta_vs_nd)[:n] * float(nd.LU / nd.TU)
    clf_before_np = np.asarray(clf_before)[:n]
    clf_after_np = np.asarray(clf_after)[:n]
    initial_clf_np = np.atleast_1d(np.asarray(initial_clf_actual))
    clf_values = np.concatenate([initial_clf_np, clf_after_np])
    final_clf_value = float(final_clf)
    total_tof = float(impulse_times[-1]) if n > 0 else 0.0

    initial_cart_si = np.asarray(
        to_cartesian(initial_state, guidance.state_type, mu=nd.MU_EARTH),
        dtype=float,
    )
    ch_cart_initial_si = _canonical_cart_to_si(ch_cart_initial)
    tg_cart_initial_si = _canonical_cart_to_si(tg_cart_initial)
    ch_cart_final_si = _canonical_cart_to_si(ch_cart_final)
    tg_cart_final_si = _canonical_cart_to_si(tg_cart_final)

    ch_mee_initial_si = _canonical_mee_to_si(ch_mee_initial)
    tg_mee_initial_si = _canonical_mee_to_si(tg_mee_initial)
    ch_mee_pre_si = _canonical_mee_to_si(np.asarray(ch_mee_pre)[:n])
    ch_mee_post_si = _canonical_mee_to_si(np.asarray(ch_mee_post)[:n])
    tg_mee_imp_si = _canonical_mee_to_si(np.asarray(tg_mee_imp)[:n])
    step_target_mee_before_si = _canonical_mee_to_si(
        np.asarray(step_target_mee_before)[:n]
    )
    impulse_target_mee_si = _canonical_mee_to_si(
        np.asarray(impulse_target_mee)[:n]
    )
    aug_mee_before_si = _canonical_mee_to_si(
        np.asarray(aug_mee_before)[:n]
    )
    tg_mee_before_si = _canonical_mee_to_si(np.asarray(tg_mee_before)[:n])
    ch_mee_final_si = _canonical_mee_to_si(ch_mee_final)
    tg_mee_final_si = _canonical_mee_to_si(tg_mee_final)

    ch_cart_pre_si = _canonical_cart_to_si(np.asarray(ch_cart_pre)[:n])
    ch_cart_post_si = _canonical_cart_to_si(np.asarray(ch_cart_post)[:n])
    tg_cart_imp_si = _canonical_cart_to_si(np.asarray(tg_cart_imp)[:n])
    impulse_target_cart_si = _canonical_cart_to_si(
        np.asarray(impulse_target_cart)[:n]
    )
    phase_before_np = np.asarray(phase_before)[:n]
    phase_imp_np = np.asarray(phase_imp)[:n]
    sep_before_si = np.asarray(sep_before_nd)[:n] * float(nd.LU)
    sep_imp_si = np.asarray(sep_imp_nd)[:n] * float(nd.LU)

    failed_bool = bool(failed_flag)
    propagation_ok = propagation_status == "ok" and not failed_bool
    clf_converged = bool(final_clf_value <= conv_tol)
    final_phase_value = float(final_phase)
    phase_converged = bool(abs(final_phase_value) <= phase_tol_effective)
    converged = bool(
        clf_converged
        and (phase_converged if phase_required else True)
        and propagation_ok
    )
    if not propagation_ok:
        termination_reason = "propagation_failed"
    elif converged:
        termination_reason = "converged"
    elif phase_required and clf_converged and not phase_converged:
        termination_reason = "phase_unmet"
    else:
        termination_reason = "max_steps"

    final_separation_m = float(
        np.linalg.norm(ch_cart_final_si[:3] - tg_cart_final_si[:3])
    )
    final_velocity_error_ms = float(
        np.linalg.norm(ch_cart_final_si[3:] - tg_cart_final_si[3:])
    )
    target_pos_norm = max(float(np.linalg.norm(tg_cart_final_si[:3])), 1e-30)
    target_vel_norm = max(float(np.linalg.norm(tg_cart_final_si[3:])), 1e-30)
    final_relative_separation = final_separation_m / target_pos_norm
    final_relative_velocity_error = final_velocity_error_ms / target_vel_norm
    physical_scale = float(np.sqrt(max(float(conv_tol), 1e-12)))
    physical_position_tol_m = physical_scale * float(nd.LU)
    physical_velocity_tol_ms = physical_scale * float(nd.LU / nd.TU)
    physical_converged = bool(
        final_separation_m <= physical_position_tol_m
        and final_velocity_error_ms <= physical_velocity_tol_ms
        and abs(final_phase_value) <= phase_tol_effective
    )

    sequence = ImpulseSequence(
        r0=np.asarray(initial_cart_si[:3]),
        v0=np.asarray(initial_cart_si[3:]),
        impulse_times=jnp.asarray(impulse_times),
        impulse_vals=jnp.asarray(impulse_vals),
        mu=nd.MU_EARTH,
    )

    trajectory_times = _trajectory_times(total_tof, trajectory_samples)
    chaser_trajectory = sample_j2_trajectory(
        initial_cart_si,
        trajectory_times,
        impulse_times=impulse_times,
        impulse_vals=impulse_vals,
        j2=j2_coeff,
        rtol=j2_rtol,
        atol=j2_atol,
        max_steps=j2_max_steps,
        solver=j2_solver,
        metadata={
            "j2_enabled": bool(j2_enabled),
            "propagate_target": True,
            "trajectory_source": "j2_propagated_cartesian",
            "simulator": "rendezvous_j2",
        },
    )
    target_trajectory = sample_j2_trajectory(
        tg_cart_initial_si,
        trajectory_times,
        j2=j2_coeff,
        rtol=j2_rtol,
        atol=j2_atol,
        max_steps=j2_max_steps,
        solver=j2_solver,
        metadata={
            "j2_enabled": bool(j2_enabled),
            "propagate_target": True,
            "trajectory_source": "j2_propagated_cartesian",
            "simulator": "rendezvous_j2",
        },
    )

    extras = {
        "impulse_times": np.asarray(impulse_times, dtype=float),
        "chaser_mee_initial": ch_mee_initial_si,
        "target_mee_initial": tg_mee_initial_si,
        "chaser_mee_pre_impulse": ch_mee_pre_si,
        "chaser_mee_post_impulse": ch_mee_post_si,
        "target_mee_at_impulse": tg_mee_imp_si,
        "chaser_mee_final": ch_mee_final_si,
        "target_mee_final": tg_mee_final_si,
        "chaser_cart_initial": ch_cart_initial_si,
        "target_cart_initial": tg_cart_initial_si,
        "chaser_cart_pre_impulse": ch_cart_pre_si,
        "chaser_cart_post_impulse": ch_cart_post_si,
        "target_cart_at_impulse": tg_cart_imp_si,
        "chaser_cart_final": ch_cart_final_si,
        "target_cart_final": tg_cart_final_si,
        "target_mee_step_start": tg_mee_before_si,
        "step_target_mee_before": step_target_mee_before_si,
        "augmented_target_mee_before": aug_mee_before_si,
        "impulse_target_mee": impulse_target_mee_si,
        "impulse_target_cart": impulse_target_cart_si,
        "augmented_target_sma": step_target_mee_before_si[:, 0]
        if n > 0
        else np.zeros((0,), dtype=float),
        "actual_target_sma": tg_mee_before_si[:, 0]
        if n > 0
        else np.zeros((0,), dtype=float),
        "augmented_target_sma_at_impulse": impulse_target_mee_si[:, 0]
        if n > 0
        else np.zeros((0,), dtype=float),
        "actual_target_sma_at_impulse": tg_mee_imp_si[:, 0]
        if n > 0
        else np.zeros((0,), dtype=float),
        "phase_diff_before": phase_before_np,
        "phase_diff_at_impulse": phase_imp_np,
        "separation_before": sep_before_si,
        "separation_at_impulse": sep_imp_si,
        "clf_before": clf_before_np,
        "clf_after": clf_after_np,
        "final_clf": final_clf_value,
        "clf_converged": clf_converged,
        "phase_converged": phase_converged,
        "phase_required": bool(phase_required),
        "phase_tol": None if phase_tol is None else float(phase_tol),
        "phase_tol_effective": float(phase_tol_effective),
        "converged": converged,
        "termination_reason": termination_reason,
        "termination_status": termination_reason,
        "steps_executed": n,
        "total_tof": total_tof,
        "final_separation_m": final_separation_m,
        "final_phase_diff_rad": final_phase_value,
        "final_phase_diff_deg": float(np.degrees(final_phase_value)),
        "final_velocity_error_ms": final_velocity_error_ms,
        "final_relative_separation": final_relative_separation,
        "final_relative_velocity_error": final_relative_velocity_error,
        "physical_converged": physical_converged,
        "physical_position_tol_m": physical_position_tol_m,
        "physical_velocity_tol_ms": physical_velocity_tol_ms,
        "j2_enabled": bool(j2_enabled),
        "propagate_target": True,
        "j2_solver": str(j2_solver),
        "j2_rtol": float(j2_rtol),
        "j2_atol": float(j2_atol),
        "j2_max_steps": int(j2_max_steps),
        "propagation_status": propagation_status,
        "n_propagations": n_propagations,
        "total_solver_steps": total_solver_steps,
        "max_solver_steps": max_solver_steps,
        "total_rejected_steps": total_rejected_steps,
    }
    metadata = {
        "phasing_k": float(phasing_k),
        "conv_tol": float(conv_tol),
        "max_steps": int(max_steps),
        "phase_tol": None if phase_tol is None else float(phase_tol),
        "phase_tol_effective": float(phase_tol_effective),
        "phase_required": bool(phase_required),
        "final_clf": final_clf_value,
        "clf_converged": clf_converged,
        "phase_converged": phase_converged,
        "converged": converged,
        "termination_reason": termination_reason,
        "termination_status": termination_reason,
        "steps_executed": n,
        "total_tof": total_tof,
        "final_separation_m": final_separation_m,
        "final_phase_diff_rad": final_phase_value,
        "final_velocity_error_ms": final_velocity_error_ms,
        "physical_converged": physical_converged,
        "state_type": guidance.state_type,
        "mu": float(nd.MU_EARTH),
        "j2_enabled": bool(j2_enabled),
        "propagate_target": True,
        "j2_solver": str(j2_solver),
        "j2_rtol": float(j2_rtol),
        "j2_atol": float(j2_atol),
        "j2_max_steps": int(j2_max_steps),
        "propagation_status": propagation_status,
        "n_propagations": n_propagations,
        "total_solver_steps": total_solver_steps,
        "max_solver_steps": max_solver_steps,
        "total_rejected_steps": total_rejected_steps,
        "trajectory_source": "j2_propagated_cartesian",
        "target_trajectory_source": "j2_propagated_cartesian",
        "trajectory_samples": int(trajectory_samples),
    }
    return DiscreteResult(
        sequence=sequence,
        trajectory=chaser_trajectory,
        target_trajectory=target_trajectory,
        clf_values=clf_values,
        extras=extras,
        metadata=metadata,
    )


@jax.jit(
    static_argnames=(
        "conv_tol",
        "max_steps",
        "phase_required",
        "j2_rtol",
        "j2_atol",
        "j2_max_steps",
        "j2_solver",
    )
)
def _j2_rendezvous_jit(
    guidance: DiscreteGuidance,
    initial_state: jax.Array,
    target_state: jax.Array,
    conv_tol: float,
    max_steps: int,
    phasing_k: float,
    phase_required: bool,
    phase_tol_effective: float,
    j2_coeff: float,
    j2_rtol: float,
    j2_atol: float,
    j2_max_steps: int,
    j2_solver: str,
) -> tuple:
    """
    JIT helper for :func:`propagate_discrete_guidance_rendezvous_j2`.

    ``phasing_k``, ``phase_tol_effective``, and ``j2_coeff`` are traced so
    J2-on/off and phasing variants share one compiled scan. Returns
    fixed-length ``max_steps`` arrays trimmed by the wrapper using ``active``.
    """
    assert not guidance._is_dimensional
    state_type = guidance.state_type

    initial_state_nd = nondimensionalize_state(initial_state, state_type)
    target_state_nd = nondimensionalize_state(target_state, state_type)
    initial_clf_actual = guidance.clf(initial_state_nd, target_state_nd)

    def propagate_nd(dt: float, state_nd: jax.Array):
        cart0 = to_cartesian(state_nd, state_type)
        result = propagate_j2(
            dt,
            cart0,
            j2=j2_coeff,
            mu=1.0,
            rtol=j2_rtol,
            atol=j2_atol,
            max_steps=j2_max_steps,
            solver=j2_solver,
        )
        return from_cartesian(result.state, state_type), result

    def scan_body(carry, _):
        state_nd, target_nd, failed = carry

        ch_mee_before = to_mee(state_nd, state_type)
        tg_mee_before = to_mee(target_nd, state_type)
        aug_mee_before = augment_target_naasz(
            ch_mee_before, tg_mee_before, phasing_k
        )
        step_target_mee = jnp.where(
            phasing_k > 0.0, aug_mee_before, tg_mee_before
        )
        step_target_state = from_mee(step_target_mee, state_type)

        curr_clf = guidance.clf(state_nd, step_target_state)
        phase_before = delta_angle(ch_mee_before[5], tg_mee_before[5])
        ch_cart_before = to_cartesian(state_nd, state_type)
        tg_cart_before = to_cartesian(target_nd, state_type)
        sep_before_nd = jnp.linalg.norm(
            ch_cart_before[:3] - tg_cart_before[:3]
        )

        clf_ok = curr_clf <= conv_tol
        if phase_required:
            phase_ok = jnp.abs(phase_before) <= phase_tol_effective
            stop_ok = clf_ok & phase_ok
        else:
            stop_ok = clf_ok
        should_operate = jnp.logical_not(stop_ok) & jnp.logical_not(failed)

        def op_branch(inner_carry):
            state_c, target_c, _ = inner_carry
            wait_time = guidance.calculate_wait(state_c, step_target_state)

            maneuver_state, chaser_result = propagate_nd(wait_time, state_c)
            maneuver_target, target_result = propagate_nd(wait_time, target_c)
            step_status_code = jnp.maximum(
                chaser_result.status_code, target_result.status_code
            )
            n_prop = jnp.asarray(2, dtype=jnp.int32)
            step_solver_steps = chaser_result.n_steps + target_result.n_steps
            step_max_solver_steps = jnp.maximum(
                chaser_result.n_steps, target_result.n_steps
            )
            step_rejected = (
                chaser_result.n_rejected + target_result.n_rejected
            )
            propagation_ok = step_status_code < jnp.int32(STATUS_MAX_STEPS)

            def applied_branch(_):
                ch_mee_imp = to_mee(maneuver_state, state_type)
                tg_mee_imp = to_mee(maneuver_target, state_type)
                aug_mee_imp = augment_target_naasz(
                    ch_mee_imp, tg_mee_imp, phasing_k
                )
                impulse_target_mee = jnp.where(
                    phasing_k > 0.0, aug_mee_imp, tg_mee_imp
                )
                impulse_target_state = from_mee(
                    impulse_target_mee, state_type
                )
                delta_v = guidance.calculate_impulse(
                    maneuver_state, impulse_target_state
                )
                new_state = apply_impulse(maneuver_state, delta_v, state_type)
                clf_value = guidance.clf(new_state, impulse_target_state)

                ch_cart_pre = to_cartesian(maneuver_state, state_type)
                ch_cart_post = to_cartesian(new_state, state_type)
                tg_cart_imp = to_cartesian(maneuver_target, state_type)
                impulse_target_cart = to_cartesian(
                    impulse_target_state, state_type
                )
                sep_nd = jnp.linalg.norm(
                    ch_cart_pre[:3] - tg_cart_imp[:3]
                )
                phase_imp = delta_angle(ch_mee_imp[5], tg_mee_imp[5])

                outputs = (
                    wait_time,
                    delta_v,
                    clf_value,
                    jnp.asarray(True),
                    phase_before,
                    phase_imp,
                    sep_before_nd,
                    sep_nd,
                    ch_mee_imp,
                    to_mee(new_state, state_type),
                    tg_mee_imp,
                    step_target_mee,
                    impulse_target_mee,
                    aug_mee_before,
                    ch_cart_pre,
                    ch_cart_post,
                    tg_cart_imp,
                    impulse_target_cart,
                    curr_clf,
                    step_status_code,
                    n_prop,
                    step_solver_steps,
                    step_max_solver_steps,
                    step_rejected,
                    tg_mee_before,
                )
                return (new_state, maneuver_target, jnp.asarray(False)), outputs

            def failed_branch(_):
                outputs = (
                    jnp.asarray(0.0),
                    jnp.zeros(3),
                    curr_clf,
                    jnp.asarray(False),
                    phase_before,
                    phase_before,
                    sep_before_nd,
                    sep_before_nd,
                    ch_mee_before,
                    ch_mee_before,
                    tg_mee_before,
                    step_target_mee,
                    step_target_mee,
                    aug_mee_before,
                    ch_cart_before,
                    ch_cart_before,
                    tg_cart_before,
                    tg_cart_before,
                    curr_clf,
                    step_status_code,
                    n_prop,
                    step_solver_steps,
                    step_max_solver_steps,
                    step_rejected,
                    tg_mee_before,
                )
                return (
                    state_c,
                    target_c,
                    jnp.asarray(True),
                ), outputs

            return jax.lax.cond(
                propagation_ok, applied_branch, failed_branch, maneuver_state
            )

        def noop_branch(inner_carry):
            zero_i32 = jnp.asarray(0, dtype=jnp.int32)
            outputs = (
                jnp.asarray(0.0),
                jnp.zeros(3),
                curr_clf,
                jnp.asarray(False),
                phase_before,
                phase_before,
                sep_before_nd,
                sep_before_nd,
                ch_mee_before,
                ch_mee_before,
                tg_mee_before,
                step_target_mee,
                step_target_mee,
                aug_mee_before,
                ch_cart_before,
                ch_cart_before,
                tg_cart_before,
                tg_cart_before,
                curr_clf,
                zero_i32,
                zero_i32,
                zero_i32,
                zero_i32,
                zero_i32,
                tg_mee_before,
            )
            return inner_carry, outputs

        return jax.lax.cond(
            should_operate, op_branch, noop_branch, carry
        )

    final_carry, scan_out = jax.lax.scan(
        scan_body,
        (initial_state_nd, target_state_nd, jnp.asarray(False)),
        length=max_steps,
    )
    (
        wait_times_nd,
        delta_vs_nd,
        clf_after,
        active,
        phase_before,
        phase_imp,
        sep_before_nd,
        sep_imp_nd,
        ch_mee_pre,
        ch_mee_post,
        tg_mee_imp,
        step_target_mee_before,
        impulse_target_mee,
        aug_mee_before,
        ch_cart_pre,
        ch_cart_post,
        tg_cart_imp,
        impulse_target_cart,
        clf_before,
        step_status_codes,
        step_n_propagations,
        step_solver_steps,
        step_max_solver_steps,
        step_rejected_steps,
        tg_mee_before,
    ) = scan_out

    final_state_nd, final_target_nd, failed_flag = final_carry
    final_ch_mee = to_mee(final_state_nd, state_type)
    final_tg_mee = to_mee(final_target_nd, state_type)
    final_aug_mee = augment_target_naasz(
        final_ch_mee, final_tg_mee, phasing_k
    )
    final_step_target_mee = jnp.where(
        phasing_k > 0.0, final_aug_mee, final_tg_mee
    )
    final_step_target_state = from_mee(final_step_target_mee, state_type)
    final_clf = guidance.clf(final_state_nd, final_step_target_state)
    final_phase = delta_angle(final_ch_mee[5], final_tg_mee[5])

    ch_mee_initial = to_mee(initial_state_nd, state_type)
    tg_mee_initial = to_mee(target_state_nd, state_type)
    ch_mee_final = final_ch_mee
    tg_mee_final = final_tg_mee
    ch_cart_initial = to_cartesian(initial_state_nd, state_type)
    tg_cart_initial = to_cartesian(target_state_nd, state_type)
    ch_cart_final = to_cartesian(final_state_nd, state_type)
    tg_cart_final = to_cartesian(final_target_nd, state_type)

    return (
        wait_times_nd,
        delta_vs_nd,
        clf_after,
        active,
        phase_before,
        phase_imp,
        sep_before_nd,
        sep_imp_nd,
        ch_mee_pre,
        ch_mee_post,
        tg_mee_imp,
        step_target_mee_before,
        impulse_target_mee,
        aug_mee_before,
        ch_cart_pre,
        ch_cart_post,
        tg_cart_imp,
        impulse_target_cart,
        clf_before,
        step_status_codes,
        step_n_propagations,
        step_solver_steps,
        step_max_solver_steps,
        step_rejected_steps,
        tg_mee_before,
        ch_mee_initial,
        tg_mee_initial,
        ch_mee_final,
        tg_mee_final,
        ch_cart_initial,
        tg_cart_initial,
        ch_cart_final,
        tg_cart_final,
        initial_clf_actual,
        final_clf,
        final_phase,
        failed_flag,
    )
