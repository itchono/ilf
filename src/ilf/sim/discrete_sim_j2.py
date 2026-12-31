"""Discrete guidance simulator with two-body + J2 numerical propagation.

This mirrors :mod:`ilf.sim.discrete_sim` (``pdg_jit``) but replaces the
analytic two-body Lagrange propagation between impulses with adaptive
diffrax integration of the Cartesian two-body + J2 equations of motion
(:func:`ilf.j2.propagate_j2`, Tsit5 by default). The original static-target
simulator is left untouched.

Notes
-----
The guidance law's wait-time/effectivity scan still uses its own two-body
method (e.g. Lagrangian propagation for Cartesian states or true-longitude
scanning for MEE states), with the target state at the start of the step held
fixed during that scan. This is kept as a deliberate approximation: the
discrete impulse is applied after the numerically propagated wait, and the
closed-loop guidance corrects any residual error at subsequent impulses.

If a ``propagate_j2`` call fails, active continuation stops at that step: no
impulse is applied for the failed step, ``propagation_status`` reports the
failure, and ``converged`` is false even if a CLF threshold would otherwise be
satisfied. Attempted propagation statistics are still recorded.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

import ilf.nondim as nd

from ..guidance.framework import DiscreteGuidance
from ..j2 import J2_EARTH, STATUS_MAX_STEPS, propagate_j2, status_name
from ..sequence import ImpulseSequence
from ..states import (
    apply_impulse,
    from_cartesian,
    nondimensionalize_state,
    to_cartesian,
    to_mee,
)


@dataclass
class J2Diagnostics:
    """
    Per-impulse diagnostics from the J2-enabled discrete guidance simulator.

    Times are dimensional seconds and states are nondimensional MEE (canonical
    ``a`` in ``LU``, angles in radians) unless noted otherwise.

    Attributes
    ----------
    impulse_times : np.ndarray
        Cumulative impulse epochs in seconds, shape ``(n,)``.
    chaser_mee_pre_impulse : np.ndarray
        Chaser MEE after the wait and before the impulse at each step, shape
        ``(n, 6)`` (canonical units).
    chaser_mee_post_impulse : np.ndarray
        Chaser MEE immediately after the impulse at each step, shape
        ``(n, 6)`` (canonical units).
    target_mee_at_impulse : np.ndarray
        Target MEE at the impulse epoch (advanced over the wait when
        ``propagate_target`` is true), shape ``(n, 6)`` (canonical units).
    chaser_mee_initial : np.ndarray
        Initial chaser MEE, shape ``(6,)`` (canonical units).
    target_mee_initial : np.ndarray
        Initial target MEE, shape ``(6,)`` (canonical units).
    chaser_mee_final : np.ndarray
        Final chaser MEE, shape ``(6,)`` (canonical units).
    target_mee_final : np.ndarray
        Final target MEE, shape ``(6,)`` (canonical units).
    clf_before : np.ndarray
        CLF at the start of each executed step, shape ``(n,)``.
    clf_after : np.ndarray
        CLF after each executed impulse against the target at the impulse
        epoch, shape ``(n,)``.
    final_clf : float
        CLF at the final epoch against the final target.
    converged : bool
        Whether ``final_clf <= conv_tol`` and every propagation succeeded
        (``propagation_status == "ok"``).
    steps_executed : int
        Number of successfully executed impulses ``n``. A failed propagation
        stops active continuation and is not counted as an executed impulse.
    total_tof : float
        Total elapsed time of the successfully executed waits in seconds.
    j2_enabled : bool
        Whether J2 was enabled during propagation.
    propagate_target : bool
        Whether the target was propagated alongside the chaser.
    j2_solver : str
        Diffrax solver name used for the J2 propagations.
    j2_rtol : float
        Relative tolerance of the adaptive propagation controller.
    j2_atol : float
        Absolute tolerance of the adaptive propagation controller.
    j2_max_steps : int
        Maximum solver steps allowed per propagation call.
    propagation_status : str
        Aggregate propagation status: ``"ok"`` when every attempted
        propagation succeeded (including ``dt_zero`` no-ops), otherwise the
        most severe failure status (e.g. ``"max_steps"``, ``"nonfinite"``).
    n_propagations : int
        Number of ``propagate_j2`` calls attempted (chaser plus propagated
        target per step, including failed attempts).
    total_solver_steps : int
        Sum of solver steps (accepted plus rejected) over all attempted
        propagations.
    max_solver_steps : int
        Largest solver step count in any single propagation attempt.
    total_rejected_steps : int
        Sum of rejected solver steps over all attempted propagations.
    """

    impulse_times: np.ndarray
    chaser_mee_pre_impulse: np.ndarray
    chaser_mee_post_impulse: np.ndarray
    target_mee_at_impulse: np.ndarray
    chaser_mee_initial: np.ndarray
    target_mee_initial: np.ndarray
    chaser_mee_final: np.ndarray
    target_mee_final: np.ndarray
    clf_before: np.ndarray
    clf_after: np.ndarray
    final_clf: float
    converged: bool
    steps_executed: int
    total_tof: float
    j2_enabled: bool
    propagate_target: bool
    j2_solver: str
    j2_rtol: float
    j2_atol: float
    j2_max_steps: int
    propagation_status: str
    n_propagations: int
    total_solver_steps: int
    max_solver_steps: int
    total_rejected_steps: int


def propagate_discrete_guidance_j2(
    guidance: DiscreteGuidance,
    initial_state: jax.Array,
    target_state: jax.Array,
    conv_tol: float,
    max_steps: int = 50,
    j2_enabled: bool = True,
    j2_rtol: float = 1e-8,
    j2_atol: float = 1e-8,
    j2_max_steps: int = 4096,
    j2_solver: str = "Tsit5",
    propagate_target: bool = True,
) -> tuple[ImpulseSequence, jax.Array, J2Diagnostics]:
    """
    Propagate a discrete guidance law with two-body + J2 between impulses.

    States and targets are given in dimensional units (``a`` in metres for
    element states; Cartesian in metres and metres per second), matching
    :func:`ilf.sim.discrete_sim.propagate_discrete_guidance`. Inside the
    simulator, states are canonical and the chaser moves under two-body + J2
    (or pure two-body when ``j2_enabled`` is false). Between impulses the wait
    is chosen by the guidance law using its existing two-body effectivity
    method; both chaser and (by default) target are then propagated over that
    wait with adaptive diffrax integration, and the impulse is computed
    against the target state at the impulse epoch.

    The loop stops when the CLF at the start of a step is at most ``conv_tol``
    or after ``max_steps`` impulses, mirroring ``pdg_jit``.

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
    j2_enabled : bool, optional
        Include J2 in chaser/target propagation when true; false propagates
        pure two-body motion. Default is True.
    j2_rtol : float, optional
        Relative tolerance of the adaptive J2 propagator (static for JIT).
        Default is 1e-8.
    j2_atol : float, optional
        Absolute tolerance of the adaptive J2 propagator (static for JIT).
        Default is 1e-8.
    j2_max_steps : int, optional
        Maximum solver steps per wait-interval propagation (static for JIT).
        Default is 4096.
    j2_solver : str, optional
        Diffrax explicit Runge-Kutta solver name (static for JIT). Default is
        ``"Tsit5"``.
    propagate_target : bool, optional
        Propagate the target passively alongside the chaser when true. When
        false the target state is held fixed (static-target behavior matching
        the original ``pdg_jit``). Default is True.

    Returns
    -------
    ImpulseSequence
        Trimmed impulse sequence in dimensional units.
    jax.Array
        CLF values of length ``len(sequence) + 1``: the initial CLF, followed
        by the post-impulse CLF for each executed step.
    J2Diagnostics
        Per-impulse element, CLF, timing, and solver diagnostics.
    """
    if max_steps < 1:
        raise ValueError("max_steps must be >= 1")
    if j2_max_steps < 1:
        raise ValueError("j2_max_steps must be >= 1")
    if j2_rtol <= 0.0 or j2_atol <= 0.0:
        raise ValueError("j2_rtol and j2_atol must be > 0")

    j2_coeff = J2_EARTH if j2_enabled else 0.0
    (
        r0,
        v0,
        wait_times_nd,
        delta_vs_nd,
        clf_after,
        active,
        ch_mee_pre,
        ch_mee_post,
        tg_mee_imp,
        ch_mee_initial,
        tg_mee_initial,
        ch_mee_final,
        tg_mee_final,
        clf_before,
        initial_clf,
        final_clf,
        step_status_codes,
        step_n_propagations,
        step_solver_steps,
        step_max_solver_steps,
        step_rejected_steps,
    ) = _j2_pdg_jit(
        guidance,
        initial_state,
        target_state,
        conv_tol,
        max_steps,
        j2_coeff,
        j2_rtol,
        j2_atol,
        j2_max_steps,
        j2_solver,
        propagate_target,
    )

    active_np = np.asarray(active, dtype=bool)
    n = int(np.count_nonzero(active_np))

    # Aggregate attempted-propagation diagnostics over the full scan output:
    # inactive/noop steps contribute zeros, while a failed propagation is
    # recorded at its scan index even though it is excluded from `active`.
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
    clf_after_np = np.asarray(clf_after)[:n]
    clf_values = jnp.concatenate(
        [
            jnp.asarray([np.asarray(initial_clf)]),
            jnp.asarray(clf_after_np),
        ]
    )

    diagnostics = J2Diagnostics(
        impulse_times=np.asarray(impulse_times),
        chaser_mee_pre_impulse=np.asarray(ch_mee_pre)[:n],
        chaser_mee_post_impulse=np.asarray(ch_mee_post)[:n],
        target_mee_at_impulse=np.asarray(tg_mee_imp)[:n],
        chaser_mee_initial=np.asarray(ch_mee_initial),
        target_mee_initial=np.asarray(tg_mee_initial),
        chaser_mee_final=np.asarray(ch_mee_final),
        target_mee_final=np.asarray(tg_mee_final),
        clf_before=np.asarray(clf_before)[:n],
        clf_after=clf_after_np,
        final_clf=float(final_clf),
        converged=bool(
            float(final_clf) <= conv_tol and propagation_status == "ok"
        ),
        steps_executed=n,
        total_tof=float(np.sum(wait_times_np) * float(nd.TU)),
        j2_enabled=bool(j2_enabled),
        propagate_target=bool(propagate_target),
        j2_solver=str(j2_solver),
        j2_rtol=float(j2_rtol),
        j2_atol=float(j2_atol),
        j2_max_steps=int(j2_max_steps),
        propagation_status=propagation_status,
        n_propagations=n_propagations,
        total_solver_steps=total_solver_steps,
        max_solver_steps=max_solver_steps,
        total_rejected_steps=total_rejected_steps,
    )

    sequence = ImpulseSequence(
        r0=np.asarray(r0),
        v0=np.asarray(v0),
        impulse_times=jnp.asarray(impulse_times),
        impulse_vals=jnp.asarray(impulse_vals),
        mu=nd.MU_EARTH,
    )
    return sequence, clf_values, diagnostics


@jax.jit(
    static_argnames=(
        "conv_tol",
        "max_steps",
        "j2_rtol",
        "j2_atol",
        "j2_max_steps",
        "j2_solver",
        "propagate_target",
    )
)
def _j2_pdg_jit(
    guidance: DiscreteGuidance,
    initial_state: jax.Array,
    target_state: jax.Array,
    conv_tol: float,
    max_steps: int,
    j2_coeff: float,
    j2_rtol: float,
    j2_atol: float,
    j2_max_steps: int,
    j2_solver: str,
    propagate_target: bool,
) -> tuple:
    """
    JIT helper for :func:`propagate_discrete_guidance_j2`.

    ``j2_coeff`` is a traced scalar (so J2 on/off share one compiled loop);
    the remaining configuration values are static. Returns fixed-length
    ``max_steps`` arrays; the wrapper trims by active step flags.
    """
    assert not guidance._is_dimensional
    state_type = guidance.state_type

    initial_state_nd = nondimensionalize_state(initial_state, state_type)
    target_state_nd = nondimensionalize_state(target_state, state_type)

    def propagate_nd(dt, state_nd):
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

    initial_clf = guidance.clf(initial_state_nd, target_state_nd)

    def scan_body(carry, _):
        state_nd, target_nd, failed = carry
        curr_clf = guidance.clf(state_nd, target_nd)
        tg_mee_before = to_mee(target_nd, state_type)

        def op_branch(inner_carry):
            state_c, target_c, _ = inner_carry
            wait_time = guidance.calculate_wait(state_c, target_c)

            maneuver_state, chaser_result = propagate_nd(wait_time, state_c)
            if propagate_target:
                maneuver_target, target_result = propagate_nd(
                    wait_time, target_c
                )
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
            else:
                maneuver_target = target_c
                step_status_code = chaser_result.status_code
                n_prop = jnp.asarray(1, dtype=jnp.int32)
                step_solver_steps = chaser_result.n_steps
                step_max_solver_steps = chaser_result.n_steps
                step_rejected = chaser_result.n_rejected

            propagation_ok = step_status_code < jnp.int32(STATUS_MAX_STEPS)

            def applied_branch(_):
                delta_v = guidance.calculate_impulse(
                    maneuver_state, maneuver_target
                )
                new_state = apply_impulse(maneuver_state, delta_v, state_type)
                clf_value = guidance.clf(new_state, maneuver_target)

                outputs = (
                    wait_time,
                    delta_v,
                    clf_value,
                    jnp.asarray(True),
                    to_mee(maneuver_state, state_type),
                    to_mee(new_state, state_type),
                    to_mee(maneuver_target, state_type),
                    curr_clf,
                    step_status_code,
                    n_prop,
                    step_solver_steps,
                    step_max_solver_steps,
                    step_rejected,
                )
                return (
                    new_state,
                    maneuver_target,
                    jnp.asarray(False),
                ), outputs

            def failed_branch(_):
                # Do not apply an impulse on failed propagation; freeze the
                # carry so subsequent scan iterations take the noop branch,
                # while retaining the attempted propagation status/stats.
                state_c_mee = to_mee(state_c, state_type)
                outputs = (
                    jnp.asarray(0.0),
                    jnp.zeros(3),
                    curr_clf,
                    jnp.asarray(False),
                    state_c_mee,
                    state_c_mee,
                    tg_mee_before,
                    curr_clf,
                    step_status_code,
                    n_prop,
                    step_solver_steps,
                    step_max_solver_steps,
                    step_rejected,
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
            zeros6 = jnp.zeros(6)
            zero_i32 = jnp.asarray(0, dtype=jnp.int32)
            outputs = (
                jnp.asarray(0.0),
                jnp.zeros(3),
                curr_clf,
                jnp.asarray(False),
                zeros6,
                zeros6,
                tg_mee_before,
                curr_clf,
                zero_i32,
                zero_i32,
                zero_i32,
                zero_i32,
                zero_i32,
            )
            return inner_carry, outputs

        should_operate = (curr_clf > conv_tol) & jnp.logical_not(failed)
        return jax.lax.cond(should_operate, op_branch, noop_branch, carry)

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
        ch_mee_pre,
        ch_mee_post,
        tg_mee_imp,
        clf_before,
        step_status_codes,
        step_n_propagations,
        step_solver_steps,
        step_max_solver_steps,
        step_rejected_steps,
    ) = scan_out

    final_state_nd, final_target_nd, _ = final_carry
    final_clf = guidance.clf(final_state_nd, final_target_nd)

    ch_mee_initial = to_mee(initial_state_nd, state_type)
    tg_mee_initial = to_mee(target_state_nd, state_type)
    ch_mee_final = to_mee(final_state_nd, state_type)
    tg_mee_final = to_mee(final_target_nd, state_type)

    cart0 = to_cartesian(initial_state, state_type, mu=nd.MU_EARTH)
    r0 = cart0[:3]
    v0 = cart0[3:6]

    return (
        r0,
        v0,
        wait_times_nd,
        delta_vs_nd,
        clf_after,
        active,
        ch_mee_pre,
        ch_mee_post,
        tg_mee_imp,
        ch_mee_initial,
        tg_mee_initial,
        ch_mee_final,
        tg_mee_final,
        clf_before,
        initial_clf,
        final_clf,
        step_status_codes,
        step_n_propagations,
        step_solver_steps,
        step_max_solver_steps,
        step_rejected_steps,
    )
