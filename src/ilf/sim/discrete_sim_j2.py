"""Discrete guidance simulator with two-body + J2 numerical propagation.

This mirrors :mod:`ilf.sim.discrete_sim` (``pdg_jit``) but replaces the
analytic two-body Lagrange propagation between impulses with a fixed-step
pure-JAX RK4 integration of the Cartesian equations of motion including
Earth's J2 oblateness perturbation. The original static-target simulator is
left untouched.

Notes
-----
The guidance law's wait-time/effectivity scan still uses its own two-body
method (e.g. Lagrangian propagation for Cartesian states or true-longitude
scanning for MEE states), with the target state at the start of the step held
fixed during that scan. This is kept as a deliberate approximation: the
discrete impulse is applied after the numerically propagated wait, and the
closed-loop guidance corrects any residual error at subsequent impulses.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

import ilf.nondim as nd

from ..converters import (
    cartesian_to_keplerian,
    cartesian_to_mee,
    keplerian_to_cartesian,
    keplerian_to_mee,
    mee_to_cartesian,
)
from ..guidance.framework import DiscreteGuidance
from ..j2 import J2_EARTH, propagate_rk4_j2
from ..sequence import ImpulseSequence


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
        Whether ``final_clf <= conv_tol``.
    steps_executed : int
        Number of executed impulses ``n``.
    total_tof : float
        Total elapsed time of the executed waits in seconds.
    j2_enabled : bool
        Whether J2 was enabled during propagation.
    propagate_target : bool
        Whether the target was propagated alongside the chaser.
    n_substeps : int
        Number of RK4 substeps per wait interval.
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
    n_substeps: int


def _to_mee(state: jax.Array, state_type: str) -> jax.Array:
    """Convert a canonical state to nondimensional MEE."""
    if state_type == "cartesian":
        return cartesian_to_mee(state, 1.0)
    if state_type == "kep":
        return keplerian_to_mee(state)
    return state


def _to_cartesian(state: jax.Array, state_type: str) -> jax.Array:
    """Convert a canonical state to canonical Cartesian state."""
    if state_type == "cartesian":
        return state
    if state_type == "kep":
        return keplerian_to_cartesian(state, 1.0)
    return mee_to_cartesian(state, 1.0)


def _from_cartesian(cart: jax.Array, state_type: str) -> jax.Array:
    """Convert a canonical Cartesian state to the guidance state type."""
    if state_type == "cartesian":
        return cart
    if state_type == "kep":
        return cartesian_to_keplerian(cart, 1.0)
    return cartesian_to_mee(cart, 1.0)


def _propagate_state(
    dt: float,
    state: jax.Array,
    state_type: str,
    n_substeps: int,
    j2_coeff: float,
) -> jax.Array:
    """Propagate a canonical state by ``dt`` under two-body + J2 (RK4)."""
    cart0 = _to_cartesian(state, state_type)
    cart_final = propagate_rk4_j2(
        dt, cart0, n_substeps=n_substeps, j2=j2_coeff, mu=1.0
    )
    return _from_cartesian(cart_final, state_type)


def _apply_impulse(
    state: jax.Array, delta_v: jax.Array, state_type: str
) -> jax.Array:
    """Apply an inertial canonical delta-v to a canonical state."""
    if state_type == "cartesian":
        return state.at[3:6].add(delta_v)

    if state_type == "kep":
        cart_state = keplerian_to_cartesian(state, 1.0)
        new_cart = cart_state.at[3:6].add(delta_v)
        return cartesian_to_keplerian(new_cart, 1.0)

    cart_state = mee_to_cartesian(state, 1.0)
    new_cart = cart_state.at[3:6].add(delta_v)
    return cartesian_to_mee(new_cart, 1.0)


def propagate_discrete_guidance_j2(
    guidance: DiscreteGuidance,
    initial_state: jax.Array,
    target_state: jax.Array,
    conv_tol: float,
    max_steps: int = 50,
    j2_enabled: bool = True,
    n_substeps: int = 64,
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
    wait with fixed-step RK4, and the impulse is computed against the target
    state at the impulse epoch.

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
    n_substeps : int, optional
        Number of RK4 substeps per wait interval (static for JIT). Default is
        64.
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
        Per-impulse element, CLF, and timing diagnostics.
    """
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
    ) = _j2_pdg_jit(
        guidance,
        initial_state,
        target_state,
        conv_tol,
        max_steps,
        j2_enabled,
        n_substeps,
        propagate_target,
    )

    active_np = np.asarray(active, dtype=bool)
    n = int(np.count_nonzero(active_np))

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
        converged=bool(float(final_clf) <= conv_tol),
        steps_executed=n,
        total_tof=float(np.sum(wait_times_np) * float(nd.TU)),
        j2_enabled=bool(j2_enabled),
        propagate_target=bool(propagate_target),
        n_substeps=int(n_substeps),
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
        "j2_enabled",
        "n_substeps",
        "propagate_target",
    )
)
def _j2_pdg_jit(
    guidance: DiscreteGuidance,
    initial_state: jax.Array,
    target_state: jax.Array,
    conv_tol: float,
    max_steps: int,
    j2_enabled: bool,
    n_substeps: int,
    propagate_target: bool,
) -> tuple:
    """
    JIT helper for :func:`propagate_discrete_guidance_j2`.

    Returns fixed-length ``max_steps`` arrays; the wrapper trims by active
    step flags.
    """
    assert not guidance._is_dimensional
    state_type = guidance.state_type
    j2_coeff = J2_EARTH if j2_enabled else 0.0

    if state_type == "cartesian":
        initial_state_nd = nd.nondimensionalize_cartesian(initial_state)
        target_state_nd = nd.nondimensionalize_cartesian(target_state)
    else:
        initial_state_nd = nd.nondimensionalize_elements(initial_state)
        target_state_nd = nd.nondimensionalize_elements(target_state)

    initial_clf = guidance.clf(initial_state_nd, target_state_nd)

    def scan_body(carry, _):
        state_nd, target_nd = carry
        curr_clf = guidance.clf(state_nd, target_nd)
        tg_mee_before = _to_mee(target_nd, state_type)

        def op_branch(inner_carry):
            state_c, target_c = inner_carry
            wait_time = guidance.calculate_wait(state_c, target_c)

            maneuver_state = _propagate_state(
                wait_time, state_c, state_type, n_substeps, j2_coeff
            )
            if propagate_target:
                maneuver_target = _propagate_state(
                    wait_time, target_c, state_type, n_substeps, j2_coeff
                )
            else:
                maneuver_target = target_c

            delta_v = guidance.calculate_impulse(maneuver_state, maneuver_target)
            new_state = _apply_impulse(maneuver_state, delta_v, state_type)
            clf_value = guidance.clf(new_state, maneuver_target)

            outputs = (
                wait_time,
                delta_v,
                clf_value,
                jnp.asarray(True),
                _to_mee(maneuver_state, state_type),
                _to_mee(new_state, state_type),
                _to_mee(maneuver_target, state_type),
                curr_clf,
            )
            return (new_state, maneuver_target), outputs

        def noop_branch(inner_carry):
            zeros6 = jnp.zeros(6)
            outputs = (
                jnp.asarray(0.0),
                jnp.zeros(3),
                curr_clf,
                jnp.asarray(False),
                zeros6,
                zeros6,
                tg_mee_before,
                curr_clf,
            )
            return inner_carry, outputs

        return jax.lax.cond(
            curr_clf > conv_tol, op_branch, noop_branch, carry
        )

    final_carry, scan_out = jax.lax.scan(
        scan_body,
        (initial_state_nd, target_state_nd),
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
    ) = scan_out

    final_state_nd, final_target_nd = final_carry
    final_clf = guidance.clf(final_state_nd, final_target_nd)

    ch_mee_initial = _to_mee(initial_state_nd, state_type)
    tg_mee_initial = _to_mee(target_state_nd, state_type)
    ch_mee_final = _to_mee(final_state_nd, state_type)
    tg_mee_final = _to_mee(final_target_nd, state_type)

    if state_type == "cartesian":
        r0 = initial_state[:3]
        v0 = initial_state[3:6]
    elif state_type == "kep":
        cart0 = keplerian_to_cartesian(initial_state, nd.MU_EARTH)
        r0 = cart0[:3]
        v0 = cart0[3:6]
    else:
        cart0 = mee_to_cartesian(initial_state, nd.MU_EARTH)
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
    )
