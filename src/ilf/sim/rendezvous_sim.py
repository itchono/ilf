"""Discrete guidance simulator for moving-target rendezvous.

This mirrors :mod:`ilf.sim.discrete_sim` (``pdg_jit``) but advances the target
state alongside the chaser under two-body motion and optionally applies Naasz
target-SMA phasing augmentation at each step. The original static-target
simulator is left untouched.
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
    mee_to_keplerian,
)
from ..guidance.framework import DiscreteGuidance
from ..guidance.phasing import augment_target_naasz, delta_angle
from ..orbit import (
    propagate_lagrange_cart,
    propagate_lagrange_kep,
    propagate_lagrange_mee,
)
from ..sequence import ImpulseSequence


@dataclass
class RendezvousDiagnostics:
    """
    Per-impulse diagnostics from the moving-target rendezvous simulator.

    Times are dimensional seconds and separations are dimensional metres; MEE
    states and semi-major axes are nondimensional canonical quantities.

    Attributes
    ----------
    impulse_times : np.ndarray
        Cumulative impulse epochs in seconds, shape ``(n,)``.
    phase_diff_before : np.ndarray
        Wrapped chaser-minus-target true longitude at the start of each step,
        shape ``(n,)`` (rad). This is the phase error seen by Naasz phasing.
    phase_diff_at_impulse : np.ndarray
        Wrapped phase difference at each impulse epoch (after the wait, before
        the impulse), shape ``(n,)`` (rad).
    augmented_target_sma : np.ndarray
        Target semi-major axis used for each step's guidance, shape ``(n,)``
        (canonical LU). Equals the actual target SMA when phasing is off.
    actual_target_sma : np.ndarray
        Actual target semi-major axis at the start of each step, shape ``(n,)``
        (canonical LU).
    separation_at_impulse : np.ndarray
        Chaser-target position separation at each impulse epoch (before the
        impulse), shape ``(n,)`` (m).
    chaser_mee_at_impulse : np.ndarray
        Pre-impulse chaser MEE at each impulse epoch, shape ``(n, 6)``
        (canonical units).
    target_mee_at_impulse : np.ndarray
        Target MEE at each impulse epoch, shape ``(n, 6)`` (canonical units).
    augmented_target_mee_before : np.ndarray
        Target MEE passed to guidance at the start of each step, shape
        ``(n, 6)`` (canonical units).
    clf_before : np.ndarray
        CLF at the start of each executed step against the step target, shape
        ``(n,)``.
    clf_after : np.ndarray
        CLF after each executed impulse against the step target, shape
        ``(n,)``.
    final_clf : float
        CLF at the final epoch against the freshly evaluated target (augmented
        if phasing is active).
    converged : bool
        Whether ``final_clf <= conv_tol``.
    steps_executed : int
        Number of executed impulses ``n``.
    """

    impulse_times: np.ndarray
    phase_diff_before: np.ndarray
    phase_diff_at_impulse: np.ndarray
    augmented_target_sma: np.ndarray
    actual_target_sma: np.ndarray
    separation_at_impulse: np.ndarray
    chaser_mee_at_impulse: np.ndarray
    target_mee_at_impulse: np.ndarray
    augmented_target_mee_before: np.ndarray
    clf_before: np.ndarray
    clf_after: np.ndarray
    final_clf: float
    converged: bool
    steps_executed: int


def _to_mee(state: jax.Array, state_type: str) -> jax.Array:
    """Convert a canonical state to nondimensional MEE."""
    if state_type == "cartesian":
        return cartesian_to_mee(state, 1.0)
    if state_type == "kep":
        return keplerian_to_mee(state)
    return state


def _from_mee(mee: jax.Array, state_type: str) -> jax.Array:
    """Convert a nondimensional MEE state to the guidance state type."""
    if state_type == "mee":
        return mee
    if state_type == "kep":
        return mee_to_keplerian(mee)
    return mee_to_cartesian(mee, 1.0)


def _to_cartesian(state: jax.Array, state_type: str) -> jax.Array:
    """Convert a canonical state to canonical Cartesian state."""
    if state_type == "cartesian":
        return state
    if state_type == "kep":
        return keplerian_to_cartesian(state, 1.0)
    return mee_to_cartesian(state, 1.0)


def _propagate_state(
    dt: float, state: jax.Array, state_type: str
) -> jax.Array:
    """Propagate a canonical state by ``dt`` canonical time units."""
    if state_type == "cartesian":
        return propagate_lagrange_cart(dt, state)
    if state_type == "kep":
        return propagate_lagrange_kep(dt, state)
    return propagate_lagrange_mee(dt, state)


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


def propagate_discrete_guidance_rendezvous(
    guidance: DiscreteGuidance,
    initial_state: jax.Array,
    target_state: jax.Array,
    conv_tol: float,
    max_steps: int = 50,
    phasing_k: float = 0.0,
) -> tuple[ImpulseSequence, jax.Array, RendezvousDiagnostics]:
    """
    Propagate a discrete guidance law against a moving target.

    This mirrors :func:`ilf.sim.discrete_sim.propagate_discrete_guidance`:
    states and targets are given in dimensional units (``a`` in metres for
    element states, Cartesian in metres and metres per second), the guidance
    law nondimensionalizes internally, and returned impulses are dimensional
    (times in seconds, delta-v in metres per second). Between impulses the
    target is advanced with the same two-body propagator as the chaser.

    When ``phasing_k > 0``, at the start of each step the target MEE is
    augmented with :func:`ilf.guidance.phasing.augment_target_naasz` using the
    current chaser and target true longitudes. That single augmented target is
    then passed consistently to ``guidance.clf``, ``guidance.calculate_wait``,
    and ``guidance.calculate_impulse`` for the step, and is held fixed during
    the effectivity wait scan (matching the legacy ``fbqlaw`` convention).
    When ``phasing_k == 0``, the actual propagated target is used.

    The loop stops when the CLF at the start of a step (against the step
    target, i.e. augmented when phasing is active) is at most ``conv_tol`` or
    after ``max_steps`` impulses.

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

    Returns
    -------
    ImpulseSequence
        Trimmed impulse sequence in dimensional units.
    jax.Array
        CLF values of length ``len(sequence) + 1``: the initial CLF against
        the actual initial target (matching the legacy table convention),
        followed by the post-impulse CLF for each executed step against that
        step's target.
    RendezvousDiagnostics
        Per-impulse phasing, separation, element, and CLF diagnostics.
    """
    (
        r0,
        v0,
        wait_times_nd,
        delta_vs_nd,
        clf_after,
        active,
        phase_before,
        phase_imp,
        aug_sma,
        actual_sma,
        sep_nd,
        ch_mee_imp,
        tg_mee_imp,
        aug_mee_before,
        clf_before,
        initial_clf_actual,
        final_clf,
    ) = _rendezvous_jit(
        guidance,
        initial_state,
        target_state,
        conv_tol,
        max_steps,
        phasing_k,
    )

    active_np = np.asarray(active, dtype=bool)
    n = int(np.count_nonzero(active_np))

    wait_times_np = np.asarray(wait_times_nd)[:n]
    impulse_times = np.cumsum(wait_times_np) * float(nd.TU)
    impulse_vals = np.asarray(delta_vs_nd)[:n] * float(nd.LU / nd.TU)
    clf_after_np = np.asarray(clf_after)[:n]
    clf_values = jnp.concatenate(
        [
            jnp.asarray([np.asarray(initial_clf_actual)]),
            jnp.asarray(clf_after_np),
        ]
    )

    diagnostics = RendezvousDiagnostics(
        impulse_times=np.asarray(impulse_times),
        phase_diff_before=np.asarray(phase_before)[:n],
        phase_diff_at_impulse=np.asarray(phase_imp)[:n],
        augmented_target_sma=np.asarray(aug_sma)[:n],
        actual_target_sma=np.asarray(actual_sma)[:n],
        separation_at_impulse=np.asarray(sep_nd)[:n] * float(nd.LU),
        chaser_mee_at_impulse=np.asarray(ch_mee_imp)[:n],
        target_mee_at_impulse=np.asarray(tg_mee_imp)[:n],
        augmented_target_mee_before=np.asarray(aug_mee_before)[:n],
        clf_before=np.asarray(clf_before)[:n],
        clf_after=clf_after_np,
        final_clf=float(final_clf),
        converged=bool(float(final_clf) <= conv_tol),
        steps_executed=n,
    )

    sequence = ImpulseSequence(
        r0=np.asarray(r0),
        v0=np.asarray(v0),
        impulse_times=jnp.asarray(impulse_times),
        impulse_vals=jnp.asarray(impulse_vals),
        mu=nd.MU_EARTH,
    )
    return sequence, clf_values, diagnostics


@jax.jit(static_argnames=("conv_tol", "max_steps"))
def _rendezvous_jit(
    guidance: DiscreteGuidance,
    initial_state: jax.Array,
    target_state: jax.Array,
    conv_tol: float,
    max_steps: int,
    phasing_k: float,
) -> tuple:
    """
    JIT helper for :func:`propagate_discrete_guidance_rendezvous`.

    Returns fixed-length ``max_steps`` arrays; the wrapper trims by active
    step flags.
    """
    assert not guidance._is_dimensional
    state_type = guidance.state_type

    if state_type == "cartesian":
        initial_state_nd = nd.nondimensionalize_cartesian(initial_state)
        target_state_nd = nd.nondimensionalize_cartesian(target_state)
    else:
        initial_state_nd = nd.nondimensionalize_elements(initial_state)
        target_state_nd = nd.nondimensionalize_elements(target_state)

    initial_clf_actual = guidance.clf(initial_state_nd, target_state_nd)

    def scan_body(carry, _):
        state_nd, target_nd, _elapsed_nd = carry

        ch_mee_before = _to_mee(state_nd, state_type)
        tg_mee_before = _to_mee(target_nd, state_type)
        aug_mee_before = augment_target_naasz(
            ch_mee_before, tg_mee_before, phasing_k
        )
        aug_target_state = _from_mee(aug_mee_before, state_type)
        step_target = jnp.where(phasing_k > 0.0, aug_target_state, target_nd)
        step_target_mee = jnp.where(
            phasing_k > 0.0, aug_mee_before, tg_mee_before
        )

        curr_clf = guidance.clf(state_nd, step_target)
        phase_before = delta_angle(ch_mee_before[5], tg_mee_before[5])

        def op_branch(inner_carry):
            state_c, target_c, elapsed_c = inner_carry
            wait_time = guidance.calculate_wait(state_c, step_target)

            maneuver_state = _propagate_state(wait_time, state_c, state_type)
            maneuver_target = _propagate_state(wait_time, target_c, state_type)

            delta_v = guidance.calculate_impulse(maneuver_state, step_target)
            new_state = _apply_impulse(maneuver_state, delta_v, state_type)
            clf_value = guidance.clf(new_state, step_target)
            new_elapsed = elapsed_c + wait_time

            ch_mee_imp = _to_mee(maneuver_state, state_type)
            tg_mee_imp = _to_mee(maneuver_target, state_type)
            phase_imp = delta_angle(ch_mee_imp[5], tg_mee_imp[5])
            ch_cart_imp = _to_cartesian(maneuver_state, state_type)
            tg_cart_imp = _to_cartesian(maneuver_target, state_type)
            sep_nd = jnp.linalg.norm(ch_cart_imp[:3] - tg_cart_imp[:3])

            outputs = (
                wait_time,
                delta_v,
                clf_value,
                jnp.asarray(True),
                phase_before,
                phase_imp,
                step_target_mee[0],
                tg_mee_before[0],
                sep_nd,
                ch_mee_imp,
                tg_mee_imp,
                step_target_mee,
                curr_clf,
            )
            return (new_state, maneuver_target, new_elapsed), outputs

        def noop_branch(inner_carry):
            zeros6 = jnp.zeros(6)
            outputs = (
                jnp.asarray(0.0),
                jnp.zeros(3),
                curr_clf,
                jnp.asarray(False),
                phase_before,
                phase_before,
                step_target_mee[0],
                tg_mee_before[0],
                jnp.asarray(0.0),
                zeros6,
                zeros6,
                step_target_mee,
                curr_clf,
            )
            return inner_carry, outputs

        return jax.lax.cond(
            curr_clf > conv_tol, op_branch, noop_branch, carry
        )

    final_carry, scan_out = jax.lax.scan(
        scan_body,
        (initial_state_nd, target_state_nd, jnp.asarray(0.0)),
        length=max_steps,
    )
    (
        wait_times_nd,
        delta_vs_nd,
        clf_after,
        active,
        phase_before,
        phase_imp,
        aug_sma,
        actual_sma,
        sep_nd,
        ch_mee_imp,
        tg_mee_imp,
        aug_mee_before,
        clf_before,
    ) = scan_out

    final_state_nd, final_target_nd, _ = final_carry
    final_ch_mee = _to_mee(final_state_nd, state_type)
    final_tg_mee = _to_mee(final_target_nd, state_type)
    final_aug_mee = augment_target_naasz(
        final_ch_mee, final_tg_mee, phasing_k
    )
    final_aug_state = _from_mee(final_aug_mee, state_type)
    final_target_state = jnp.where(
        phasing_k > 0.0, final_aug_state, final_target_nd
    )
    final_clf = guidance.clf(final_state_nd, final_target_state)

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
        phase_before,
        phase_imp,
        aug_sma,
        actual_sma,
        sep_nd,
        ch_mee_imp,
        tg_mee_imp,
        aug_mee_before,
        clf_before,
        initial_clf_actual,
        final_clf,
    )
