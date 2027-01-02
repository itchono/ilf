"""Discrete guidance simulator for moving-target rendezvous.

This mirrors :mod:`ilf.sim.discrete_sim` (``pdg_jit``) but advances the target
state alongside the chaser under two-body motion and optionally applies Naasz
target-SMA phasing augmentation at each step. The original static-target
simulator is left untouched.
"""

import jax
import jax.numpy as jnp
import numpy as np

import ilf.nondim as nd

from ..guidance.framework import DiscreteGuidance
from ..guidance.phasing import augment_target_naasz, delta_angle
from ..sequence import ImpulseSequence
from ..states import (
    apply_impulse,
    from_mee,
    nondimensionalize_state,
    propagate_state,
    to_cartesian,
    to_mee,
)
from ..trajectory import DiscreteResult, Trajectory


def _trajectory_times(total_tof: float, trajectory_samples: int) -> np.ndarray:
    """Return sample epochs covering ``[0, total_tof]``."""
    if total_tof > 0.0:
        if trajectory_samples < 2:
            raise ValueError("trajectory_samples must be >= 2 for positive ToF.")
        return np.linspace(0.0, total_tof, int(trajectory_samples))
    return np.array([0.0], dtype=float)


def _target_trajectory(
    target_cart: jax.Array, times: np.ndarray, mu: float
) -> Trajectory:
    """Propagate an initial Cartesian target state over ``times``."""
    cart = np.asarray(target_cart, dtype=float)
    target_sequence = ImpulseSequence(
        r0=jnp.asarray(cart[:3]),
        v0=jnp.asarray(cart[3:]),
        impulse_times=jnp.zeros((0,)),
        impulse_vals=jnp.zeros((0, 3)),
        mu=float(mu),
    )
    return target_sequence.to_trajectory(times=times)


def propagate_discrete_guidance_rendezvous(
    guidance: DiscreteGuidance,
    initial_state: jax.Array,
    target_state: jax.Array,
    conv_tol: float,
    max_steps: int = 50,
    phasing_k: float = 0.0,
    trajectory_samples: int = 500,
) -> DiscreteResult:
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
    trajectory_samples : int, optional
        Number of chaser and target trajectory samples over the time span.
        Default is 500.

    Returns
    -------
    DiscreteResult
        Result with the trimmed dimensional ``sequence``, Cartesian SI chaser
        ``trajectory`` and ``target_trajectory``, ``clf_values`` of length
        ``len(sequence) + 1`` (the initial CLF against the actual initial
        target followed by the post-impulse CLF for each executed step), and
        ``extras``/``metadata`` holding the per-step diagnostics in SI/radian
        units plus convergence information.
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
    clf_values = np.concatenate(
        [np.atleast_1d(np.asarray(initial_clf_actual)), clf_after_np]
    )

    sequence = ImpulseSequence(
        r0=np.asarray(r0),
        v0=np.asarray(v0),
        impulse_times=jnp.asarray(impulse_times),
        impulse_vals=jnp.asarray(impulse_vals),
        mu=nd.MU_EARTH,
    )

    total_tof = float(impulse_times[-1]) if n > 0 else 0.0
    times = _trajectory_times(total_tof, trajectory_samples)
    trajectory = sequence.to_trajectory(times=times)
    target_cart = to_cartesian(
        target_state, guidance.state_type, mu=float(nd.MU_EARTH)
    )
    target_trajectory = _target_trajectory(target_cart, times, float(nd.MU_EARTH))

    ch_mee_np = np.array(np.asarray(ch_mee_imp)[:n], dtype=float, copy=True)
    tg_mee_np = np.array(np.asarray(tg_mee_imp)[:n], dtype=float, copy=True)
    aug_mee_np = np.array(np.asarray(aug_mee_before)[:n], dtype=float, copy=True)
    ch_mee_np[:, 0] *= float(nd.LU)
    tg_mee_np[:, 0] *= float(nd.LU)
    aug_mee_np[:, 0] *= float(nd.LU)

    final_clf_value = float(final_clf)
    converged = bool(final_clf_value <= conv_tol)
    extras = {
        "impulse_times": np.asarray(impulse_times, dtype=float),
        "phase_diff_before": np.asarray(phase_before)[:n],
        "phase_diff_at_impulse": np.asarray(phase_imp)[:n],
        "augmented_target_sma": np.asarray(aug_sma)[:n] * float(nd.LU),
        "actual_target_sma": np.asarray(actual_sma)[:n] * float(nd.LU),
        "separation_at_impulse": np.asarray(sep_nd)[:n] * float(nd.LU),
        "chaser_mee_at_impulse": ch_mee_np,
        "target_mee_at_impulse": tg_mee_np,
        "augmented_target_mee_before": aug_mee_np,
        "clf_before": np.asarray(clf_before)[:n],
        "clf_after": clf_after_np,
        "final_clf": final_clf_value,
        "converged": converged,
        "steps_executed": n,
    }
    metadata = {
        "phasing_k": float(phasing_k),
        "conv_tol": float(conv_tol),
        "max_steps": int(max_steps),
        "final_clf": final_clf_value,
        "converged": converged,
        "steps_executed": n,
        "state_type": guidance.state_type,
        "mu": float(nd.MU_EARTH),
    }
    return DiscreteResult(
        sequence=sequence,
        trajectory=trajectory,
        target_trajectory=target_trajectory,
        clf_values=clf_values,
        extras=extras,
        metadata=metadata,
    )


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

    initial_state_nd = nondimensionalize_state(initial_state, state_type)
    target_state_nd = nondimensionalize_state(target_state, state_type)

    initial_clf_actual = guidance.clf(initial_state_nd, target_state_nd)

    def scan_body(carry, _):
        state_nd, target_nd, _elapsed_nd = carry

        ch_mee_before = to_mee(state_nd, state_type)
        tg_mee_before = to_mee(target_nd, state_type)
        aug_mee_before = augment_target_naasz(
            ch_mee_before, tg_mee_before, phasing_k
        )
        aug_target_state = from_mee(aug_mee_before, state_type)
        step_target = jnp.where(phasing_k > 0.0, aug_target_state, target_nd)
        step_target_mee = jnp.where(
            phasing_k > 0.0, aug_mee_before, tg_mee_before
        )

        curr_clf = guidance.clf(state_nd, step_target)
        phase_before = delta_angle(ch_mee_before[5], tg_mee_before[5])

        def op_branch(inner_carry):
            state_c, target_c, elapsed_c = inner_carry
            wait_time = guidance.calculate_wait(state_c, step_target)

            maneuver_state = propagate_state(wait_time, state_c, state_type)
            maneuver_target = propagate_state(wait_time, target_c, state_type)

            delta_v = guidance.calculate_impulse(maneuver_state, step_target)
            new_state = apply_impulse(maneuver_state, delta_v, state_type)
            clf_value = guidance.clf(new_state, step_target)
            new_elapsed = elapsed_c + wait_time

            ch_mee_imp = to_mee(maneuver_state, state_type)
            tg_mee_imp = to_mee(maneuver_target, state_type)
            phase_imp = delta_angle(ch_mee_imp[5], tg_mee_imp[5])
            ch_cart_imp = to_cartesian(maneuver_state, state_type)
            tg_cart_imp = to_cartesian(maneuver_target, state_type)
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
    final_ch_mee = to_mee(final_state_nd, state_type)
    final_tg_mee = to_mee(final_target_nd, state_type)
    final_aug_mee = augment_target_naasz(
        final_ch_mee, final_tg_mee, phasing_k
    )
    final_aug_state = from_mee(final_aug_mee, state_type)
    final_target_state = jnp.where(
        phasing_k > 0.0, final_aug_state, final_target_nd
    )
    final_clf = guidance.clf(final_state_nd, final_target_state)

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
