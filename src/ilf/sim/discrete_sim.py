"""Fixed-target two-body discrete guidance simulator.

Propagates a guidance law with analytic two-body Lagrange motion between
impulses against a static target. :func:`propagate_discrete_guidance` returns
``(ImpulseSequence, clf_values)``; alternate simulators with J2 propagation
and/or a moving target return :class:`ilf.trajectory.DiscreteResult` (see
:mod:`ilf.sim.discrete_sim_j2` and :mod:`ilf.sim.rendezvous_sim`).
"""

import jax
import jax.numpy as jnp
import numpy as np

import ilf.nondim as nd

from ..guidance.framework import DiscreteGuidance
from ..sequence import ImpulseSequence
from ..states import (
    apply_impulse,
    nondimensionalize_state,
    propagate_state,
    to_cartesian,
)


def propagate_discrete_guidance(
    guidance: DiscreteGuidance,
    initial_state: jax.Array,
    target_state: jax.Array,
    conv_tol: float,
    max_steps: int = 50,
) -> tuple[ImpulseSequence, jax.Array]:
    """
    Propagate a discrete guidance law to generate an impulse sequence.

    Give states and target in dimensional units; guidance law will handle nondimensionalization internally.

    Guidance parameters will also be nondimensionalized internally.

    Steps run until the CLF at the start of a step is at most ``conv_tol`` or
    ``max_steps`` is reached. A step that produces a non-finite wait time,
    impulse, state, or CLF is excluded and stops execution; the returned
    sequence is always the finite active prefix.

    Returns
    -------
    ImpulseSequence:
        The executed impulse sequence (possibly empty if the initial state
        already satisfies the convergence tolerance).
    jax.Array:
        CLF values aligned as ``[clf_initial, clf_after_step_0, ...]`` with
        length ``len(sequence) + 1``. When the initial CLF is finite, all
        returned values are finite. A non-converged run with
        ``len(sequence) < max_steps`` stopped early because a non-finite step
        was excluded.
    """
    (r0, v0, impulse_times, impulse_vals, mu), clf_values, active = pdg_jit(
        guidance, initial_state, target_state, conv_tol, max_steps
    )

    # Trim to the contiguous executed (active, finite) prefix. The explicit
    # mask avoids relying on impulse times, which repeat in the noop padding
    # and become NaN as soon as a later step is non-finite.
    active_np = np.asarray(active, dtype=bool)
    inactive = np.flatnonzero(~active_np)
    n_active = int(inactive[0]) if inactive.size else int(active_np.size)
    impulse_times = impulse_times[:n_active]
    impulse_vals = impulse_vals[:n_active]
    clf_values = clf_values[: n_active + 1]

    return ImpulseSequence(r0, v0, impulse_times, impulse_vals, mu), clf_values


@jax.jit(static_argnames=("conv_tol", "max_steps"))
def pdg_jit(
    guidance: DiscreteGuidance,
    initial_state: jax.Array,
    target_state: jax.Array,
    conv_tol: float,
    max_steps: int,
) -> tuple[tuple, jax.Array, jax.Array]:
    """
    JIT helper; returns fixed-length ``max_steps`` arrays plus an ``active``
    mask identifying executed finite steps. The wrapper trims to the active
    prefix outside the JIT boundary.
    """
    assert not guidance._is_dimensional
    state_type = guidance.state_type

    initial_state_nd = nondimensionalize_state(initial_state, state_type)
    target_state_nd = nondimensionalize_state(target_state, state_type)

    # guidance loop: calculate wait, propagate until wait, apply impulse, repeat
    def scan_body(
        carry: tuple[jax.Array, jax.Array],
        _,
    ) -> tuple[tuple[jax.Array, jax.Array], tuple[float, jax.Array, float, bool]]:
        state_nd, failed = carry
        curr_clf = guidance.clf(state_nd, target_state_nd)
        curr_clf_finite = jnp.isfinite(curr_clf)

        def op_branch(inner_carry):
            state_c, _ = inner_carry
            # Calculate the wait time until the next impulse
            wait_time = guidance.calculate_wait(state_c, target_state_nd)

            maneuver_state = propagate_state(wait_time, state_c, state_type)

            # apply impulse
            delta_v = guidance.calculate_impulse(maneuver_state, target_state_nd)
            new_state_after_impulse = apply_impulse(
                maneuver_state, delta_v, state_type
            )

            clf_value = guidance.clf(new_state_after_impulse, target_state_nd)

            step_finite = (
                jnp.isfinite(wait_time)
                & jnp.all(jnp.isfinite(maneuver_state))
                & jnp.all(jnp.isfinite(delta_v))
                & jnp.all(jnp.isfinite(new_state_after_impulse))
                & jnp.isfinite(clf_value)
            )

            def valid_branch(_):
                return (
                    new_state_after_impulse,
                    jnp.asarray(False),
                ), (wait_time, delta_v, clf_value, jnp.asarray(True))

            def invalid_branch(_):
                # Exclude the non-finite step, freeze the last finite state,
                # and stop subsequent iterations via the failed flag.
                return (
                    state_c,
                    jnp.asarray(True),
                ), (
                    jnp.asarray(0.0),
                    jnp.zeros(3),
                    curr_clf,
                    jnp.asarray(False),
                )

            return jax.lax.cond(
                step_finite, valid_branch, invalid_branch, operand=None
            )

        def noop_branch(inner_carry):
            state_c, failed_c = inner_carry
            # Stop retrying if the current CLF itself is non-finite.
            next_failed = failed_c | jnp.logical_not(curr_clf_finite)
            return (
                state_c,
                next_failed,
            ), (
                jnp.asarray(0.0),
                jnp.zeros(3),
                curr_clf,
                jnp.asarray(False),
            )

        should_operate = (
            curr_clf_finite & (curr_clf > conv_tol) & jnp.logical_not(failed)
        )
        return jax.lax.cond(should_operate, op_branch, noop_branch, carry)

    # Run the scan for the determined number of steps
    _, scan_results = jax.lax.scan(
        scan_body,
        (initial_state_nd, jnp.asarray(False)),
        length=max_steps,
    )

    wait_times, delta_vs, clf_after, active = scan_results
    impulse_times = jnp.cumsum(wait_times) * nd.TU
    impulse_vals = delta_vs * nd.LU / nd.TU
    clf_values = jnp.concatenate(
        [
            jnp.array([guidance.clf(initial_state_nd, target_state_nd)]),
            clf_after,
        ]
    )

    # finally, get r0, v0 for ImpulseSequence
    cart0 = to_cartesian(initial_state, state_type, mu=nd.MU_EARTH)
    r0 = cart0[:3]
    v0 = cart0[3:6]

    return (
        (r0, v0, impulse_times, impulse_vals, nd.MU_EARTH),
        clf_values,
        active,
    )
