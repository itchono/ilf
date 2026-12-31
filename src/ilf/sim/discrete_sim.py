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

    Returns
    -------
    ImpulseSequence:
        The generated impulse sequence.
    jax.Array:
        CLF values at the initial time and after each impulse.
    """
    (r0, v0, impulse_times, impulse_vals, mu), clf_values = pdg_jit(
        guidance, initial_state, target_state, conv_tol, max_steps
    )

    # trim off any trailing zeros in impulse_times and impulse_vals
    last_time = impulse_times[-1]
    last_valid_idx = np.count_nonzero(impulse_times < last_time) + 1
    impulse_times = impulse_times[:last_valid_idx]
    impulse_vals = impulse_vals[:last_valid_idx]
    clf_values = clf_values[: last_valid_idx + 1]

    return ImpulseSequence(r0, v0, impulse_times, impulse_vals, mu), clf_values


@jax.jit(static_argnames=("conv_tol", "max_steps"))
def pdg_jit(
    guidance: DiscreteGuidance,
    initial_state: jax.Array,
    target_state: jax.Array,
    conv_tol: float,
    max_steps: int,
) -> tuple[tuple, jax.Array]:
    """
    JIT helper; returns a shape with length equal to max_steps,
    so the final solution must be trimmed down outside the JIT boundary.
    """
    assert not guidance._is_dimensional
    state_type = guidance.state_type

    initial_state_nd = nondimensionalize_state(initial_state, state_type)
    target_state_nd = nondimensionalize_state(target_state, state_type)

    # guidance loop: calculate wait, propagate until wait, apply impulse, repeat
    def scan_body(
        state_nd: jax.Array,
        _,
    ) -> tuple[jax.Array, tuple[float, jax.Array, float]]:

        curr_clf = guidance.clf(state_nd, target_state_nd)

        def op_branch(state_nd):
            # Calculate the wait time until the next impulse
            wait_time = guidance.calculate_wait(state_nd, target_state_nd)

            maneuver_state = propagate_state(wait_time, state_nd, state_type)

            # apply impulse
            delta_v = guidance.calculate_impulse(maneuver_state, target_state_nd)
            new_state_after_impulse = apply_impulse(
                maneuver_state, delta_v, state_type
            )

            clf_value = guidance.clf(new_state_after_impulse, target_state_nd)

            return new_state_after_impulse, (wait_time, delta_v, clf_value)

        def noop_branch(state_nd):
            return state_nd, (0.0, jnp.zeros(3), curr_clf)

        return jax.lax.cond(curr_clf > conv_tol, op_branch, noop_branch, state_nd)

    # Run the scan for the determined number of steps
    _, scan_results = jax.lax.scan(scan_body, initial_state_nd, length=max_steps)

    impulse_times = jnp.cumsum(scan_results[0]) * nd.TU
    impulse_vals = scan_results[1] * nd.LU / nd.TU
    clf_values = jnp.concatenate(
        [
            jnp.array([guidance.clf(initial_state_nd, target_state_nd)]),
            scan_results[2],
        ]
    )

    # finally, get r0, v0 for ImpulseSequence
    cart0 = to_cartesian(initial_state, state_type, mu=nd.MU_EARTH)
    r0 = cart0[:3]
    v0 = cart0[3:6]

    return (r0, v0, impulse_times, impulse_vals, nd.MU_EARTH), clf_values


def generate_effectivity_plot(
    guidance: DiscreteGuidance,
    state: jax.Array,
    target: jax.Array,
):
    state_type = guidance.state_type
    curr_state_nd = nondimensionalize_state(state, state_type)
    target_state_nd = nondimensionalize_state(target, state_type)
    guidance.plot_effectivity_scan(curr_state_nd, target_state_nd)
