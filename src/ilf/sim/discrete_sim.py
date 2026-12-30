import jax
import jax.numpy as jnp

import ilf.nondim as nd

from ..converters import (
    cartesian_to_keplerian,
    cartesian_to_mee,
    keplerian_to_cartesian,
    mee_to_cartesian,
)
from ..guidance.discrete_guidance import DiscreteGuidance
from ..orbit import (
    propagate_lagrange_cart,
    propagate_lagrange_kep,
    propagate_lagrange_mee,
)
from ..sequence import ImpulseSequence


def propagate_discrete_guidance(
    guidance: DiscreteGuidance,
    initial_state: jax.Array,
    target_state: jax.Array,
    conv_tol: float,
    max_steps: int = 100,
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
    assert not guidance._is_dimensional

    match guidance.state_type:
        case "cartesian":
            initial_state_nd = nd.nondimensionalize_cartesian(initial_state)
            target_state_nd = nd.nondimensionalize_cartesian(target_state)

        case "kep" | "mee":
            initial_state_nd = nd.nondimensionalize_elements(initial_state)
            target_state_nd = nd.nondimensionalize_elements(target_state)

    # guidance loop: calculate wait, propagate until wait, apply impulse, repeat
    # compute: determine number of iterations to convergence using JAX while loop,
    # then extract data using JAX scan

    def while_body(
        carry: tuple[jax.Array, int],
    ) -> tuple[tuple[jax.Array, int], jax.Array]:
        state_nd, step = carry

        # Calculate the wait time until the next impulse
        wait_time = guidance.calculate_wait(state_nd, target_state_nd)

        match guidance.state_type:
            case "cartesian":
                maneuver_state = propagate_lagrange_cart(wait_time, state_nd)
            case "kep":
                maneuver_state = propagate_lagrange_kep(wait_time, state_nd)
            case "mee":
                maneuver_state = propagate_lagrange_mee(wait_time, state_nd)

        # apply impulse
        delta_v = guidance.calculate_impulse(maneuver_state, target_state_nd)

        match guidance.state_type:
            case "cartesian":
                new_state_after_impulse = maneuver_state.at[3:6].add(delta_v)
            case "kep":
                # Convert to Cartesian, apply impulse, convert back to Keplerian
                cart_state = keplerian_to_cartesian(maneuver_state, 1.0)
                new_cart_state = cart_state.at[3:6].add(delta_v)
                new_state_after_impulse = cartesian_to_keplerian(new_cart_state, 1.0)
            case "mee":
                # Convert to Cartesian, apply impulse, convert back to MEE
                cart_state = mee_to_cartesian(maneuver_state, 1.0)
                new_cart_state = cart_state.at[3:6].add(delta_v)
                new_state_after_impulse = cartesian_to_mee(new_cart_state, 1.0)

        return new_state_after_impulse, step + 1

    def while_cond(carry: tuple[jax.Array, int]) -> bool:
        state_nd, step = carry
        clf_value = guidance.clf(state_nd, target_state_nd)

        return (clf_value > conv_tol) & (step < max_steps)

    _, num_steps = jax.lax.while_loop(while_cond, while_body, (initial_state_nd, 0))

    # second pass: using scan to dump impulse wait times, delta-vs and CLF values
    def scan_body(
        state_nd: jax.Array,
        _,
    ) -> tuple[jax.Array, tuple[float, jax.Array, float]]:
        # Calculate the wait time until the next impulse
        wait_time = guidance.calculate_wait(state_nd, target_state_nd)

        match guidance.state_type:
            case "cartesian":
                maneuver_state = propagate_lagrange_cart(wait_time, state_nd)
            case "kep":
                maneuver_state = propagate_lagrange_kep(wait_time, state_nd)
            case "mee":
                maneuver_state = propagate_lagrange_mee(wait_time, state_nd)

        # apply impulse
        delta_v = guidance.calculate_impulse(maneuver_state, target_state_nd)

        match guidance.state_type:
            case "cartesian":
                new_state_after_impulse = maneuver_state.at[3:6].add(delta_v)
            case "kep":
                # Convert to Cartesian, apply impulse, convert back to Keplerian
                cart_state = keplerian_to_cartesian(maneuver_state, 1.0)
                new_cart_state = cart_state.at[3:6].add(delta_v)
                new_state_after_impulse = cartesian_to_keplerian(new_cart_state, 1.0)
            case "mee":
                # Convert to Cartesian, apply impulse, convert back to MEE
                cart_state = mee_to_cartesian(maneuver_state, 1.0)
                new_cart_state = cart_state.at[3:6].add(delta_v)
                new_state_after_impulse = cartesian_to_mee(new_cart_state, 1.0)

        clf_value = guidance.clf(new_state_after_impulse, target_state_nd)

        return new_state_after_impulse, (wait_time, delta_v, clf_value)

    # Run the scan for the determined number of steps
    _, scan_results = jax.lax.scan(scan_body, initial_state_nd, length=num_steps)

    impulse_times = jnp.cumsum(scan_results[0]) * nd.TU
    impulse_vals = scan_results[1] * nd.LU / nd.TU
    clf_values = jnp.concatenate(
        [
            jnp.array([guidance.clf(initial_state_nd, target_state_nd)]),
            scan_results[2],
        ]
    )

    # finally, get r0, v0 for ImpulseSequence
    match guidance.state_type:
        case "cartesian":
            r0 = initial_state[:3]
            v0 = initial_state[3:6]
        case "kep":
            cart0 = keplerian_to_cartesian(initial_state, nd.MU_EARTH)
            r0 = cart0[:3]
            v0 = cart0[3:6]
        case "mee":
            cart0 = mee_to_cartesian(initial_state, nd.MU_EARTH)
            r0 = cart0[:3]
            v0 = cart0[3:6]

    return ImpulseSequence(r0, v0, impulse_times, impulse_vals, nd.MU_EARTH), clf_values
