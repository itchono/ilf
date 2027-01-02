import jax.numpy as jnp
import numpy as np
import pytest

from ilf import nondim as nd
from ilf.converters import (
    cartesian_to_keplerian,
    cartesian_to_mee,
    keplerian_to_cartesian,
    keplerian_to_mee,
    mee_to_cartesian,
    mee_to_keplerian,
)
from ilf.orbit import (
    propagate_lagrange_cart,
    propagate_lagrange_kep,
    propagate_lagrange_mee,
)
from ilf.states import (
    STATE_TYPES,
    apply_impulse,
    dimensionalize_state,
    from_cartesian,
    from_mee,
    nondimensionalize_state,
    propagate_state,
    to_cartesian,
    to_mee,
)

KEP_CANONICAL = jnp.array([1.2, 0.1, 0.5, 0.8, 1.1, 0.7])


def _canonical_states() -> dict[str, jnp.ndarray]:
    """Canonical test states in each representation."""
    kep = KEP_CANONICAL
    cart = keplerian_to_cartesian(kep, 1.0)
    mee = keplerian_to_mee(kep)
    return {"cartesian": cart, "kep": kep, "mee": mee}


def test_conversion_helpers_match_converters_and_preserve_semantics():
    states = _canonical_states()
    cart, kep, mee = states["cartesian"], states["kep"], states["mee"]

    assert np.allclose(to_mee(cart, "cartesian"), cartesian_to_mee(cart, 1.0))
    # keplerian_to_mee must not rescale a.
    mee_from_kep = to_mee(kep, "kep")
    assert np.allclose(mee_from_kep, keplerian_to_mee(kep))
    assert float(mee_from_kep[0]) == pytest.approx(float(kep[0]))
    assert np.allclose(to_mee(mee, "mee"), mee)

    assert np.allclose(from_mee(mee, "kep"), mee_to_keplerian(mee))
    assert np.allclose(from_mee(mee, "cartesian"), mee_to_cartesian(mee, 1.0))
    assert np.allclose(from_mee(mee, "mee"), mee)

    assert np.allclose(from_cartesian(cart, "kep"), cartesian_to_keplerian(cart, 1.0))
    assert np.allclose(from_cartesian(cart, "mee"), cartesian_to_mee(cart, 1.0))
    assert np.allclose(from_cartesian(cart, "cartesian"), cart)

    for state_type, state in states.items():
        assert np.allclose(to_cartesian(state, state_type), cart)


@pytest.mark.parametrize("state_type", STATE_TYPES)
def test_round_trip_conversions(state_type):
    states = _canonical_states()
    state = states[state_type]

    # Round trip through every other representation returns the same state.
    for other in STATE_TYPES:
        converted = to_cartesian(state, state_type)
        via_cart = from_cartesian(converted, other)
        back_cart = to_cartesian(via_cart, other)
        assert np.allclose(back_cart, converted, atol=1e-12)

    # Round trip through MEE specifically.
    mee = to_mee(state, state_type)
    back_cart = to_cartesian(from_mee(mee, state_type), state_type)
    assert np.allclose(back_cart, to_cartesian(state, state_type), atol=1e-12)


def test_to_cartesian_uses_mu_for_dimensional_elements():
    kep_dim = KEP_CANONICAL.at[0].mul(nd.LU)
    expected = keplerian_to_cartesian(kep_dim, nd.MU_EARTH)
    assert np.allclose(to_cartesian(kep_dim, "kep", mu=nd.MU_EARTH), expected)

    cart_dim = expected
    expected_mee = cartesian_to_mee(cart_dim, nd.MU_EARTH)
    assert np.allclose(to_mee(cart_dim, "cartesian", mu=nd.MU_EARTH), expected_mee)


@pytest.mark.parametrize("state_type", STATE_TYPES)
def test_nondimensionalize_dimensionalize_round_trip(state_type):
    states = _canonical_states()
    canonical = states[state_type]

    dimensional = dimensionalize_state(canonical, state_type)
    if state_type == "cartesian":
        assert np.allclose(dimensional[:3] / nd.LU, canonical[:3])
        assert np.allclose(dimensional[3:] * nd.TU / nd.LU, canonical[3:])
    else:
        assert float(dimensional[0]) == pytest.approx(float(canonical[0]) * float(nd.LU))
        assert np.allclose(dimensional[1:], canonical[1:])

    back = nondimensionalize_state(dimensional, state_type)
    assert np.allclose(back, canonical, atol=1e-12)

    if state_type == "cartesian":
        assert np.allclose(
            nondimensionalize_state(dimensional, state_type),
            nd.nondimensionalize_cartesian(dimensional),
        )
        assert np.allclose(
            dimensionalize_state(canonical, state_type),
            nd.dimensionalize_cartesian(canonical),
        )
    else:
        assert np.allclose(
            nondimensionalize_state(dimensional, state_type),
            nd.nondimensionalize_elements(dimensional),
        )
        assert np.allclose(
            dimensionalize_state(canonical, state_type),
            nd.dimensionalize_elements(canonical),
        )


def test_apply_impulse_each_state_type():
    states = _canonical_states()
    dv = jnp.array([0.01, -0.02, 0.03])

    cart_post = apply_impulse(states["cartesian"], dv, "cartesian")
    assert np.allclose(cart_post[:3], states["cartesian"][:3])
    assert np.allclose(cart_post[3:], states["cartesian"][3:] + dv)

    for state_type in ("kep", "mee"):
        state = states[state_type]
        pre_cart = to_cartesian(state, state_type)
        post = apply_impulse(state, dv, state_type)
        post_cart = to_cartesian(post, state_type)

        assert np.allclose(post_cart[:3], pre_cart[:3], atol=1e-10)
        assert np.allclose(post_cart[3:], pre_cart[3:] + dv, atol=1e-10)

    # Impulse helper with dimensional elements and dimensional mu.
    kep_dim = states["kep"].at[0].mul(nd.LU)
    dv_dim = jnp.array([10.0, -20.0, 30.0])
    post_dim = apply_impulse(kep_dim, dv_dim, "kep", mu=nd.MU_EARTH)
    post_cart = to_cartesian(post_dim, "kep", mu=nd.MU_EARTH)
    pre_cart = to_cartesian(kep_dim, "kep", mu=nd.MU_EARTH)
    assert np.allclose(post_cart[3:], pre_cart[3:] + dv_dim, atol=1e-8)


def test_propagate_state_matches_analytic_each_state_type():
    states = _canonical_states()
    dt = 0.7
    expected_cart = propagate_lagrange_cart(dt, states["cartesian"])
    assert np.allclose(propagate_state(dt, states["cartesian"], "cartesian"), expected_cart)
    assert np.allclose(
        propagate_state(dt, states["kep"], "kep"),
        propagate_lagrange_kep(dt, states["kep"]),
    )
    assert np.allclose(
        propagate_state(dt, states["mee"], "mee"),
        propagate_lagrange_mee(dt, states["mee"]),
    )

    for state_type, state in states.items():
        propagated = propagate_state(dt, state, state_type)
        assert np.allclose(
            to_cartesian(propagated, state_type), expected_cart, atol=1e-10
        )


def test_propagate_state_circular_quarter_period_and_reversibility():
    period = 2.0 * np.pi
    quarter = period / 4.0
    circular_states = {
        "cartesian": jnp.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
        "kep": jnp.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        "mee": jnp.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    }
    expected_r = np.array([0.0, 1.0, 0.0])

    for state_type, state in circular_states.items():
        after = propagate_state(quarter, state, state_type)
        cart_after = np.asarray(to_cartesian(after, state_type))
        assert np.allclose(cart_after[:3], expected_r, atol=1e-10)
        assert np.allclose(cart_after[3:], [-1.0, 0.0, 0.0], atol=1e-10)

        back = propagate_state(-quarter, after, state_type)
        assert np.allclose(
            to_cartesian(back, state_type),
            to_cartesian(state, state_type),
            atol=1e-10,
        )


def test_propagate_state_with_cartesian_propagator_callback():
    states = _canonical_states()
    seen = []

    def fake_propagator(dt, cart):
        seen.append((float(dt), np.asarray(cart).shape))
        return cart.at[0].add(dt)

    for state_type, state in states.items():
        out = propagate_state(
            0.25, state, state_type, cartesian_propagator=fake_propagator
        )
        expected_cart = to_cartesian(state, state_type).at[0].add(0.25)
        assert np.allclose(
            to_cartesian(out, state_type), expected_cart, atol=1e-10
        )
    assert len(seen) == 3
    assert all(shape == (6,) and dt == 0.25 for dt, shape in seen)


def test_invalid_state_type_raises():
    state = _canonical_states()["cartesian"]
    for fn in (
        lambda: to_mee(state, "bogus"),
        lambda: from_mee(state, "bogus"),
        lambda: to_cartesian(state, "bogus"),
        lambda: from_cartesian(state, "bogus"),
        lambda: apply_impulse(state, jnp.zeros(3), "bogus"),
        lambda: nondimensionalize_state(state, "bogus"),
        lambda: dimensionalize_state(state, "bogus"),
        lambda: propagate_state(0.1, state, "bogus"),
    ):
        with pytest.raises(ValueError, match="Unknown state_type"):
            fn()
