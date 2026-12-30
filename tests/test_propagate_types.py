import numpy as np

from ilf.converters import (
    cartesian_to_keplerian,
    cartesian_to_mee,
    keplerian_to_cartesian,
    mee_to_cartesian,
)
from ilf.nondim import (
    TU,
    dimensionalize_cartesian,
    nondimensionalize_cartesian,
)
from ilf.orbit import propagate_lagrange_kep, propagate_lagrange_mee


def test_kep_propagation():
    # tests lagrange coefficient solver and universal Kepler
    r0 = np.array([7000, -12124, 1e-12]) * 1e3
    v0 = np.array([2.6679, 4.6210, 0]) * 1e3
    cart0 = np.concatenate((r0, v0))
    t = 3600

    # nondimensional computational loop as implemented by lagrange propagator
    cart0_nd = nondimensionalize_cartesian(cart0)
    t_nd = t / TU  # convert to minutes for nondimensionalization

    r_expect = np.array([-3296.8, 7413.9, 0]) * 1e3
    v_expect = np.array([-8.2977, -0.96309, 0]) * 1e3
    cart_expect = np.concatenate((r_expect, v_expect))

    kep0_nd = cartesian_to_keplerian(cart0_nd, 1.0)
    kepf_nd = propagate_lagrange_kep(t_nd, kep0_nd)

    cartf_nd = keplerian_to_cartesian(kepf_nd, 1.0)
    cartf = dimensionalize_cartesian(cartf_nd)

    assert np.allclose(cartf, cart_expect, rtol=1e-2)


def test_mee_propagation():
    # tests lagrange coefficient solver and universal Kepler
    r0 = np.array([7000, -12124, 0]) * 1e3
    v0 = np.array([2.6679, 4.6210, 0]) * 1e3
    cart0 = np.concatenate((r0, v0))
    t = 3600

    # nondimensional computational loop as implemented by lagrange propagator
    cart0_nd = nondimensionalize_cartesian(cart0)
    t_nd = t / TU  # convert to minutes for nondimensionalization

    r_expect = np.array([-3296.8, 7413.9, 0]) * 1e3
    v_expect = np.array([-8.2977, -0.96309, 0]) * 1e3
    cart_expect = np.concatenate((r_expect, v_expect))

    mee0_nd = cartesian_to_mee(cart0_nd, 1.0)
    meef_nd = propagate_lagrange_mee(t_nd, mee0_nd)

    cartf_nd = mee_to_cartesian(meef_nd, 1.0)
    cartf = dimensionalize_cartesian(cartf_nd)

    assert np.allclose(cartf, cart_expect, rtol=1e-2)
