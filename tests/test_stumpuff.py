import numpy as np

from ilf.nondim import MU_EARTH, TU, dimensionalize_rv, nondimensionalize_rv
from ilf.orbit import lagrange_coeffs, propagate_lagrange_dim


def test_curtis_example_3_7():
    # tests lagrange coefficient solver and universal Kepler
    r0 = np.array([7000, -12124, 0]) * 1e3
    v0 = np.array([2.6679, 4.6210, 0]) * 1e3
    t = 3600

    # nondimensional computational loop as implemented by lagrange propagator
    r0_nd, v0_nd = nondimensionalize_rv(r0, v0)
    t_nd = t / TU  # convert to minutes for nondimensionalization

    r_expect = np.array([-3296.8, 7413.9, 0]) * 1e3
    v_expect = np.array([-8.2977, -0.96309, 0]) * 1e3

    f, fdot, g, gdot = lagrange_coeffs(t_nd, r0_nd, v0_nd)
    r_nd = f * r0_nd + g * v0_nd
    v_nd = fdot * r0_nd + gdot * v0_nd

    r, v = dimensionalize_rv(r_nd, v_nd)

    f_expect = -0.54123
    g_expect = 184.35 / TU
    fdot_expect = -0.00055298 * TU
    gdot_expect = -1.6593

    # # answers are not exact due to Curtis rounding
    assert np.isclose(f, f_expect, rtol=1e-2)
    assert np.isclose(g, g_expect, rtol=1e-2)
    assert np.isclose(fdot, fdot_expect, rtol=1e-2)
    assert np.isclose(gdot, gdot_expect, rtol=1e-2)

    assert np.allclose(r, r_expect, rtol=1e-1)
    assert np.allclose(v, v_expect, rtol=1e-1)


def test_curtis_example_3_7_v2():
    # tests lagrange coefficient solver and universal Kepler
    r0 = np.array([7000, -12124, 0]) * 1e3
    v0 = np.array([2.6679, 4.6210, 0]) * 1e3
    t = 3600

    r, v = propagate_lagrange_dim(t, r0, v0, MU_EARTH)

    r_expect = np.array([-3296.8, 7413.9, 0]) * 1e3
    v_expect = np.array([-8.2977, -0.96309, 0]) * 1e3

    assert np.allclose(r, r_expect, rtol=1e-1)
    assert np.allclose(v, v_expect, rtol=1e-1)


def test_curtis_problem_3_20():
    r0 = np.array([20000, -105000, -19000]) * 1e3
    v0 = np.array([0.9, -3.4, -1.5]) * 1e3
    t = 7200

    r_expect = np.array([26338, -128750, -29656]) * 1e3
    v_expect = np.array([0.8628, -3.2116, -1.4613]) * 1e3

    r, v = propagate_lagrange_dim(t, r0, v0, MU_EARTH)

    assert np.allclose(r, r_expect, rtol=1e-1)
    assert np.allclose(v, v_expect, rtol=1e-1)


def test_propagation_equivalence():
    r0 = np.array([7000, -12124, 0]) * 1e3
    v0 = np.array([2.6679, 4.6210, 0]) * 1e3
    dt1 = 1000
    dt2 = 3600

    dt_combined = dt1 + dt2

    r1, v1 = propagate_lagrange_dim(dt1, r0, v0, MU_EARTH)
    r2, v2 = propagate_lagrange_dim(dt2, r1, v1, MU_EARTH)

    r_combined, v_combined = propagate_lagrange_dim(dt_combined, r0, v0, MU_EARTH)

    assert np.allclose(r2, r_combined, rtol=1e-1)
    assert np.allclose(v2, v_combined, rtol=1e-1)
