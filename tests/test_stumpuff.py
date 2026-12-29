import numpy as np

from ilf.universal_vars import lagrange_coeffs


def test_curtis_example_3_7():
    # tests lagrange coefficient solver and universal Kepler
    r0 = np.array([7000, -12124, 0]) * 1e3
    v0 = np.array([2.6679, 4.6210, 0]) * 1e3
    t = 3600

    r_expect = np.array([-3296.8, 7413.9, 0]) * 1e3
    v_expect = np.array([-8.2977, -0.96309, 0]) * 1e3

    f, fdot, g, gdot = lagrange_coeffs(t, r0, v0, 3.986e14)
    r = f * r0 + g * v0
    v = fdot * r0 + gdot * v0

    f_expect = -0.54123
    g_expect = 184.35
    fdot_expect = -0.00055298
    gdot_expect = -1.6593

    # answers are not exact due to Curtis rounding
    assert np.isclose(f, f_expect, rtol=1e-2)
    assert np.isclose(g, g_expect, rtol=1e-2)
    assert np.isclose(fdot, fdot_expect, rtol=1e-2)
    assert np.isclose(gdot, gdot_expect, rtol=1e-2)

    assert np.allclose(r, r_expect, rtol=1e-1)
    assert np.allclose(v, v_expect, rtol=1e-1)
