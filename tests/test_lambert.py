import numpy as np

from ilf.lambert import solve_lambert
from ilf.nondim import MU_EARTH


def test_curtis_example_5_2():
    r1 = np.array([5000, 10000, 2100]) * 1e3
    r2 = np.array([-14600, 2500, 7000]) * 1e3
    tof = 3600

    v1_expect = np.array([-5.9925, 1.9254, 3.2456]) * 1e3
    v2_expect = np.array([-3.3125, -4.1966, -0.38529]) * 1e3

    v1, v2 = solve_lambert(r1, r2, tof, MU_EARTH)

    assert np.allclose(v1, v1_expect, rtol=1e-4)
    assert np.allclose(v2, v2_expect, rtol=1e-4)
