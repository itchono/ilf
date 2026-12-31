"""Tests for canonical J2 dynamics, secular rates, and J2-enabled propagation."""

import jax.numpy as jnp
import numpy as np
import pytest

from ilf.converters import (
    cartesian_to_keplerian,
    keplerian_to_cartesian,
    mee_to_cartesian,
    rot_lvlh_inertial,
)
from ilf.j2 import (
    J2_EARTH,
    R_EARTH,
    j2_accel_cart,
    kep_secular_j2,
    mee_j2_lvlh,
    propagate_rk4_j2,
)
from ilf.nondim import LU
from ilf.orbit import propagate_lagrange_cart

R_BODY_ND = R_EARTH / LU

# Paper test-case MEE (canonical) plus generic, circular equatorial states.
MEE_TEST_STATES = [
    [7164040.5518 / LU, 0.0019, 0.0, 0.0, 0.0, 5.3923],
    [1.10, 0.02, -0.03, 0.05, -0.04, 0.7],
    [1.25, -0.05, 0.02, -0.09, 0.07, 2.1],
    [1.05, 0.0, 0.0, 0.0, 0.0, 0.4],
]


def test_j2_constants_and_scaling():
    assert J2_EARTH == pytest.approx(1.08262668e-3, rel=0)
    assert R_EARTH == pytest.approx(6378.137e3, rel=0)
    assert R_BODY_ND == pytest.approx(1.0, rel=1e-15)


def test_j2_accel_cart_matches_analytic_formula():
    r = np.array([1.2, -0.3, 0.8])
    state = np.concatenate([r, [0.1, 0.2, 0.3]])
    expected = _analytic_j2_accel_cart(r, mu=1.0, j2=J2_EARTH, r_body=R_BODY_ND)
    got = np.asarray(j2_accel_cart(state, mu=1.0, j2=J2_EARTH, r_body=R_BODY_ND))
    # Let the function use its default scaling too.
    got_default = np.asarray(j2_accel_cart(state))
    assert np.allclose(got, expected, rtol=1e-14, atol=1e-16)
    assert np.allclose(got_default, expected, rtol=1e-14, atol=1e-16)


def test_j2_accel_cart_zero_disables_perturbation():
    state = np.array([1.2, -0.3, 0.8, 0.1, 0.2, 0.3])
    acc = np.asarray(j2_accel_cart(state, j2=0.0))
    assert np.all(acc == 0.0)


def test_j2_accel_cart_parameter_scaling():
    state = np.array([1.2, -0.3, 0.8, 0.1, 0.2, 0.3])
    base = np.asarray(j2_accel_cart(state, mu=1.0, j2=J2_EARTH, r_body=1.0))
    scaled_mu = np.asarray(j2_accel_cart(state, mu=2.0, j2=J2_EARTH, r_body=1.0))
    scaled_r = np.asarray(j2_accel_cart(state, mu=1.0, j2=J2_EARTH, r_body=0.5))
    assert np.allclose(scaled_mu, 2.0 * base, rtol=1e-14)
    assert np.allclose(scaled_r, 0.25 * base, rtol=1e-14)


def test_j2_accel_cart_velocity_independent_and_edge_states():
    r = np.array([1.0, 0.0, 0.0])
    acc_a = np.asarray(j2_accel_cart(np.concatenate([r, [0.0, 1.0, 0.0]])))
    acc_b = np.asarray(j2_accel_cart(np.concatenate([r, [0.3, -0.7, 0.2]])))
    assert np.allclose(acc_a, acc_b, rtol=1e-15, atol=0.0)
    # Circular equatorial: acceleration is purely radial and inward.
    assert acc_a[0] < 0.0
    assert acc_a[1] == pytest.approx(0.0, abs=1e-16)
    assert acc_a[2] == pytest.approx(0.0, abs=1e-16)
    # Polar orbit: z-axis formula reduces to (3 - 5) = -2 times z factor.
    polar = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    acc_polar = np.asarray(j2_accel_cart(polar))
    assert np.isfinite(acc_polar).all()


def test_mee_j2_lvlh_zero_disables_perturbation():
    mee = np.array(MEE_TEST_STATES[1])
    acc = np.asarray(mee_j2_lvlh(mee, j2=0.0))
    assert np.all(acc == 0.0)


@pytest.mark.parametrize("mee", MEE_TEST_STATES)
def test_mee_j2_lvlh_matches_cartesian_projection(mee):
    mee_j = np.asarray(mee, dtype=float)
    cart = np.asarray(mee_to_cartesian(mee_j, 1.0))
    acc_inertial = np.asarray(j2_accel_cart(cart, mu=1.0))
    acc_lvlh_from_cart = np.asarray(rot_lvlh_inertial(cart) @ acc_inertial)
    acc_lvlh = np.asarray(mee_j2_lvlh(mee_j, mu=1.0))
    assert np.allclose(acc_lvlh, acc_lvlh_from_cart, rtol=1e-12, atol=1e-14)


def test_kep_secular_j2_zero_and_formula():
    kep = np.array([1.1, 0.05, 0.6, 0.3, 0.7, 0.2])
    rates_zero = np.asarray(kep_secular_j2(kep, j2=0.0))
    assert np.all(rates_zero == 0.0)

    a, e, i = kep[:3]
    fac = J2_EARTH * R_BODY_ND**2
    expected_draan = (
        -1.5 * fac * np.cos(i) * (1 - e**2) ** (-2) * np.sqrt(1.0 / a**7)
    )
    expected_dargp = (
        0.75 * fac * (5 * np.cos(i) ** 2 - 1) * (1 - e**2) ** (-2)
        * np.sqrt(1.0 / a**7)
    )
    rates = np.asarray(kep_secular_j2(kep))
    assert np.allclose(rates[:3], 0.0, atol=0.0)
    assert rates[5] == 0.0
    assert rates[3] == pytest.approx(expected_draan, rel=1e-13)
    assert rates[4] == pytest.approx(expected_dargp, rel=1e-13)

    # Prograde orbit nodes regress (dRAAN < 0); retrograde precess.
    assert rates[3] < 0.0
    retro = np.asarray(kep_secular_j2([1.1, 0.05, 2.2, 0.3, 0.7, 0.2]))
    assert retro[3] > 0.0


def test_kep_secular_j2_matches_numerical_drift():
    # Canonical Keplerian state, propagate several orbits under full J2.
    kep0 = np.array([1.1, 0.05, 0.6, 0.3, 0.7, 0.2])
    cart0 = np.asarray(keplerian_to_cartesian(kep0, 1.0))
    period = 2 * np.pi * np.sqrt(kep0[0] ** 3)
    n_orbits = 10
    tof = n_orbits * period
    n_substeps = 128 * n_orbits

    cart_final = np.asarray(propagate_rk4_j2(tof, cart0, n_substeps=n_substeps))
    kep_final = np.asarray(cartesian_to_keplerian(cart_final, 1.0))

    rates = np.asarray(kep_secular_j2(kep0))
    expected_draan = rates[3] * tof
    expected_dargp = rates[4] * tof
    actual_draan = kep_final[3] - kep0[3]
    actual_dargp = kep_final[4] - kep0[4]

    assert actual_draan == pytest.approx(expected_draan, rel=1e-2)
    assert actual_dargp == pytest.approx(expected_dargp, rel=3e-2)


@pytest.mark.parametrize(
    "kep",
    [
        [1.05, 0.0, 0.0, 0.0, 0.0, 0.4],
        [1.1, 0.05, 0.6, 0.3, 0.7, 0.2],
        [1.2, 0.12, 1.1, -0.4, 1.3, 2.2],
    ],
)
def test_rk4_j2_zero_matches_lagrange(kep):
    kep_arr = np.asarray(kep, dtype=float)
    cart0 = jnp.asarray(keplerian_to_cartesian(kep_arr, 1.0))
    period = 2.0 * np.pi * np.sqrt(kep_arr[0] ** 3)
    dt = 0.5 * period
    got = np.asarray(propagate_rk4_j2(dt, cart0, n_substeps=128, j2=0.0))
    ref = np.asarray(propagate_lagrange_cart(dt, cart0))
    rel_err = np.linalg.norm(got - ref) / np.linalg.norm(ref)
    assert rel_err < 1e-6


def test_rk4_j2_step_refinement_converges():
    kep0 = np.array([1.1, 0.05, 0.6, 0.3, 0.7, 0.2])
    cart0 = jnp.asarray(keplerian_to_cartesian(kep0, 1.0))
    period = 2.0 * np.pi * np.sqrt(kep0[0] ** 3)

    reference = np.asarray(propagate_rk4_j2(period, cart0, n_substeps=1024))
    ref_norm = np.linalg.norm(reference)
    errors = {}
    for n_substeps in (32, 64, 128):
        got = np.asarray(propagate_rk4_j2(period, cart0, n_substeps=n_substeps))
        errors[n_substeps] = np.linalg.norm(got - reference) / ref_norm

    assert errors[128] < errors[64] < errors[32]
    assert errors[32] / errors[64] > 8.0
    assert errors[64] / errors[128] > 8.0
    assert errors[128] < 1e-5


def _analytic_j2_accel_cart(
    r: np.ndarray, mu: float, j2: float, r_body: float
) -> np.ndarray:
    """Independent NumPy J2 acceleration formula for formula tests."""
    r_norm = np.linalg.norm(r)
    z2_over_r2 = r[2] ** 2 / r_norm**2
    factor = -1.5 * j2 * mu * r_body**2 / r_norm**5
    return factor * np.array(
        [
            r[0] * (1.0 - 5.0 * z2_over_r2),
            r[1] * (1.0 - 5.0 * z2_over_r2),
            r[2] * (3.0 - 5.0 * z2_over_r2),
        ]
    )
