"""Tests for canonical J2 dynamics, secular rates, and J2-enabled propagation."""

import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ilf.converters import (
    cartesian_to_keplerian,
    keplerian_to_cartesian,
    keplerian_to_mee,
    mee_to_cartesian,
    rot_lvlh_inertial,
)
from ilf.guidance import IQLaw
from ilf.j2 import (
    J2_EARTH,
    R_EARTH,
    STATUS_DT_ZERO,
    STATUS_INVALID_DT,
    STATUS_MAX_STEPS,
    STATUS_NONFINITE,
    STATUS_OK,
    J2PropagationResult,
    cartesian_j2_rhs,
    j2_accel_cart,
    kep_secular_j2,
    mee_j2_lvlh,
    propagate_j2,
)
from ilf.nondim import LU
from ilf.orbit import propagate_lagrange_cart
from ilf.sim import propagate_discrete_guidance, propagate_discrete_guidance_j2

KEP0_CHASER = np.array([7164040.5518, 0.0019, 1.5079, 2.8765, 0.8909, 5.3923])
KEP0_TARGET = np.array([6989199.3166, 0.0030, 1.5081, 2.6417, 2.1655, 1.8687])


def _paper_iqlaw() -> IQLaw:
    """IQLaw configuration matching ``scripts/iqlaw.py``."""
    return IQLaw(
        params={
            "woe": np.array([1.0, 1.0, 1.0, 1.0, 1.0]),
            "kp": 100,
            "wp": 1.0,
            "rp_min": 6878e3,
            "deadband": np.array([0.0, 0.0, 0.0, 0.0, 0.0]),
        },
        gamma=100.0,
    )


def _wrap_pi(angle: float) -> float:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


R_BODY_ND = R_EARTH / LU

# Paper test-case MEE (canonical) plus generic, circular equatorial states.
MEE_TEST_STATES = [
    [7164040.5518 / LU, 0.0019, 0.0, 0.0, 0.0, 5.3923],
    [1.10, 0.02, -0.03, 0.05, -0.04, 0.7],
    [1.25, -0.05, 0.02, -0.09, 0.07, 2.1],
    [1.05, 0.0, 0.0, 0.0, 0.0, 0.4],
]


def test_j2_accel_cart_matches_analytic_formula():
    r = np.array([1.2, -0.3, 0.8])
    state = np.concatenate([r, [0.1, 0.2, 0.3]])
    expected = _j2_accel_from_potential(r, mu=1.0, j2=J2_EARTH, r_body=R_BODY_ND)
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
    # Over the pole: z-axis formula gives (3 - 5) = -2, i.e. outward +3 J2.
    axial = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0])
    acc_axial = np.asarray(j2_accel_cart(axial))
    assert acc_axial[0] == pytest.approx(0.0, abs=1e-16)
    assert acc_axial[1] == pytest.approx(0.0, abs=1e-16)
    assert acc_axial[2] == pytest.approx(3.0 * J2_EARTH, rel=1e-12)


def test_mee_j2_lvlh_zero_disables_perturbation():
    mee = np.array(MEE_TEST_STATES[1])
    acc = np.asarray(mee_j2_lvlh(mee, j2=0.0))
    assert np.all(acc == 0.0)


@pytest.mark.parametrize("mee", MEE_TEST_STATES)
def test_mee_j2_lvlh_matches_cartesian_projection(mee):
    _assert_lvlh_projection_matches(mee)


def test_mee_j2_lvlh_matches_cartesian_projection_random_states():
    rng = np.random.default_rng(42)
    for _ in range(5):
        e = rng.uniform(0.0, 0.2)
        argp = rng.uniform(0.0, 2.0 * np.pi)
        mee = np.array(
            [
                rng.uniform(1.0, 1.3),
                e * np.cos(argp),
                e * np.sin(argp),
                rng.uniform(-0.4, 0.4),
                rng.uniform(-0.4, 0.4),
                rng.uniform(0.0, 2.0 * np.pi),
            ]
        )
        _assert_lvlh_projection_matches(mee)


def _assert_lvlh_projection_matches(mee):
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
    expected_draan = -1.5 * fac * np.cos(i) * (1 - e**2) ** (-2) * np.sqrt(1.0 / a**7)
    expected_dargp = (
        0.75 * fac * (5 * np.cos(i) ** 2 - 1) * (1 - e**2) ** (-2) * np.sqrt(1.0 / a**7)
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

    # Equatorial, circular, and polar edge states stay finite.
    for edge_kep in (
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.05, 0.0, np.pi / 2, 0.0, 0.0, 0.0],
        [1.1, 0.05, np.pi, 0.0, 0.0, 0.0],
    ):
        edge_rates = np.asarray(kep_secular_j2(edge_kep))
        assert np.isfinite(edge_rates).all()
    circular_acc = np.asarray(mee_j2_lvlh([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    assert np.isfinite(circular_acc).all()


def test_kep_secular_j2_matches_numerical_drift():
    # Canonical Keplerian state, propagate several orbits under full J2.
    kep0 = np.array([1.1, 0.05, 0.6, 0.3, 0.7, 0.2])
    cart0 = np.asarray(keplerian_to_cartesian(kep0, 1.0))
    period = 2 * np.pi * np.sqrt(kep0[0] ** 3)
    n_orbits = 10
    tof = n_orbits * period

    result = propagate_j2(tof, cart0)
    assert result.status == "ok"
    assert bool(result.success)
    cart_final = np.asarray(result.state)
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
def test_propagate_j2_zero_matches_lagrange(kep):
    kep_arr = np.asarray(kep, dtype=float)
    cart0 = jnp.asarray(keplerian_to_cartesian(kep_arr, 1.0))
    period = 2.0 * np.pi * np.sqrt(kep_arr[0] ** 3)
    dt = 0.5 * period
    result = propagate_j2(dt, cart0, j2=0.0)
    assert result.status == "ok"
    assert bool(result.success)
    got = np.asarray(result.state)
    ref = np.asarray(propagate_lagrange_cart(dt, cart0))
    rel_err = np.linalg.norm(got - ref) / np.linalg.norm(ref)
    assert rel_err < 1e-6


def test_cartesian_j2_rhs_two_body_and_j2():
    state = jnp.asarray([1.2, -0.3, 0.8, 0.1, 0.2, 0.3])
    r = np.asarray(state[:3])
    expected = np.concatenate(
        [
            np.asarray(state[3:]),
            -r / np.linalg.norm(r) ** 3
            + np.asarray(j2_accel_cart(state, mu=1.0, j2=J2_EARTH)),
        ]
    )
    rhs = np.asarray(cartesian_j2_rhs(state, mu=1.0, j2=J2_EARTH))
    assert np.allclose(rhs, expected, rtol=1e-14, atol=1e-16)
    rhs_two_body = np.asarray(cartesian_j2_rhs(state, mu=1.0, j2=0.0))
    assert np.allclose(
        rhs_two_body[3:], -r / np.linalg.norm(r) ** 3, rtol=1e-14, atol=1e-16
    )


def test_propagate_j2_tolerance_refinement_converges():
    kep0 = np.array([1.1, 0.05, 0.6, 0.3, 0.7, 0.2])
    cart0 = jnp.asarray(keplerian_to_cartesian(kep0, 1.0))
    period = 2.0 * np.pi * np.sqrt(kep0[0] ** 3)

    reference = propagate_j2(period, cart0, rtol=1e-10, atol=1e-10)
    assert reference.status == "ok"
    ref_state = np.asarray(reference.state)
    ref_norm = np.linalg.norm(ref_state)

    errors = {}
    steps = {}
    for tol in (1e-4, 1e-6, 1e-8):
        result = propagate_j2(period, cart0, rtol=tol, atol=tol)
        assert result.status == "ok"
        got = np.asarray(result.state)
        errors[tol] = np.linalg.norm(got - ref_state) / ref_norm
        steps[tol] = int(result.n_steps)

    assert errors[1e-8] < errors[1e-6] < errors[1e-4]
    assert errors[1e-8] < 1e-5
    assert errors[1e-6] < 1e-4
    assert steps[1e-4] < steps[1e-6] < steps[1e-8]


def test_propagate_j2_dt_zero_returns_identity():
    kep0 = np.array([1.1, 0.05, 0.6, 0.3, 0.7, 0.2])
    cart0 = jnp.asarray(keplerian_to_cartesian(kep0, 1.0))
    result = propagate_j2(0.0, cart0)
    assert isinstance(result, J2PropagationResult)
    assert result.status == "dt_zero"
    assert bool(result.success)
    assert int(result.status_code) == STATUS_DT_ZERO
    assert int(result.n_steps) == 0
    assert int(result.n_rejected) == 0
    assert np.array_equal(np.asarray(result.state), np.asarray(cart0))


def test_propagate_j2_failure_statuses_are_explicit():
    kep0 = np.array([1.1, 0.05, 0.6, 0.3, 0.7, 0.2])
    cart0 = jnp.asarray(keplerian_to_cartesian(kep0, 1.0))
    period = 2.0 * np.pi * np.sqrt(kep0[0] ** 3)

    for bad_dt in (jnp.nan, jnp.inf, -jnp.inf):
        bad = propagate_j2(bad_dt, cart0)
        assert bad.status == "invalid_dt"
        assert not bool(bad.success)
        assert int(bad.status_code) == STATUS_INVALID_DT
        assert np.array_equal(np.asarray(bad.state), np.asarray(cart0))

    nan_state = cart0.at[0].set(jnp.nan)
    bad_state = propagate_j2(period, nan_state)
    assert bad_state.status == "nonfinite"
    assert not bool(bad_state.success)
    assert int(bad_state.status_code) == STATUS_NONFINITE
    assert jnp.isnan(bad_state.state[0])
    assert jnp.array_equal(bad_state.state[1:], nan_state[1:])

    # Singular zero-radius input is rejected rather than propagating NaN.
    singular = propagate_j2(period, jnp.zeros(6))
    assert singular.status == "nonfinite"
    assert not bool(singular.success)
    assert np.all(np.isfinite(np.asarray(singular.state)))


def test_propagate_j2_max_steps_reports_failure():
    kep0 = np.array([1.1, 0.05, 0.6, 0.3, 0.7, 0.2])
    cart0 = jnp.asarray(keplerian_to_cartesian(kep0, 1.0))
    period = 2.0 * np.pi * np.sqrt(kep0[0] ** 3)
    result = propagate_j2(period, cart0, max_steps=1)
    assert result.status == "max_steps"
    assert not bool(result.success)
    assert int(result.status_code) == STATUS_MAX_STEPS
    assert int(result.n_steps) >= 1
    assert np.array_equal(np.asarray(result.state), np.asarray(cart0))


def test_propagate_j2_negative_dt_backward():
    kep0 = np.array([1.1, 0.05, 0.6, 0.3, 0.7, 0.2])
    cart0 = jnp.asarray(keplerian_to_cartesian(kep0, 1.0))
    period = 2.0 * np.pi * np.sqrt(kep0[0] ** 3)
    dt = 0.5 * period

    forward = propagate_j2(dt, cart0)
    back = propagate_j2(-dt, forward.state)
    assert back.status == "ok"
    back_state = np.asarray(back.state)
    cart0_np = np.asarray(cart0)
    rel = np.linalg.norm(back_state - cart0_np) / np.linalg.norm(cart0_np)
    assert rel < 1e-6

    neg_two_body = propagate_j2(-dt, cart0, j2=0.0)
    assert neg_two_body.status == "ok"
    lag = np.asarray(propagate_lagrange_cart(-dt, cart0))
    rel_neg = np.linalg.norm(np.asarray(neg_two_body.state) - lag) / np.linalg.norm(lag)
    assert rel_neg < 1e-6


def test_propagate_j2_solver_selection_and_validation():
    kep0 = np.array([1.1, 0.05, 0.6, 0.3, 0.7, 0.2])
    cart0 = jnp.asarray(keplerian_to_cartesian(kep0, 1.0))
    period = 2.0 * np.pi * np.sqrt(kep0[0] ** 3)
    tsit5 = propagate_j2(period, cart0)
    dopri8 = propagate_j2(period, cart0, solver="Dopri8")
    assert tsit5.status == "ok"
    assert dopri8.status == "ok"
    got = np.asarray(tsit5.state)
    ref = np.asarray(dopri8.state)
    assert np.linalg.norm(got - ref) / np.linalg.norm(got) < 1e-6

    with pytest.raises(ValueError, match="Unknown solver"):
        propagate_j2(period, cart0, solver="Bogus")
    with pytest.raises(ValueError, match="max_steps"):
        propagate_j2(period, cart0, max_steps=0)
    with pytest.raises(ValueError, match="rtol and atol"):
        propagate_j2(period, cart0, rtol=0.0)


def test_propagate_j2_works_inside_jit_scan_and_cond():
    kep0 = np.array([1.1, 0.05, 0.6, 0.3, 0.7, 0.2])
    cart0 = jnp.asarray(keplerian_to_cartesian(kep0, 1.0))
    period = 2.0 * np.pi * np.sqrt(kep0[0] ** 3)

    @jax.jit
    def single(dt, y):
        return propagate_j2(dt, y)

    result = single(0.5 * period, cart0)
    assert result.status == "ok"
    assert bool(result.success)
    assert np.isfinite(np.asarray(result.state)).all()

    @jax.jit
    def scan_prop(dt, y):
        def body(carry, _):
            res = propagate_j2(dt, carry)
            return res.state, (
                res.success,
                res.status_code,
                res.n_steps,
                res.n_rejected,
            )

        return jax.lax.scan(body, y, None, length=2)

    final_state, (success, codes, steps, rejected) = scan_prop(
        0.25 * period, cart0
    )
    assert np.all(np.asarray(success))
    assert np.all(np.asarray(codes) == STATUS_OK)
    assert np.all(np.asarray(steps) > 0)
    assert np.all(np.asarray(rejected) >= 0)
    ref = np.asarray(propagate_j2(0.5 * period, cart0).state)
    rel = np.linalg.norm(np.asarray(final_state) - ref) / np.linalg.norm(ref)
    assert rel < 1e-7

    @jax.jit
    def conditional(dt, y):
        return jax.lax.cond(
            dt > 0.0,
            lambda z: propagate_j2(dt, z),
            lambda z: propagate_j2(0.0, z),
            y,
        )

    zero_result = conditional(0.0, cart0)
    assert zero_result.status == "dt_zero"
    assert bool(zero_result.success)
    assert np.array_equal(np.asarray(zero_result.state), np.asarray(cart0))


def test_j2_sim_no_j2_fixed_target_matches_existing_one_step():
    mee0 = keplerian_to_mee(KEP0_CHASER)
    meet = keplerian_to_mee(KEP0_TARGET)
    guidance = _paper_iqlaw()

    seq_ref, clf_ref = propagate_discrete_guidance(
        guidance, mee0, meet, conv_tol=1e-6, max_steps=1
    )
    seq_j2, clf_j2, diag = propagate_discrete_guidance_j2(
        guidance,
        mee0,
        meet,
        conv_tol=1e-6,
        max_steps=1,
        j2_enabled=False,
        j2_rtol=1e-10,
        j2_atol=1e-10,
        propagate_target=False,
    )

    assert len(seq_ref) == len(seq_j2) == 1
    assert np.allclose(
        np.asarray(seq_j2.impulse_times),
        np.asarray(seq_ref.impulse_times),
        rtol=1e-12,
        atol=1e-9,
    )
    # Tighten the adaptive propagator tolerances so the guard test retains the
    # original analytic two-body cross-check tolerances (1e-6/1e-9).
    assert np.allclose(
        np.asarray(seq_j2.impulse_vals),
        np.asarray(seq_ref.impulse_vals),
        rtol=1e-6,
        atol=1e-9,
    )
    assert np.allclose(np.asarray(clf_j2), np.asarray(clf_ref), rtol=1e-5, atol=1e-12)
    assert diag.steps_executed == 1
    assert diag.converged is False
    assert not diag.j2_enabled
    assert not diag.propagate_target
    assert diag.j2_solver == "Tsit5"
    assert diag.j2_rtol == 1e-10
    assert diag.j2_atol == 1e-10
    assert diag.j2_max_steps == 4096
    assert diag.propagation_status == "ok"
    assert diag.n_propagations == 1
    assert diag.total_solver_steps > 0
    assert diag.max_solver_steps == diag.total_solver_steps
    assert diag.total_rejected_steps >= 0


def test_j2_sim_two_body_target_moves_with_elements_constant():
    mee0 = keplerian_to_mee(KEP0_CHASER)
    meet = keplerian_to_mee(KEP0_TARGET)
    seq, _, diag = propagate_discrete_guidance_j2(
        _paper_iqlaw(),
        mee0,
        meet,
        conv_tol=1e-6,
        max_steps=1,
        j2_enabled=False,
        j2_rtol=1e-10,
        j2_atol=1e-10,
        propagate_target=True,
    )

    assert len(seq) == 1
    target_imp = diag.target_mee_at_impulse[0]
    # Tight propagator tolerances keep the original constant-element bound.
    assert np.allclose(
        target_imp[:5], diag.target_mee_initial[:5], rtol=1e-6, atol=1e-8
    )
    delta_L = _wrap_pi(target_imp[5] - diag.target_mee_initial[5])
    assert abs(delta_L) > 1e-4
    assert diag.propagate_target
    assert diag.propagation_status == "ok"
    assert diag.n_propagations == 2


def test_j2_sim_fixed_target_keeps_target_constant_with_j2():
    mee0 = keplerian_to_mee(KEP0_CHASER)
    meet = keplerian_to_mee(KEP0_TARGET)
    seq, clf, diag = propagate_discrete_guidance_j2(
        _paper_iqlaw(),
        mee0,
        meet,
        conv_tol=1e-6,
        max_steps=2,
        j2_enabled=True,
        propagate_target=False,
    )
    assert diag.steps_executed == len(seq) == 2
    assert clf.shape == (3,)
    assert np.isfinite(np.asarray(clf)).all()
    assert np.array_equal(diag.target_mee_final, diag.target_mee_initial)
    assert np.all(
        np.asarray(diag.target_mee_at_impulse)
        == np.broadcast_to(diag.target_mee_initial, (2, 6))
    )
    assert diag.propagation_status == "ok"
    assert diag.n_propagations == 2
    assert diag.total_solver_steps > 0


def test_j2_sim_smoke_j2_enabled_and_target_drifts():
    mee0 = keplerian_to_mee(KEP0_CHASER)
    meet = keplerian_to_mee(KEP0_TARGET)
    seq, clf, diag = propagate_discrete_guidance_j2(
        _paper_iqlaw(),
        mee0,
        meet,
        conv_tol=1e-6,
        max_steps=2,
        j2_enabled=True,
        propagate_target=True,
    )
    assert diag.steps_executed == len(seq) == 2
    assert clf.shape == (3,)
    assert np.asarray(seq.impulse_vals).shape == (2, 3)
    assert np.isfinite(np.asarray(clf)).all()
    assert np.isfinite(np.asarray(seq.impulse_vals)).all()
    assert diag.chaser_mee_pre_impulse.shape == (2, 6)
    assert diag.chaser_mee_post_impulse.shape == (2, 6)
    assert diag.target_mee_at_impulse.shape == (2, 6)
    assert diag.clf_before.shape == (2,)
    assert diag.clf_after.shape == (2,)
    assert diag.total_tof == pytest.approx(float(seq.impulse_times[-1]), rel=1e-12)
    assert diag.propagation_status == "ok"
    assert diag.n_propagations == 4
    assert diag.total_solver_steps > 0
    assert 0 < diag.max_solver_steps <= diag.total_solver_steps
    assert diag.total_rejected_steps >= 0
    # Target drifts secularly under J2 (not just true longitude).
    drift = np.max(np.abs(diag.target_mee_final[:5] - diag.target_mee_initial[:5]))
    assert drift > 1e-6


def test_j2_sim_j2_toggle_changes_trajectory():
    mee0 = keplerian_to_mee(KEP0_CHASER)
    meet = keplerian_to_mee(KEP0_TARGET)
    kwargs = {
        "conv_tol": 1e-6,
        "max_steps": 2,
        "propagate_target": True,
    }
    seq_off, _, diag_off = propagate_discrete_guidance_j2(
        _paper_iqlaw(), mee0, meet, j2_enabled=False, **kwargs
    )
    seq_on, _, diag_on = propagate_discrete_guidance_j2(
        _paper_iqlaw(), mee0, meet, j2_enabled=True, **kwargs
    )
    assert np.isfinite(np.asarray(diag_on.chaser_mee_pre_impulse)).all()
    assert not np.allclose(
        diag_on.chaser_mee_pre_impulse,
        diag_off.chaser_mee_pre_impulse,
        rtol=1e-6,
        atol=1e-8,
    )
    assert not np.allclose(
        np.asarray(seq_on.impulse_vals),
        np.asarray(seq_off.impulse_vals),
        rtol=1e-6,
        atol=1e-6,
    )


def test_j2_sim_closed_loop_converges_with_j2():
    mee0 = keplerian_to_mee(KEP0_CHASER)
    meet = keplerian_to_mee(KEP0_TARGET)
    seq, clf, diag = propagate_discrete_guidance_j2(
        _paper_iqlaw(),
        mee0,
        meet,
        conv_tol=1e-6,
        max_steps=8,
        j2_enabled=True,
        propagate_target=True,
    )
    assert diag.converged is True
    assert diag.propagation_status == "ok"
    assert len(seq) < 8
    assert float(clf[-1]) <= 1e-6
    assert np.asarray(clf)[0] > 1e-2
    assert float(clf[-1]) < float(clf[0]) * 1e-4
    # Guidance tracks a target that has drifted under J2.
    tg_init = diag.target_mee_initial
    target_drift = diag.target_mee_final[:5] - tg_init[:5]
    target_drift = target_drift / np.array([tg_init[0], 1.0, 1.0, 1.0, 1.0])
    assert np.linalg.norm(target_drift) > 1e-4
    init_err = diag.chaser_mee_initial[:5] - diag.target_mee_initial[:5]
    final_err = diag.chaser_mee_final[:5] - diag.target_mee_final[:5]
    assert np.linalg.norm(final_err) < np.linalg.norm(init_err) * 1e-2


def test_j2_sim_propagation_failure_stops_and_is_not_converged():
    mee0 = keplerian_to_mee(KEP0_CHASER)
    meet = keplerian_to_mee(KEP0_TARGET)
    seq, clf, diag = propagate_discrete_guidance_j2(
        _paper_iqlaw(),
        mee0,
        meet,
        conv_tol=1e-6,
        max_steps=1,
        j2_enabled=False,
        j2_max_steps=1,
        propagate_target=False,
    )
    # The failed propagation aborts active continuation: no impulse is
    # applied, the attempted stats/status are still surfaced, and the result
    # is never reported as a valid converged trajectory.
    assert diag.steps_executed == 0
    assert len(seq) == 0
    assert diag.propagation_status == "max_steps"
    assert diag.converged is False
    assert diag.final_clf > 1e-6
    assert diag.n_propagations == 1
    assert diag.total_solver_steps >= 1
    assert diag.max_solver_steps == diag.total_solver_steps
    assert np.asarray(seq.impulse_vals).shape == (0, 3)
    assert np.isfinite(np.asarray(seq.impulse_vals)).all()
    assert np.asarray(clf).shape == (1,)
    assert np.isfinite(np.asarray(clf)).all()


def test_j2_sim_validates_adaptive_parameters():
    mee0 = keplerian_to_mee(KEP0_CHASER)
    meet = keplerian_to_mee(KEP0_TARGET)
    guidance = _paper_iqlaw()
    with pytest.raises(ValueError, match="j2_max_steps"):
        propagate_discrete_guidance_j2(
            guidance, mee0, meet, conv_tol=1e-6, j2_max_steps=0
        )
    with pytest.raises(ValueError, match="j2_rtol and j2_atol"):
        propagate_discrete_guidance_j2(
            guidance, mee0, meet, conv_tol=1e-6, j2_rtol=0.0
        )
    with pytest.raises(ValueError, match="j2_rtol and j2_atol"):
        propagate_discrete_guidance_j2(
            guidance, mee0, meet, conv_tol=1e-6, j2_atol=-1.0
        )


def test_j2_sim_impulses_match_rk4_guardrail():
    """Paper IQLaw case agrees with P0.2 RK4 baseline guardrails."""
    mee0 = keplerian_to_mee(KEP0_CHASER)
    meet = keplerian_to_mee(KEP0_TARGET)
    guidance = _paper_iqlaw()
    guardrails = {
        False: {
            "n_impulses": 5,
            "total_dv": 1811.17,
            "tof_h": 3.348,
            "impulse_dvs": [457.74, 554.84, 566.79, 212.97, 18.83],
            "impulse_times_h": [0.5082, 1.2494, 2.0893, 2.8883, 3.3484],
        },
        True: {
            "n_impulses": 6,
            "total_dv": 1869.02,
            "tof_h": 4.539,
            "impulse_dvs": [456.33, 537.43, 554.10, 240.48, 58.78, 21.92],
            "impulse_times_h": [0.5082, 1.2680, 2.0580, 2.8873, 3.7273, 4.5387],
        },
    }
    for j2_enabled, ref in guardrails.items():
        seq, clf, diag = propagate_discrete_guidance_j2(
            guidance,
            mee0,
            meet,
            conv_tol=1e-6,
            max_steps=8,
            j2_enabled=j2_enabled,
            propagate_target=True,
        )
        assert diag.converged is True
        assert diag.propagation_status == "ok"
        assert len(seq) == ref["n_impulses"]
        assert float(clf[-1]) <= 1e-6
        dvs = np.asarray(seq.impulse_dvs, dtype=float)
        times_h = np.asarray(seq.impulse_times, dtype=float) / 3600.0
        # Guardrail log values are rounded to 0.01 m/s, 0.001 h (tof),
        # and 0.0001 h (impulse epochs); compare within display rounding.
        assert abs(float(np.sum(dvs)) - ref["total_dv"]) < 0.01
        assert abs(float(diag.total_tof) / 3600.0 - ref["tof_h"]) < 1e-3
        assert np.allclose(dvs, ref["impulse_dvs"], atol=0.01, rtol=0.0)
        assert np.allclose(times_h, ref["impulse_times_h"], atol=1e-4, rtol=0.0)


def test_j2_discrete_sim_script_smoke(tmp_path: Path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "j2_discrete_sim.py"
    output = tmp_path / "j2_smoke.pdf"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--max-steps",
            "1",
            "--j2-rtol",
            "1e-7",
            "--j2-atol",
            "1e-7",
            "--j2-max-steps",
            "128",
            "--j2-solver",
            "Tsit5",
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "J2 on vs off" in result.stdout
    assert "propagation_status=ok" in result.stdout
    assert "propagation stats:" in result.stdout
    assert "Figure saved to" in result.stdout
    assert output.exists()
    assert output.stat().st_size > 0
    assert output.read_bytes().startswith(b"%PDF-")


def _j2_accel_from_potential(
    r: np.ndarray, mu: float, j2: float, r_body: float
) -> np.ndarray:
    """Independent J2 acceleration from the negative gradient of its potential."""
    r_vec = jnp.asarray(r, dtype=float)

    def potential(x: jax.Array) -> jax.Array:
        r_norm = jnp.linalg.norm(x)
        p2 = 0.5 * (3.0 * (x[2] / r_norm) ** 2 - 1.0)
        return mu * j2 * r_body**2 * p2 / r_norm**3

    return np.asarray(-jax.grad(potential)(r_vec))
