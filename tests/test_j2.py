"""Tests for canonical J2 dynamics, secular rates, and J2-enabled propagation."""

import importlib.util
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
    sample_j2_trajectory,
)
from ilf.nondim import LU, TU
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


def _cart_nd_to_si(cart: np.ndarray) -> np.ndarray:
    """Convert a canonical Cartesian state to SI with ILF units."""
    arr = np.asarray(cart, dtype=float)
    return np.concatenate(
        [arr[:3] * float(LU), arr[3:] * float(LU) / float(TU)]
    )


def _cart_si_to_nd(cart: np.ndarray) -> np.ndarray:
    """Convert an SI Cartesian state to canonical with ILF units."""
    arr = np.asarray(cart, dtype=float)
    return np.concatenate(
        [arr[:3] / float(LU), arr[3:] * float(TU) / float(LU)]
    )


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
    result = propagate_discrete_guidance_j2(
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
    seq_j2 = result.sequence
    extras = result.extras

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
    assert np.allclose(
        np.asarray(result.clf_values),
        np.asarray(clf_ref),
        rtol=1e-5,
        atol=1e-12,
    )
    assert extras["steps_executed"] == 1
    assert extras["converged"] is False
    assert not extras["j2_enabled"]
    assert not extras["propagate_target"]
    assert extras["j2_solver"] == "Tsit5"
    assert extras["j2_rtol"] == 1e-10
    assert extras["j2_atol"] == 1e-10
    assert extras["j2_max_steps"] == 4096
    assert extras["propagation_status"] == "ok"
    assert extras["n_propagations"] == 1
    assert extras["total_solver_steps"] > 0
    assert extras["max_solver_steps"] == extras["total_solver_steps"]
    assert extras["total_rejected_steps"] >= 0
    # Public result containers are Cartesian SI and diagnostics are SI/rad.
    assert result.trajectory.state_type == "cartesian"
    assert result.target_trajectory.state_type == "cartesian"
    assert result.trajectory.states.shape[1] == 6
    assert extras["chaser_mee_initial"][0] > 1.0e6
    assert extras["chaser_cart_initial"][:3].shape == (3,)


def test_j2_sim_default_is_fixed_target():
    mee0 = keplerian_to_mee(KEP0_CHASER)
    meet = keplerian_to_mee(KEP0_TARGET)
    default = propagate_discrete_guidance_j2(
        _paper_iqlaw(), mee0, meet, conv_tol=1e-6, max_steps=1
    )
    explicit = propagate_discrete_guidance_j2(
        _paper_iqlaw(),
        mee0,
        meet,
        conv_tol=1e-6,
        max_steps=1,
        propagate_target=False,
    )
    assert default.extras["propagate_target"] is False
    assert default.metadata["propagate_target"] is False
    assert default.metadata["target_trajectory_source"] == "fixed_target"
    assert (
        default.target_trajectory.metadata["trajectory_source"]
        == "fixed_target"
    )
    assert np.allclose(
        default.target_trajectory.states,
        np.broadcast_to(
            default.target_trajectory.states[0],
            default.target_trajectory.states.shape,
        ),
    )
    assert np.array_equal(
        default.extras["target_mee_final"],
        default.extras["target_mee_initial"],
    )
    assert np.allclose(
        np.asarray(default.sequence.impulse_vals),
        np.asarray(explicit.sequence.impulse_vals),
    )
    assert default.trajectory.metadata["trajectory_source"] == (
        "j2_propagated_cartesian"
    )
    assert default.trajectory.states.shape[0] == 500
    assert default.trajectory.times[0] == 0.0
    assert default.trajectory.times[-1] == pytest.approx(
        float(default.sequence.impulse_times[-1])
    )


def test_j2_sim_two_body_target_moves_with_elements_constant():
    mee0 = keplerian_to_mee(KEP0_CHASER)
    meet = keplerian_to_mee(KEP0_TARGET)
    result = propagate_discrete_guidance_j2(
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
    extras = result.extras

    assert len(result.sequence) == 1
    target_imp = extras["target_mee_at_impulse"][0]
    # Tight propagator tolerances keep the original constant-element bound.
    assert np.allclose(
        target_imp[:5], extras["target_mee_initial"][:5], rtol=1e-6, atol=1e-8
    )
    delta_L = _wrap_pi(target_imp[5] - extras["target_mee_initial"][5])
    assert abs(delta_L) > 1e-4
    assert extras["propagate_target"]
    assert extras["propagation_status"] == "ok"
    assert extras["n_propagations"] == 2
    assert result.metadata["target_trajectory_source"] == (
        "j2_propagated_cartesian"
    )
    assert result.target_trajectory.metadata["trajectory_source"] == (
        "j2_propagated_cartesian"
    )
    assert not np.allclose(
        result.target_trajectory.states[0],
        result.target_trajectory.states[-1],
    )


def test_j2_sim_fixed_target_keeps_target_constant_with_j2():
    mee0 = keplerian_to_mee(KEP0_CHASER)
    meet = keplerian_to_mee(KEP0_TARGET)
    result = propagate_discrete_guidance_j2(
        _paper_iqlaw(),
        mee0,
        meet,
        conv_tol=1e-6,
        max_steps=2,
        j2_enabled=True,
        propagate_target=False,
    )
    extras = result.extras
    assert extras["steps_executed"] == len(result.sequence) == 2
    assert result.clf_values.shape == (3,)
    assert np.isfinite(np.asarray(result.clf_values)).all()
    assert np.array_equal(
        extras["target_mee_final"], extras["target_mee_initial"]
    )
    assert np.all(
        np.asarray(extras["target_mee_at_impulse"])
        == np.broadcast_to(extras["target_mee_initial"], (2, 6))
    )
    assert extras["propagation_status"] == "ok"
    assert extras["n_propagations"] == 2
    assert extras["total_solver_steps"] > 0
    assert np.allclose(
        result.target_trajectory.states,
        np.broadcast_to(
            result.target_trajectory.states[0],
            result.target_trajectory.states.shape,
        ),
    )


def test_j2_sim_smoke_j2_enabled_and_target_moves():
    mee0 = keplerian_to_mee(KEP0_CHASER)
    meet = keplerian_to_mee(KEP0_TARGET)
    result = propagate_discrete_guidance_j2(
        _paper_iqlaw(),
        mee0,
        meet,
        conv_tol=1e-6,
        max_steps=2,
        j2_enabled=True,
        propagate_target=True,
    )
    seq = result.sequence
    extras = result.extras
    assert extras["steps_executed"] == len(seq) == 2
    assert result.clf_values.shape == (3,)
    assert np.asarray(seq.impulse_vals).shape == (2, 3)
    assert np.isfinite(np.asarray(result.clf_values)).all()
    assert np.isfinite(np.asarray(seq.impulse_vals)).all()
    assert extras["chaser_mee_pre_impulse"].shape == (2, 6)
    assert extras["chaser_mee_post_impulse"].shape == (2, 6)
    assert extras["target_mee_at_impulse"].shape == (2, 6)
    assert extras["chaser_cart_pre_impulse"].shape == (2, 6)
    assert extras["chaser_cart_post_impulse"].shape == (2, 6)
    assert extras["target_cart_at_impulse"].shape == (2, 6)
    assert extras["clf_before"].shape == (2,)
    assert extras["clf_after"].shape == (2,)
    assert extras["total_tof"] == pytest.approx(
        float(seq.impulse_times[-1]), rel=1e-12
    )
    assert extras["propagation_status"] == "ok"
    assert extras["n_propagations"] == 4
    assert extras["total_solver_steps"] > 0
    assert 0 < extras["max_solver_steps"] <= extras["total_solver_steps"]
    assert extras["total_rejected_steps"] >= 0
    assert result.trajectory.metadata["propagate_target"] is True
    assert result.target_trajectory.metadata["propagate_target"] is True
    # Target drifts under J2 and moves along its orbit (dense J2 history).
    drift = np.max(
        np.abs(
            extras["target_mee_final"][:5] - extras["target_mee_initial"][:5]
        )
    )
    assert drift > 1e-6
    assert not np.allclose(
        result.target_trajectory.states[0],
        result.target_trajectory.states[-1],
    )
    # Dense trajectory final state agrees with the simulator's final state.
    assert np.allclose(
        result.trajectory.states[-1],
        extras["chaser_cart_final"],
        rtol=1e-6,
        atol=1e-3,
    )
    assert np.allclose(
        result.target_trajectory.states[-1],
        extras["target_cart_final"],
        rtol=1e-6,
        atol=1e-3,
    )


def test_j2_sim_j2_toggle_changes_trajectory():
    mee0 = keplerian_to_mee(KEP0_CHASER)
    meet = keplerian_to_mee(KEP0_TARGET)
    kwargs = {
        "conv_tol": 1e-6,
        "max_steps": 2,
        "propagate_target": True,
    }
    off = propagate_discrete_guidance_j2(
        _paper_iqlaw(), mee0, meet, j2_enabled=False, **kwargs
    )
    on = propagate_discrete_guidance_j2(
        _paper_iqlaw(), mee0, meet, j2_enabled=True, **kwargs
    )
    assert np.isfinite(on.extras["chaser_mee_pre_impulse"]).all()
    assert not np.allclose(
        on.extras["chaser_mee_pre_impulse"],
        off.extras["chaser_mee_pre_impulse"],
        rtol=1e-6,
        atol=1e-8,
    )
    assert not np.allclose(
        np.asarray(on.sequence.impulse_vals),
        np.asarray(off.sequence.impulse_vals),
        rtol=1e-6,
        atol=1e-6,
    )
    assert not np.allclose(
        on.trajectory.states,
        off.trajectory.states,
        rtol=1e-6,
        atol=1e-3,
    )


def test_j2_sim_j2off_trajectory_matches_two_body_sequence():
    mee0 = keplerian_to_mee(KEP0_CHASER)
    meet = keplerian_to_mee(KEP0_TARGET)
    result = propagate_discrete_guidance_j2(
        _paper_iqlaw(),
        mee0,
        meet,
        conv_tol=1e-6,
        max_steps=1,
        j2_enabled=False,
        j2_rtol=1e-10,
        j2_atol=1e-10,
        propagate_target=False,
        trajectory_samples=41,
    )
    times = result.trajectory.times
    pos_ref, vel_ref = result.sequence.sample_trajectory(times)
    ref_states = np.concatenate([pos_ref, vel_ref], axis=1)
    assert np.allclose(result.trajectory.states, ref_states, rtol=1e-6, atol=1e-2)

    on = propagate_discrete_guidance_j2(
        _paper_iqlaw(),
        mee0,
        meet,
        conv_tol=1e-6,
        max_steps=1,
        j2_enabled=True,
        j2_rtol=1e-10,
        j2_atol=1e-10,
        propagate_target=False,
        trajectory_samples=41,
    )
    pos_tb, vel_tb = on.sequence.sample_trajectory(on.trajectory.times)
    tb_states = np.concatenate([pos_tb, vel_tb], axis=1)
    rel = np.linalg.norm(on.trajectory.states[-1] - tb_states[-1]) / np.linalg.norm(
        tb_states[-1]
    )
    assert rel > 1e-5


def test_j2_sim_closed_loop_converges_with_j2():
    mee0 = keplerian_to_mee(KEP0_CHASER)
    meet = keplerian_to_mee(KEP0_TARGET)
    result = propagate_discrete_guidance_j2(
        _paper_iqlaw(),
        mee0,
        meet,
        conv_tol=1e-6,
        max_steps=8,
        j2_enabled=True,
        propagate_target=True,
    )
    extras = result.extras
    clf = np.asarray(result.clf_values)
    assert extras["converged"] is True
    assert extras["propagation_status"] == "ok"
    assert len(result.sequence) < 8
    assert float(clf[-1]) <= 1e-6
    assert clf[0] > 1e-2
    assert float(clf[-1]) < float(clf[0]) * 1e-4
    # Guidance tracks a target that has moved under J2.
    tg_init = extras["target_mee_initial"]
    normalized_delta = (extras["target_mee_final"][:5] - tg_init[:5]) / np.array(
        [tg_init[0], 1.0, 1.0, 1.0, 1.0]
    )
    assert np.linalg.norm(normalized_delta) > 1e-4
    init_err = (extras["chaser_mee_initial"][:5] - extras["target_mee_initial"][:5]) / np.array(
        [tg_init[0], 1.0, 1.0, 1.0, 1.0]
    )
    final_err = (extras["chaser_mee_final"][:5] - extras["target_mee_final"][:5]) / np.array(
        [tg_init[0], 1.0, 1.0, 1.0, 1.0]
    )
    assert np.linalg.norm(final_err) < np.linalg.norm(init_err) * 1e-2


def test_j2_sim_propagation_failure_stops_and_is_not_converged():
    mee0 = keplerian_to_mee(KEP0_CHASER)
    meet = keplerian_to_mee(KEP0_TARGET)
    result = propagate_discrete_guidance_j2(
        _paper_iqlaw(),
        mee0,
        meet,
        conv_tol=1e-6,
        max_steps=1,
        j2_enabled=False,
        j2_max_steps=1,
        propagate_target=False,
    )
    extras = result.extras
    # The failed propagation aborts active continuation: no impulse is
    # applied, the attempted stats/status are still surfaced, and the result
    # is never reported as a valid converged trajectory.
    assert extras["steps_executed"] == 0
    assert len(result.sequence) == 0
    assert extras["propagation_status"] == "max_steps"
    assert extras["converged"] is False
    assert extras["final_clf"] > 1e-6
    assert extras["n_propagations"] == 1
    assert extras["total_solver_steps"] >= 1
    assert extras["max_solver_steps"] == extras["total_solver_steps"]
    assert np.asarray(result.sequence.impulse_vals).shape == (0, 3)
    assert np.isfinite(np.asarray(result.sequence.impulse_vals)).all()
    assert np.asarray(result.clf_values).shape == (1,)
    assert np.isfinite(np.asarray(result.clf_values)).all()
    assert extras["chaser_mee_pre_impulse"].shape == (0, 6)
    assert result.trajectory.times.shape == (1,)
    assert np.allclose(
        result.trajectory.states[0], extras["chaser_cart_initial"]
    )


def test_j2_sim_initial_convergence_no_impulses():
    mee0 = keplerian_to_mee(KEP0_CHASER)
    result = propagate_discrete_guidance_j2(
        _paper_iqlaw(),
        mee0,
        mee0,
        conv_tol=1e-6,
        max_steps=3,
        j2_enabled=False,
        propagate_target=False,
    )
    assert len(result.sequence) == 0
    assert np.asarray(result.sequence.impulse_times).shape == (0,)
    assert np.asarray(result.sequence.impulse_vals).shape == (0, 3)
    assert np.asarray(result.clf_values).shape == (1,)
    assert result.extras["steps_executed"] == 0
    assert result.extras["converged"] is True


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
    with pytest.raises(ValueError, match="trajectory_samples"):
        propagate_discrete_guidance_j2(
            guidance,
            mee0,
            meet,
            conv_tol=1e-6,
            max_steps=1,
            trajectory_samples=1,
        )


def test_sample_j2_trajectory_zero_j2_matches_two_body():
    kep0 = np.array([1.1, 0.05, 0.6, 0.3, 0.7, 0.2])
    cart0_nd = np.asarray(keplerian_to_cartesian(kep0, 1.0))
    cart0_si = _cart_nd_to_si(cart0_nd)
    period = 2.0 * np.pi * np.sqrt(kep0[0] ** 3)
    times_s = np.linspace(0.0, 0.75 * period, 31) * float(TU)

    trajectory = sample_j2_trajectory(
        cart0_si,
        times_s,
        j2=0.0,
        rtol=1e-9,
        atol=1e-9,
    )
    assert trajectory.state_type == "cartesian"
    assert trajectory.times.shape == times_s.shape
    assert trajectory.metadata["trajectory_source"] == (
        "j2_propagated_cartesian"
    )
    assert trajectory.metadata["j2_active"] is False

    got_nd = np.vstack(
        [_cart_si_to_nd(state) for state in trajectory.states]
    )
    expected_nd = np.vstack(
        [
            np.asarray(
                propagate_lagrange_cart(float(t_s) / float(TU), cart0_nd)
            )
            for t_s in times_s
        ]
    )
    assert np.allclose(got_nd, expected_nd, rtol=1e-7, atol=1e-9)


def test_sample_j2_trajectory_j2_on_differs_and_applies_impulses():
    kep0 = np.array([1.1, 0.05, 0.6, 0.3, 0.7, 0.2])
    cart0_nd = np.asarray(keplerian_to_cartesian(kep0, 1.0))
    cart0_si = _cart_nd_to_si(cart0_nd)
    period = 2.0 * np.pi * np.sqrt(kep0[0] ** 3)
    t_imp_s = 0.5 * period * float(TU)
    times_s = np.array([0.0, 0.25 * period * float(TU), t_imp_s, period * float(TU)])
    impulse_si = np.array([0.0, 0.0, 0.002]) * (float(LU) / float(TU))

    off = sample_j2_trajectory(cart0_si, times_s, j2=0.0)
    on = sample_j2_trajectory(cart0_si, times_s, j2=J2_EARTH)
    assert on.metadata["j2_active"] is True
    assert not np.allclose(off.states, on.states, rtol=1e-8, atol=1e-3)

    with_impulse = sample_j2_trajectory(
        cart0_si,
        times_s,
        impulse_times=np.array([t_imp_s]),
        impulse_vals=impulse_si[None, :],
        j2=0.0,
        rtol=1e-9,
        atol=1e-9,
    )
    pre_nd = np.array(
        propagate_lagrange_cart(float(t_imp_s) / float(TU), cart0_nd),
        dtype=float,
        copy=True,
    )
    pre_nd[3:] += np.asarray(impulse_si) * float(TU) / float(LU)
    got_imp_nd = _cart_si_to_nd(with_impulse.states[2])
    # At an exact impulse epoch the sampler returns the post-impulse state.
    assert np.allclose(got_imp_nd, pre_nd, rtol=1e-7, atol=1e-9)
    # Position is continuous across the impulse; velocity is not.
    assert np.allclose(
        with_impulse.states[2, :3], off.states[2, :3], rtol=1e-7, atol=1e-2
    )
    assert not np.allclose(with_impulse.states[2, 3:], off.states[2, 3:])


def test_sample_j2_trajectory_validation_errors():
    cart0_si = _cart_nd_to_si(
        np.asarray(keplerian_to_cartesian([1.1, 0.05, 0.6, 0.3, 0.7, 0.2], 1.0))
    )
    with pytest.raises(ValueError, match="cart0"):
        sample_j2_trajectory(np.zeros(5), [0.0])
    with pytest.raises(ValueError, match="non-negative"):
        sample_j2_trajectory(cart0_si, [-1.0, 0.0])
    with pytest.raises(ValueError, match="non-decreasing"):
        sample_j2_trajectory(cart0_si, [1.0, 0.0])
    with pytest.raises(ValueError, match="Unknown solver"):
        sample_j2_trajectory(cart0_si, [0.0], solver="Bogus")
    with pytest.raises(ValueError, match="impulse_vals"):
        sample_j2_trajectory(
            cart0_si,
            [0.0],
            impulse_times=[1.0],
            impulse_vals=np.zeros((2, 3)),
        )
    # A failed propagation is surfaced explicitly, not silent.
    with pytest.raises(RuntimeError, match="max_steps"):
        sample_j2_trajectory(
            cart0_si,
            [float(TU) * 10.0],
            max_steps=1,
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
        result = propagate_discrete_guidance_j2(
            guidance,
            mee0,
            meet,
            conv_tol=1e-6,
            max_steps=8,
            j2_enabled=j2_enabled,
            propagate_target=True,
        )
        seq = result.sequence
        clf = result.clf_values
        extras = result.extras
        assert extras["converged"] is True
        assert extras["propagation_status"] == "ok"
        assert len(seq) == ref["n_impulses"]
        assert float(clf[-1]) <= 1e-6
        dvs = np.asarray(seq.impulse_dvs, dtype=float)
        times_h = np.asarray(seq.impulse_times, dtype=float) / 3600.0
        # Guardrail log values are rounded to 0.01 m/s, 0.001 h (tof),
        # and 0.0001 h (impulse epochs); compare within display rounding.
        assert abs(float(np.sum(dvs)) - ref["total_dv"]) < 0.01
        assert abs(float(extras["total_tof"]) / 3600.0 - ref["tof_h"]) < 1e-3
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
    assert "target_mode=fixed (default)" in result.stdout
    assert "propagation_status=ok" in result.stdout
    assert "propagation stats:" in result.stdout
    assert "MEE error norm:" in result.stdout
    assert "Figure saved to" in result.stdout
    lowered = result.stdout.lower()
    assert "drift" not in lowered
    assert "separation" not in lowered
    assert "final_sep" not in lowered
    assert output.exists()
    assert output.stat().st_size > 0
    assert output.read_bytes().startswith(b"%PDF-")


def test_j2_discrete_sim_script_cli_and_source():
    script = Path(__file__).resolve().parents[1] / "scripts" / "j2_discrete_sim.py"
    spec = importlib.util.spec_from_file_location("j2_script_module", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    default = module.parse_args([])
    assert default.moving_target is False
    assert not hasattr(default, "fixed_target")
    moving = module.parse_args(["--moving-target"])
    assert moving.moving_target is True
    with pytest.raises(SystemExit):
        module.parse_args(["--fixed-target"])

    source = script.read_text(encoding="utf-8")
    assert "target_drift" not in source
    assert "final_separation" not in source
    assert "subplots(3" not in source
    assert "plt.show" not in source
    assert "FIG_SMALL" in source
    assert "plot_elements(" in source
    assert "plot_trajectory_3d(" in source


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
