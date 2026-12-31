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
    j2_accel_cart,
    kep_secular_j2,
    mee_j2_lvlh,
    propagate_rk4_j2,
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
            "wp": 0,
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


def test_j2_constants_and_scaling():
    assert J2_EARTH == pytest.approx(1.08262668e-3, rel=0)
    assert R_EARTH == pytest.approx(6378.137e3, rel=0)
    assert R_BODY_ND == pytest.approx(1.0, rel=1e-15)


def test_j2_accel_cart_matches_analytic_formula():
    r = np.array([1.2, -0.3, 0.8])
    state = np.concatenate([r, [0.1, 0.2, 0.3]])
    expected = _j2_accel_from_potential(
        r, mu=1.0, j2=J2_EARTH, r_body=R_BODY_ND
    )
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
        n_substeps=128,
        propagate_target=False,
    )

    assert len(seq_ref) == len(seq_j2) == 1
    assert np.allclose(
        np.asarray(seq_j2.impulse_times),
        np.asarray(seq_ref.impulse_times),
        rtol=1e-12,
        atol=1e-9,
    )
    assert np.allclose(
        np.asarray(seq_j2.impulse_vals),
        np.asarray(seq_ref.impulse_vals),
        rtol=1e-6,
        atol=1e-9,
    )
    assert np.allclose(
        np.asarray(clf_j2), np.asarray(clf_ref), rtol=1e-5, atol=1e-12
    )
    assert diag.steps_executed == 1
    assert diag.converged is False
    assert not diag.j2_enabled
    assert not diag.propagate_target
    assert diag.n_substeps == 128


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
        n_substeps=128,
        propagate_target=True,
    )

    assert len(seq) == 1
    target_imp = diag.target_mee_at_impulse[0]
    assert np.allclose(
        target_imp[:5], diag.target_mee_initial[:5], rtol=1e-6, atol=1e-8
    )
    delta_L = _wrap_pi(target_imp[5] - diag.target_mee_initial[5])
    assert abs(delta_L) > 1e-4
    assert diag.propagate_target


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
        n_substeps=32,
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
        n_substeps=32,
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
    # Target drifts secularly under J2 (not just true longitude).
    drift = np.max(np.abs(diag.target_mee_final[:5] - diag.target_mee_initial[:5]))
    assert drift > 1e-6


def test_j2_sim_j2_toggle_changes_trajectory():
    mee0 = keplerian_to_mee(KEP0_CHASER)
    meet = keplerian_to_mee(KEP0_TARGET)
    kwargs = {
        "conv_tol": 1e-6,
        "max_steps": 2,
        "n_substeps": 32,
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
        n_substeps=32,
        propagate_target=True,
    )
    assert diag.converged is True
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


def test_j2_discrete_sim_script_smoke(tmp_path: Path):
    script = (
        Path(__file__).resolve().parents[1] / "scripts" / "j2_discrete_sim.py"
    )
    output = tmp_path / "j2_smoke.pdf"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--max-steps",
            "1",
            "--n-substeps",
            "16",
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
