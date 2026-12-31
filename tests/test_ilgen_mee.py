"""Tests for the MEE-based Ilgen guidance law and effectivity scan indexing."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ilf.converters import keplerian_to_mee
from ilf.guidance import Ilgen, ImpIlgen
from ilf.guidance.framework import DiscreteGuidance
from ilf.nondim import nondimensionalize_elements
from ilf.sim import propagate_discrete_guidance

RP_MIN = 6878e3
W = np.diag([1.0, 1.0, 1.0, 1.0, 1.0])


def _impilgen(gamma: float = 50.0) -> ImpIlgen:
    """Build an ImpIlgen law with the repo's standard parameters."""
    return ImpIlgen(
        params={"W": W, "kp": 100.0, "wp": 1.0, "rp_min": RP_MIN},
        gamma=gamma,
    )


def _nondim_mee(kep: np.ndarray) -> jnp.ndarray:
    """Convert dimensional Keplerian elements to nondimensional MEE."""
    return nondimensionalize_elements(keplerian_to_mee(jnp.asarray(kep)))


def _expected_mee_clf(
    state: jnp.ndarray, target: jnp.ndarray, guidance: ImpIlgen
) -> float:
    """Direct evaluation of the MEE Ilgen CLF formula."""
    delta = (state - target)[:5]
    value = 0.5 * delta.T @ W @ delta
    a, f, g = state[0], state[1], state[2]
    e = jnp.sqrt(f**2 + g**2)
    rp = a * (1 - e)
    rp_min = guidance.params["rp_min"]
    penalty = jnp.exp(guidance.params["kp"] * (1 - rp / rp_min))
    return float((1 + guidance.params["wp"] * penalty) * value)


class _KeplerianTestLaw(DiscreteGuidance):
    """Minimal Keplerian guidance law for exercising the kep branch."""

    @property
    def state_type(self) -> str:
        return "kep"

    def nondimensionalize_params(self):
        pass

    def clf(self, state: jax.Array, target: jax.Array) -> float:
        delta = (state - target)[:5]
        return 0.5 * jnp.dot(delta, delta)


def test_ilgen_uses_mee_and_clf_properties():
    """CLF is the MEE proximity quotient and ignores true longitude."""
    guidance = _impilgen()
    assert Ilgen(
        params={"W": W, "kp": 100.0, "wp": 1.0, "rp_min": RP_MIN},
    ).state_type == "mee"
    assert guidance.state_type == "mee"

    state = jnp.array([1.05, 0.01, -0.02, 0.10, 0.05, 0.70])
    target = jnp.array([1.08, 0.00, 0.01, 0.09, 0.03, 1.10])

    clf = float(guidance.clf(state, target))
    assert np.isfinite(clf)
    assert np.isclose(clf, _expected_mee_clf(state, target, guidance), rtol=1e-12)
    assert clf > 0.0
    assert float(guidance.clf(target, target)) == pytest.approx(0.0, abs=0.0)

    # True longitude is not part of the CLF.
    assert float(guidance.clf(state.at[5].set(-2.1), target)) == pytest.approx(
        clf, rel=1e-14
    )
    assert float(guidance.clf(state, target.at[5].set(3.0))) == pytest.approx(
        clf, rel=1e-14
    )


def test_exact_circular_mee_has_finite_clf_and_gradient():
    """Exact circularity (e = f = g = 0) must not produce NaNs."""
    guidance = _impilgen()
    state = jnp.array([1.05, 0.0, 0.0, 0.10, 0.05, 0.70])
    target = jnp.array([1.10, 0.01, -0.02, 0.09, 0.04, 1.20])

    clf = float(guidance.clf(state, target))
    assert np.isfinite(clf)
    assert np.isclose(clf, _expected_mee_clf(state, target, guidance), rtol=1e-12)

    grad = jax.grad(guidance.clf)(state, target)
    grad_control = guidance.clf_gradient(state, target)
    hess_control = guidance.clf_hessian(state, target)
    impulse = guidance.calculate_impulse(state, target)

    assert np.all(np.isfinite(grad))
    assert np.all(np.isfinite(grad_control))
    assert np.all(np.isfinite(hess_control))
    assert np.all(np.isfinite(impulse))


@pytest.mark.parametrize("inclination", [0.0, 1e-6])
def test_near_equatorial_thin_inclination_is_finite(inclination: float):
    """MEE formulation stays finite at and near zero inclination."""
    guidance = _impilgen()
    kep0 = np.array([7000e3, 0.004, inclination, 0.2, 0.3, 0.5])
    kept = np.array([7050e3, 0.002, inclination + 1e-5, 0.25, 0.35, 1.2])
    state = _nondim_mee(kep0)
    target = _nondim_mee(kept)

    assert np.isfinite(float(guidance.clf(state, target)))
    assert np.all(np.isfinite(guidance.clf_gradient(state, target)))
    assert np.isfinite(float(guidance.effectivity(state, target)))
    assert np.isfinite(float(guidance.calculate_wait(state, target)))
    assert np.all(np.isfinite(guidance.calculate_impulse(state, target)))


def test_near_circular_inclined_leo_raise_converges():
    """ImpIlgen converges for a near-circular inclined LEO raise."""
    kep0 = np.array(
        [
            7000e3,
            0.001,
            np.deg2rad(45.0),
            np.deg2rad(30.0),
            np.deg2rad(60.0),
            np.deg2rad(20.0),
        ]
    )
    kept = np.array(
        [
            7300e3,
            0.002,
            np.deg2rad(45.2),
            np.deg2rad(30.5),
            np.deg2rad(62.0),
            np.deg2rad(80.0),
        ]
    )
    guidance = _impilgen(gamma=50.0)
    sequence, clf_values = propagate_discrete_guidance(
        guidance=guidance,
        initial_state=keplerian_to_mee(jnp.asarray(kep0)),
        target_state=keplerian_to_mee(jnp.asarray(kept)),
        conv_tol=1e-6,
        max_steps=20,
    )

    assert len(sequence) > 0
    assert len(sequence) <= 20
    assert float(clf_values[-1]) < 1e-6
    assert float(sequence.total_dv) > 0.0
    assert np.isfinite(float(sequence.total_tof))


def test_eccentric_gto_like_near_rp_min_converges():
    """ImpIlgen handles an eccentric case with periapsis near rp_min."""
    kep0 = np.array(
        [
            20000e3,
            0.655,
            np.deg2rad(28.0),
            np.deg2rad(40.0),
            np.deg2rad(180.0),
            0.0,
        ]
    )
    kept = np.array(
        [
            20100e3,
            0.630,
            np.deg2rad(28.1),
            np.deg2rad(40.2),
            np.deg2rad(177.0),
            0.1,
        ]
    )
    rp0 = kep0[0] * (1 - kep0[1])
    assert rp0 >= RP_MIN
    assert rp0 < 1.01 * RP_MIN

    guidance = _impilgen(gamma=50.0)
    state_nd = _nondim_mee(kep0)
    target_nd = _nondim_mee(kept)
    # The periapsis penalty is active near rp_min.
    unpenalized = 0.5 * (
        (state_nd - target_nd)[:5] @ W @ (state_nd - target_nd)[:5]
    )
    assert float(guidance.clf(state_nd, target_nd)) > float(unpenalized)

    sequence, clf_values = propagate_discrete_guidance(
        guidance=guidance,
        initial_state=keplerian_to_mee(jnp.asarray(kep0)),
        target_state=keplerian_to_mee(jnp.asarray(kept)),
        conv_tol=1e-6,
        max_steps=40,
    )

    assert len(sequence) > 0
    assert len(sequence) <= 40
    assert float(clf_values[-1]) < 1e-6
    assert float(sequence.total_dv) > 0.0
    assert np.isfinite(float(sequence.total_tof))


def test_effectivity_scan_mee_uses_true_longitude_element():
    """Eager scan uses state[5] (true longitude), not an out-of-range index."""
    guidance = _impilgen()
    state = jnp.array([1.05, 0.01, -0.02, 0.10, 0.05, 0.70])
    target = jnp.array([1.08, 0.00, 0.01, 0.09, 0.03, 1.10])

    direct = float(guidance.effectivity(state, target))
    assert float(guidance.effectivity_scan_func(state, target, 0.0)) == pytest.approx(
        direct, rel=1e-12, abs=1e-14
    )

    var = 0.6
    expected_state = state.at[5].add(var)
    expected = float(guidance.effectivity(expected_state, target))
    assert float(
        guidance.effectivity_scan_func(state, target, var)
    ) == pytest.approx(expected, rel=1e-12, abs=1e-14)

    # An extra trailing element makes the wrong index observable: JAX clips
    # out-of-range indexing on six-element arrays, which hid the old state[6].
    state_with_extra = jnp.concatenate([state, jnp.array([state[5] + 2.0])])
    assert float(
        guidance.effectivity_scan_func(state_with_extra, target, var)
    ) == pytest.approx(expected, rel=1e-12, abs=1e-14)


def test_effectivity_scan_keplerian_uses_true_anomaly_element():
    """Keplerian branch uses state[5] (true anomaly) in the eager scan."""
    guidance = _KeplerianTestLaw(params={}, gamma=1.0)
    state = jnp.array([1.10, 0.10, 0.50, 0.20, 0.30, 0.40])
    target = jnp.array([1.15, 0.08, 0.52, 0.15, 0.35, 1.00])

    direct = float(guidance.effectivity(state, target))
    assert float(guidance.effectivity_scan_func(state, target, 0.0)) == pytest.approx(
        direct, rel=1e-12, abs=1e-14
    )

    var = 0.6
    expected_state = state.at[5].add(var)
    expected = float(guidance.effectivity(expected_state, target))
    assert float(
        guidance.effectivity_scan_func(state, target, var)
    ) == pytest.approx(expected, rel=1e-12, abs=1e-14)

    state_with_extra = jnp.concatenate([state, jnp.array([state[5] + 2.0])])
    assert float(
        guidance.effectivity_scan_func(state_with_extra, target, var)
    ) == pytest.approx(expected, rel=1e-12, abs=1e-14)
