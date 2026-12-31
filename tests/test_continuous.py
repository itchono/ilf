"""Tests for the continuous-thrust guidance simulator."""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

import ilf  # noqa: F401  (enables x64)
from ilf.converters import keplerian_to_cartesian, keplerian_to_mee
from ilf.guidance import CCM, Ilgen, QLaw
from ilf.guidance.framework import ContinuousGuidance
from ilf.guidance.laws import register_guidance_law
from ilf.nondim import LU, MU_EARTH, TU
from ilf.orbit import propagate_lagrange_cart
from ilf.sim import propagate_continuous_guidance
from ilf.sim.continuous_sim import (
    _RESULT_CONVERGED,
    _RESULT_MAX_TIME,
    _RESULT_NONFINITE,
    _trim_saved_samples,
)

KEP0_CHASER = np.array([7164040.5518, 0.0019, 1.5079, 2.8765, 0.8909, 5.3923])
KEP0_TARGET = np.array([6989199.3166, 0.0030, 1.5081, 2.6417, 2.1655, 1.8687])
LEO_CHASER = np.array(
    [
        7000e3,
        0.001,
        np.deg2rad(45.0),
        np.deg2rad(30.0),
        np.deg2rad(60.0),
        np.deg2rad(20.0),
    ]
)
LEO_TARGET = np.array(
    [
        7300e3,
        0.002,
        np.deg2rad(45.2),
        np.deg2rad(30.5),
        np.deg2rad(62.0),
        np.deg2rad(80.0),
    ]
)
MAX_ACCEL = 3.0 / 700.0
RP_MIN = 6878e3
W = np.diag([1.0, 1.0, 1.0, 1.0, 1.0])


@register_guidance_law
class TangentialTestLaw(ContinuousGuidance):
    """Minimal MEE law whose control is +tangential for a < a_target."""

    @property
    def state_type(self) -> str:
        return "mee"

    def nondimensionalize_params(self) -> None:
        pass

    def clf(self, state: jnp.ndarray, target: jnp.ndarray) -> jnp.ndarray:
        del target
        return 0.5 * (state[0] - self.params["a_target"]) ** 2


def _ccm() -> CCM:
    return CCM(params={"k": 10.0, "kp": 100.0, "wp": 1.0, "rp_min": RP_MIN})


def _qlaw() -> QLaw:
    return QLaw(
        params={
            "woe": np.ones(5),
            "kp": 100.0,
            "wp": 1.0,
            "rp_min": RP_MIN,
            "deadband": np.zeros(5),
        }
    )


def _ilgen() -> Ilgen:
    return Ilgen(
        params={"W": W, "kp": 100.0, "wp": 1.0, "rp_min": RP_MIN}
    )


def _states_for(law: ContinuousGuidance, kep0: np.ndarray, kept: np.ndarray):
    if law.state_type == "cartesian":
        return (
            keplerian_to_cartesian(jnp.asarray(kep0), MU_EARTH),
            keplerian_to_cartesian(jnp.asarray(kept), MU_EARTH),
        )
    if law.state_type == "mee":
        return keplerian_to_mee(jnp.asarray(kep0)), keplerian_to_mee(
            jnp.asarray(kept)
        )
    return jnp.asarray(kep0), jnp.asarray(kept)


def _cartesian_from_kep_dim(kep: np.ndarray) -> np.ndarray:
    return np.asarray(keplerian_to_cartesian(jnp.asarray(kep), MU_EARTH))


def _canonical_cart(cart_dim: np.ndarray) -> np.ndarray:
    out = np.empty(6, dtype=float)
    out[:3] = cart_dim[:3] / float(LU)
    out[3:] = cart_dim[3:] * float(TU) / float(LU)
    return out


def _dimensional_cart(cart_nd: np.ndarray) -> np.ndarray:
    out = np.empty(6, dtype=float)
    out[:3] = cart_nd[:3] * float(LU)
    out[3:] = cart_nd[3:] * float(LU) / float(TU)
    return out


def test_zero_thrust_matches_analytic_lagrange():
    """Zero acceleration reproduces two-body Lagrange propagation."""
    law = _qlaw()
    state0, target = _states_for(law, KEP0_CHASER, KEP0_TARGET)
    max_time = 3600.0
    result = propagate_continuous_guidance(
        law,
        state0,
        target,
        conv_tol=1e-6,
        max_accel=0.0,
        max_time=max_time,
    )

    assert result.status == "max_time"
    assert result.converged is False
    assert result.total_dv == 0.0
    assert result.thrust_duration == 0.0
    assert np.allclose(result.trajectory.controls, 0.0)
    assert result.trajectory.state_type == "mee"
    assert result.trajectory.control_type == "accel_lvlh"

    expected_nd = np.asarray(
        propagate_lagrange_cart(
            max_time / float(TU), _canonical_cart(_cartesian_from_kep_dim(KEP0_CHASER))
        ),
        dtype=float,
    )
    expected = _dimensional_cart(expected_nd)
    got = result.trajectory.to_cartesian().states[-1]
    assert np.linalg.norm(got[:3] - expected[:3]) / np.linalg.norm(
        expected[:3]
    ) < 1e-5
    assert np.linalg.norm(got[3:] - expected[3:]) / np.linalg.norm(
        expected[3:]
    ) < 1e-5


def test_constant_tangential_thrust_matches_analytic_sma():
    """Constant tangential thrust raises a with da/dt = 2 a^(3/2) a_t."""
    law = TangentialTestLaw(params={"a_target": 1.2})
    initial = jnp.array([float(LU), 0.0, 0.0, 0.0, 0.0, 0.0])
    target = initial.copy()
    max_accel = 1e-4
    max_time = 2000.0
    result = propagate_continuous_guidance(
        law,
        initial,
        target,
        conv_tol=1e-12,
        max_accel=max_accel,
        max_time=max_time,
        rtol=1e-8,
        atol=1e-9,
        max_steps=500,
    )

    assert result.status == "max_time"
    assert result.converged is False
    controls = result.trajectory.controls
    norms = np.linalg.norm(controls, axis=1)
    assert np.allclose(norms, max_accel, rtol=1e-8)
    # Circular orbit at L=0: +tangential (LVLH y) thrust.
    assert np.allclose(controls[0], np.array([0.0, max_accel, 0.0]), atol=1e-12)
    assert result.total_dv == pytest.approx(max_accel * max_time, rel=1e-6)
    assert result.thrust_duration == pytest.approx(max_time, rel=1e-6)

    a_t_nd = max_accel / float(LU / TU**2)
    times_nd = result.trajectory.times / float(TU)
    a0_nd = 1.0
    expected_a = (a0_nd**-0.5 - a_t_nd * times_nd) ** (-2)
    got_a = result.trajectory.states[:, 0] / float(LU)
    rel_err = np.max(np.abs(got_a - expected_a) / expected_a)
    assert rel_err < 1e-6

    # The osculating eccentricity remains small for this short arc.
    ecc = np.hypot(
        result.trajectory.states[:, 1], result.trajectory.states[:, 2]
    )
    assert np.max(ecc) < 1e-3


@pytest.mark.parametrize("law_name", ["ccm", "qlaw"])
def test_leo_raise_converges_for_ccm_and_qlaw(law_name: str):
    """Continuous CCM and QLaw converge on a near-circular inclined LEO raise."""
    law = _ccm() if law_name == "ccm" else _qlaw()
    initial, target = _states_for(law, LEO_CHASER, LEO_TARGET)
    result = propagate_continuous_guidance(
        law,
        initial,
        target,
        conv_tol=1e-6,
        max_accel=MAX_ACCEL,
        max_time=60.0 * 3600.0,
    )

    assert result.converged is True
    assert result.status == "converged"
    assert result.final_clf <= 1e-6
    assert result.total_tof < 60.0 * 3600.0
    assert result.total_dv > 0.0
    assert np.isfinite(result.total_dv)
    assert result.thrust_duration > 0.0
    assert result.n_steps >= 1

    trajectory = result.trajectory
    assert trajectory.state_type == "mee"
    assert trajectory.control_type == "accel_lvlh"
    assert trajectory.states.shape == (len(trajectory), 6)
    assert trajectory.controls.shape == (len(trajectory), 3)
    assert np.all(trajectory.states[:, 0] > 1.0e6)
    assert np.all(np.isfinite(trajectory.states))
    assert np.all(np.isfinite(trajectory.controls))
    assert np.max(np.linalg.norm(trajectory.controls, axis=1)) <= (
        MAX_ACCEL * (1.0 + 1e-6)
    )
    assert np.all(np.diff(trajectory.times) >= 0.0)
    assert trajectory.times[-1] == pytest.approx(result.total_tof, rel=1e-12)

    assert result.target_trajectory is not None
    assert np.allclose(
        result.target_trajectory.times, trajectory.times, rtol=0.0, atol=1e-9
    )
    assert result.clf_values.shape == (len(trajectory),)
    assert result.final_clf == pytest.approx(result.clf_values[-1], rel=1e-12)

    metadata = result.metadata
    assert metadata["max_accel"] == pytest.approx(MAX_ACCEL)
    assert metadata["max_time"] == pytest.approx(60.0 * 3600.0)
    assert metadata["conv_tol"] == pytest.approx(1e-6)
    assert metadata["rtol"] == pytest.approx(1e-6)
    assert metadata["atol"] == pytest.approx(1e-6)
    assert metadata["max_steps"] == 16384
    assert metadata["solver"] == "Tsit5"
    assert metadata["j2_enabled"] is False
    assert metadata["propagate_target"] is False
    assert metadata["status"] == "converged"


def test_ilgen_leo_runs_and_reports_status():
    """Ilgen runs on the LEO raise and reports convergence or horizon status."""
    law = _ilgen()
    initial, target = _states_for(law, LEO_CHASER, LEO_TARGET)
    result = propagate_continuous_guidance(
        law,
        initial,
        target,
        conv_tol=1e-6,
        max_accel=MAX_ACCEL,
        max_time=60.0 * 3600.0,
    )

    assert result.status in {"converged", "max_time", "max_steps"}
    assert result.converged == (result.status == "converged")
    if result.status == "converged":
        assert result.final_clf <= 1e-6
    else:
        assert result.total_tof <= 60.0 * 3600.0
    assert result.final_clf < result.initial_clf
    assert np.isfinite(result.trajectory.states).all()
    assert np.isfinite(result.trajectory.controls).all()
    assert len(result.trajectory) >= 1


def test_j2_toggle_changes_trajectory_and_target_propagation():
    """J2 changes the trajectory and passive target propagation drifts."""
    law = _qlaw()
    initial, target = _states_for(law, LEO_CHASER, LEO_TARGET)
    kwargs = {
        "conv_tol": 1e-6,
        "max_accel": MAX_ACCEL,
        "max_time": 2.0 * 3600.0,
        "propagate_target": True,
    }
    result_off = propagate_continuous_guidance(
        law, initial, target, j2_enabled=False, **kwargs
    )
    result_on = propagate_continuous_guidance(
        law, initial, target, j2_enabled=True, **kwargs
    )

    assert result_off.status in {"max_time", "converged"}
    assert result_on.status in {"max_time", "converged"}
    assert result_off.metadata["j2_enabled"] is False
    assert result_on.metadata["j2_enabled"] is True
    assert np.isfinite(result_off.trajectory.states).all()
    assert np.isfinite(result_on.trajectory.states).all()

    chaser_off = result_off.trajectory.states[-1]
    chaser_on = result_on.trajectory.states[-1]
    assert not np.allclose(chaser_off, chaser_on, rtol=1e-9, atol=1e-6)

    # With propagate_target=True, the J2 target drifts in orbital elements.
    target_off = result_off.target_trajectory.states[-1]
    target_on = result_on.target_trajectory.states[-1]
    assert not np.allclose(target_off[:5], target_on[:5], rtol=1e-6, atol=1e-7)
    target_mee = np.asarray(target, dtype=float)
    drift = np.max(
        np.abs(
            (result_on.target_trajectory.states[-1][:5] - target_mee[:5])
            / np.array([target_mee[0], 1.0, 1.0, 1.0, 1.0])
        )
    )
    assert drift > 1e-7

    # Without target propagation the target is held fixed.
    fixed = propagate_continuous_guidance(
        law,
        initial,
        target,
        conv_tol=1e-6,
        max_accel=MAX_ACCEL,
        max_time=2.0 * 3600.0,
        j2_enabled=True,
        propagate_target=False,
    )
    assert np.allclose(
        fixed.target_trajectory.states,
        target_mee[None, :],
        rtol=0.0,
        atol=1e-9,
    )
    assert not np.allclose(
        fixed.trajectory.states[-1], result_on.trajectory.states[-1]
    )


def test_initial_converged_returns_single_point():
    """Initial CLF <= conv_tol returns a single-point converged result."""
    law = _qlaw()
    state0 = keplerian_to_mee(jnp.asarray(LEO_CHASER))
    result = propagate_continuous_guidance(
        law,
        state0,
        state0,
        conv_tol=1e-6,
        max_accel=MAX_ACCEL,
        max_time=3600.0,
    )
    assert result.status == "converged"
    assert result.converged is True
    assert result.n_steps == 0
    assert result.total_dv == 0.0
    assert result.thrust_duration == 0.0
    assert result.total_tof == 0.0
    assert len(result.trajectory) == 1
    assert result.trajectory.times[0] == 0.0
    assert result.trajectory.states.shape == (1, 6)
    assert result.trajectory.controls.shape == (1, 3)
    assert np.allclose(result.trajectory.controls, 0.0)
    assert result.final_clf == pytest.approx(0.0, abs=1e-12)
    assert len(result.target_trajectory) == 1


def test_max_time_and_max_steps_statuses():
    """Non-converging solves expose max_time and max_steps statuses."""
    law = _qlaw()
    initial, target = _states_for(law, LEO_CHASER, LEO_TARGET)
    max_time = 600.0
    timed = propagate_continuous_guidance(
        law,
        initial,
        target,
        conv_tol=1e-6,
        max_accel=MAX_ACCEL,
        max_time=max_time,
    )
    assert timed.status == "max_time"
    assert timed.converged is False
    assert timed.total_tof == pytest.approx(max_time, rel=1e-9)
    assert np.isfinite(timed.trajectory.states).all()

    limited = propagate_continuous_guidance(
        law,
        initial,
        target,
        conv_tol=1e-6,
        max_accel=MAX_ACCEL,
        max_time=10.0 * 3600.0,
        max_steps=1,
    )
    assert limited.status == "max_steps"
    assert limited.converged is False
    assert limited.n_steps == 1
    assert limited.total_tof < 10.0 * 3600.0
    assert np.isfinite(limited.trajectory.states).all()
    assert len(limited.trajectory) >= 1


def test_t_eval_sampling_and_validation():
    """t_eval returns requested times plus the final state; bad input raises."""
    law = _qlaw()
    initial, target = _states_for(law, LEO_CHASER, LEO_TARGET)
    times = np.array([0.0, 1000.0, 2000.0, 3600.0])
    result = propagate_continuous_guidance(
        law,
        initial,
        target,
        conv_tol=1e-6,
        max_accel=MAX_ACCEL,
        max_time=3600.0,
        t_eval=times,
    )
    assert result.status == "max_time"
    assert np.allclose(result.trajectory.times, times, rtol=0.0, atol=1e-9)
    assert len(result.trajectory) == len(times)
    assert np.allclose(result.target_trajectory.times, times, atol=1e-9)

    with pytest.raises(ValueError, match="strictly increasing"):
        propagate_continuous_guidance(
            law,
            initial,
            target,
            conv_tol=1e-6,
            max_accel=MAX_ACCEL,
            max_time=3600.0,
            t_eval=[0.0, 2000.0, 1000.0],
        )
    with pytest.raises(ValueError, match="must not exceed max_time"):
        propagate_continuous_guidance(
            law,
            initial,
            target,
            conv_tol=1e-6,
            max_accel=MAX_ACCEL,
            max_time=3600.0,
            t_eval=[0.0, 5000.0],
        )


def test_input_validation_and_headless_source():
    """Invalid parameters raise clear ValueErrors; simulator does not plot."""
    law = _qlaw()
    initial, target = _states_for(law, LEO_CHASER, LEO_TARGET)
    kwargs = {
        "conv_tol": 1e-6,
        "max_accel": MAX_ACCEL,
        "max_time": 3600.0,
    }
    with pytest.raises(ValueError, match="conv_tol"):
        propagate_continuous_guidance(
            law, initial, target, **{**kwargs, "conv_tol": 0.0}
        )
    with pytest.raises(ValueError, match="max_accel"):
        propagate_continuous_guidance(
            law, initial, target, **{**kwargs, "max_accel": -1.0}
        )
    with pytest.raises(ValueError, match="max_time"):
        propagate_continuous_guidance(
            law, initial, target, **{**kwargs, "max_time": 0.0}
        )
    with pytest.raises(ValueError, match="max_steps"):
        propagate_continuous_guidance(
            law, initial, target, **{**kwargs, "max_steps": 0}
        )
    with pytest.raises(ValueError, match="Unknown solver"):
        propagate_continuous_guidance(
            law, initial, target, **{**kwargs, "solver": "Nope"}
        )
    bad_state = np.array([-1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="semi-major axis"):
        propagate_continuous_guidance(law, bad_state, target, **kwargs)
    unbound = np.array([7000e3, 1.2, 0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="eccentricity"):
        propagate_continuous_guidance(law, unbound, target, **kwargs)

    source = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "ilf"
        / "sim"
        / "continuous_sim.py"
    ).read_text(encoding="utf-8")
    assert "plt.show" not in source
    assert "pyplot" not in source


def test_trim_saved_samples_distinguishes_padding_from_nonfinite():
    """t_eval/event inf padding is harmless; genuine nonfinite rows flag."""
    ts = np.array([0.0, 1.0, np.inf, np.inf])
    chaser = np.zeros((4, 6))
    target = np.zeros((4, 6))
    control = np.zeros((4, 3))
    clf = np.ones(4)
    chaser[2:] = np.inf
    target[2:] = np.inf
    control[2:] = np.inf
    clf[2:] = np.inf

    out_ts, _, _, _, out_clf, code = _trim_saved_samples(
        ts, chaser, target, control, clf, _RESULT_MAX_TIME
    )
    assert out_ts.size == 2
    assert out_clf.size == 2
    assert code == _RESULT_MAX_TIME

    # Post-event clearing to inf (e.g. t_eval samples after event) is also
    # padding, not a nonfinite failure.
    event_ts = np.array([0.0, 1.0, np.inf])
    event_state = np.zeros((3, 6))
    event_control = np.zeros((3, 3))
    event_clf = np.ones(3)
    event_state[2] = np.inf
    event_control[2] = np.inf
    event_clf[2] = np.inf
    out_ts, _, _, _, _, code = _trim_saved_samples(
        event_ts,
        event_state,
        event_state,
        event_control,
        event_clf,
        _RESULT_CONVERGED,
    )
    assert out_ts.size == 2
    assert code == _RESULT_CONVERGED

    # A finite-timestamp row with a nonfinite saved value is a genuine
    # nonfinite failure, even if the solver result looked successful.
    bad_ts = np.array([0.0, 1.0, 2.0, np.inf])
    bad_state = np.zeros((4, 6))
    bad_control = np.zeros((4, 3))
    bad_clf = np.ones(4)
    bad_state[2, 0] = np.nan
    bad_state[3] = np.inf
    bad_control[3] = np.inf
    bad_clf[3] = np.inf
    out_ts, _, _, _, _, code = _trim_saved_samples(
        bad_ts, bad_state, bad_state, bad_control, bad_clf, _RESULT_CONVERGED
    )
    assert out_ts.size == 2
    assert code == _RESULT_NONFINITE
