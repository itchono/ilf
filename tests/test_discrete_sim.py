"""Regression tests for discrete-guidance sequence trimming and statuses."""

import math
from dataclasses import dataclass, fields

import jax.numpy as jnp
import numpy as np
import pytest
from jax.tree_util import register_dataclass

from ilf.converters import keplerian_to_cartesian
from ilf.guidance import ICCM
from ilf.guidance.framework import DiscreteGuidance
from ilf.nondim import LU, MU_EARTH, TU
from ilf.sim import propagate_discrete_guidance
from ilf.studies import mc

PAPER_KEP_CHASER = np.array(
    [7164040.5518, 0.0019, 1.5079, 2.8765, 0.8909, 5.3923]
)
PAPER_KEP_TARGET = np.array(
    [6989199.3166, 0.0030, 1.5081, 2.6417, 2.1655, 1.8687]
)


def _register_test_law(cls):
    """Register a guidance dataclass with static failure-mode metadata."""
    cls = dataclass(cls)
    meta_fields = ("_is_dimensional", "fail_mode", "fail_at_theta")
    data_fields = [
        f.name for f in fields(cls) if f.init and f.name not in meta_fields
    ]
    return register_dataclass(
        cls, data_fields=data_fields, meta_fields=meta_fields
    )


@_register_test_law
class _FailingKepLaw(DiscreteGuidance):
    """Keplerian test law with state-triggered NaN injection and fixed CLF."""

    fail_mode: str = "wait"
    fail_at_theta: float = 0.35

    @property
    def state_type(self) -> str:
        return "kep"

    def nondimensionalize_params(self) -> None:
        pass

    def clf(self, state, target):
        if self.fail_mode == "converge":
            return jnp.where(state[5] > self.fail_at_theta, 0.5, 1.0)
        value = jnp.asarray(1.0)
        if self.fail_mode == "clf":
            value = jnp.where(state[5] > self.fail_at_theta, jnp.nan, value)
        return value

    def calculate_wait(self, state, target):
        wait = jnp.asarray(0.1)
        if self.fail_mode == "wait":
            wait = jnp.where(state[5] > self.fail_at_theta, jnp.nan, wait)
        return wait

    def calculate_impulse(self, state, target):
        delta_v = jnp.zeros(3)
        if self.fail_mode == "impulse":
            delta_v = jnp.where(
                state[5] > self.fail_at_theta, jnp.nan, delta_v
            )
        return delta_v


KEP0 = jnp.array([LU, 0.001, 0.0, 0.0, 0.0, 0.0])


@pytest.mark.parametrize(
    ("fail_mode", "expected_steps"),
    [("wait", 4), ("impulse", 3), ("clf", 3)],
)
def test_nonfinite_step_excluded_and_valid_prefix_retained(
    fail_mode, expected_steps
):
    law = _FailingKepLaw(
        params={}, gamma=1.0, fail_mode=fail_mode, fail_at_theta=0.35
    )
    sequence, clf_values = propagate_discrete_guidance(
        law,
        initial_state=KEP0,
        target_state=KEP0,
        conv_tol=1e-6,
        max_steps=10,
    )
    times = np.asarray(sequence.impulse_times)
    vals = np.asarray(sequence.impulse_vals)
    clf = np.asarray(clf_values)

    assert len(sequence) == expected_steps
    assert expected_steps > 1  # the NaN-sensitive trim collapsed this to 1
    assert times.shape == (expected_steps,)
    assert vals.shape == (expected_steps, 3)
    assert clf.shape == (expected_steps + 1,)
    np.testing.assert_allclose(
        times, 0.1 * TU * np.arange(1, expected_steps + 1)
    )
    np.testing.assert_allclose(vals, 0.0)
    np.testing.assert_allclose(clf, 1.0)
    assert np.all(np.isfinite(times))
    assert np.all(np.isfinite(vals))
    assert np.all(np.isfinite(clf))


def test_initial_converged_returns_empty_sequence():
    law = _FailingKepLaw(params={}, gamma=1.0, fail_mode="none")
    sequence, clf_values = propagate_discrete_guidance(
        law,
        initial_state=KEP0,
        target_state=KEP0,
        conv_tol=2.0,
        max_steps=5,
    )

    assert len(sequence) == 0
    assert np.asarray(sequence.impulse_times).shape == (0,)
    assert np.asarray(sequence.impulse_vals).shape == (0, 3)
    assert np.asarray(clf_values).shape == (1,)
    assert float(clf_values[0]) == pytest.approx(1.0)
    assert float(sequence.total_dv) == pytest.approx(0.0)
    assert float(sequence.total_tof) == pytest.approx(0.0)


def test_converged_run_trims_to_executed_prefix():
    law = _FailingKepLaw(
        params={}, gamma=1.0, fail_mode="converge", fail_at_theta=0.35
    )
    sequence, clf_values = propagate_discrete_guidance(
        law,
        initial_state=KEP0,
        target_state=KEP0,
        conv_tol=0.75,
        max_steps=10,
    )
    clf = np.asarray(clf_values)

    assert len(sequence) == 4
    assert clf.shape == (5,)
    np.testing.assert_allclose(clf[:-1], 1.0)
    assert float(clf[-1]) == pytest.approx(0.5)
    assert float(sequence.total_tof) == pytest.approx(0.4 * TU)


def test_mc_runner_classifies_early_nonfinite_stop_as_nonfinite():
    law = _FailingKepLaw(
        params={}, gamma=1.0, fail_mode="wait", fail_at_theta=0.35
    )
    simulation = mc.run_case_detailed(
        law, KEP0, KEP0, conv_tol=1e-6, max_steps=10
    )

    assert simulation.result.status == "nonfinite"
    assert simulation.result.converged is False
    assert "non-finite step at index 4" in simulation.result.failure_reason
    assert math.isnan(simulation.result.total_dv)
    assert simulation.impulses is not None
    assert len(simulation.impulses) == 4
    assert simulation.clf_values is not None
    assert np.asarray(simulation.clf_values).shape == (5,)
    assert np.all(np.isfinite(simulation.clf_values))

    result = mc.run_case(law, KEP0, KEP0, conv_tol=1e-6, max_steps=10)
    assert result.status == "nonfinite"
    row = mc.build_row(KEP0, KEP0, result, case_id=1, law="kep", gamma=1.0)
    assert row[21] == "nonfinite"
    assert math.isnan(float(row[12]))


def test_paper_iccm_case_converges_with_unchanged_metrics():
    guidance = ICCM(
        params={"k": 10, "kp": 100, "wp": 1, "rp_min": 6878e3},
        gamma=200.0,
    )
    initial_state = keplerian_to_cartesian(
        jnp.asarray(PAPER_KEP_CHASER), MU_EARTH
    )
    target_state = keplerian_to_cartesian(
        jnp.asarray(PAPER_KEP_TARGET), MU_EARTH
    )
    sequence, clf_values = propagate_discrete_guidance(
        guidance,
        initial_state=initial_state,
        target_state=target_state,
        conv_tol=1e-6,
        max_steps=50,
    )

    assert len(sequence) == 11
    assert np.asarray(clf_values).shape == (12,)
    assert float(clf_values[0]) == pytest.approx(0.309859, rel=1e-4)
    assert float(clf_values[-1]) < 1e-6
    assert float(sequence.total_dv) == pytest.approx(1831.76, rel=1e-4)
    assert float(sequence.total_tof) == pytest.approx(33032.03, rel=1e-4)
