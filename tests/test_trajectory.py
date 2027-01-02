import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ilf.converters import (
    cartesian_to_mee,
    keplerian_to_cartesian,
    keplerian_to_mee,
)
from ilf.nondim import MU_EARTH
from ilf.orbit import propagate_lagrange_dim
from ilf.sequence import ImpulseSequence
from ilf.trajectory import DiscreteResult, Trajectory, TrajectoryMetrics

KEP0_CHASER = np.array([7164040.5518, 0.0019, 1.5079, 2.8765, 0.8909, 5.3923])
KEP0_TARGET = np.array([6989199.3166, 0.0030, 1.5081, 2.6417, 2.1655, 1.8687])


def _propagated_cartesian(kep0: np.ndarray, times: np.ndarray) -> np.ndarray:
    cart0 = np.asarray(keplerian_to_cartesian(kep0, MU_EARTH), dtype=float)
    states = []
    for t_eval in times:
        r, v = propagate_lagrange_dim(float(t_eval), cart0[:3], cart0[3:], MU_EARTH)
        states.append(np.concatenate([np.asarray(r), np.asarray(v)]))
    return np.asarray(states, dtype=float)


def _cartesian_trajectory(kep0: np.ndarray, times: np.ndarray, **kwargs) -> Trajectory:
    states = _propagated_cartesian(kep0, times)
    return Trajectory(times=times, states=states, state_type="cartesian", **kwargs)


def test_trajectory_conversions_controls_metadata():
    times = np.array([0.0, 100.0, 200.0])
    states = _propagated_cartesian(KEP0_CHASER, times)
    controls = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    metadata_array = np.array([3.0, 4.0])
    metadata = {
        "guidance": "iqlaw",
        "jax_array": jnp.array([1.0, 2.0]),
        "numpy_array": metadata_array,
    }
    traj = Trajectory(
        times=jnp.asarray(times),
        states=jnp.asarray(states),
        state_type="cartesian",
        controls=controls,
        control_type="accel_lvlh",
        metadata=metadata,
    )

    assert isinstance(traj.times, np.ndarray)
    assert isinstance(traj.states, np.ndarray)
    assert isinstance(traj.controls, np.ndarray)
    assert not isinstance(traj.states, jax.Array)
    assert np.allclose(traj.times, times)
    assert np.allclose(traj.states, states)
    assert traj.state_type == "cartesian"
    assert traj.control_type == "accel_lvlh"
    assert np.allclose(traj.controls, controls)
    assert traj.metadata["guidance"] == "iqlaw"
    assert isinstance(traj.metadata["jax_array"], np.ndarray)
    assert isinstance(traj.metadata["numpy_array"], np.ndarray)
    assert len(traj) == 3
    assert traj.total_tof == pytest.approx(200.0)

    # Metadata copy is independent of the input mapping and arrays.
    metadata["guidance"] = "changed"
    metadata_array[0] = -1.0
    assert traj.metadata["guidance"] == "iqlaw"
    assert traj.metadata["numpy_array"][0] == pytest.approx(3.0)

    mee_traj = traj.to_mee()
    assert mee_traj.state_type == "mee"
    assert np.allclose(mee_traj.times, times)
    assert np.allclose(mee_traj.controls, controls)
    assert mee_traj.control_type == "accel_lvlh"
    assert set(mee_traj.metadata) == set(traj.metadata)
    for key, value in traj.metadata.items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(mee_traj.metadata[key], value)
        else:
            assert mee_traj.metadata[key] == value
    mee_traj.metadata["numpy_array"][0] = 99.0
    assert traj.metadata["numpy_array"][0] == pytest.approx(3.0)
    assert mee_traj.states[0, 0] == pytest.approx(KEP0_CHASER[0], rel=1e-9)
    assert np.allclose(
        mee_traj.states,
        np.asarray(
            jax.vmap(lambda s: cartesian_to_mee(s, MU_EARTH))(jnp.asarray(states))
        ),
        atol=1e-9,
    )

    kep_traj = traj.to_kep()
    assert kep_traj.state_type == "kep"
    assert kep_traj.states[0, 0] == pytest.approx(KEP0_CHASER[0], rel=1e-9)
    assert np.allclose(kep_traj.to_mee().states, mee_traj.states, atol=1e-9)
    assert np.allclose(
        mee_traj.to_cartesian().states, states, atol=1e-6
    )
    assert np.allclose(kep_traj.to_cartesian().states, states, atol=1e-6)

    # Converting to the same type returns a copy.
    same = traj.to_cartesian()
    assert same is not traj
    assert np.allclose(same.states, traj.states)
    same.states[0, 0] = 0.0
    assert traj.states[0, 0] != 0.0


def test_trajectory_element_history():
    times = np.array([0.0, 100.0, 200.0])
    traj = _cartesian_trajectory(KEP0_CHASER, times)

    kep_hist = traj.element_history()
    assert set(kep_hist) == {"t", "a", "e", "i", "raan", "argp", "nu"}
    assert np.allclose(kep_hist["t"], times)
    assert kep_hist["a"][0] == pytest.approx(KEP0_CHASER[0], rel=1e-9)
    assert kep_hist["e"][0] == pytest.approx(KEP0_CHASER[1], abs=1e-9)

    mee_hist = traj.element_history("mee")
    assert set(mee_hist) == {"t", "a", "f", "g", "h", "k", "L"}
    mee_states = traj.to_mee().states
    for index, key in enumerate(("a", "f", "g", "h", "k", "L")):
        assert np.allclose(mee_hist[key], mee_states[:, index])

    # MEE trajectory defaults to MEE element history.
    mee_traj = traj.to_mee()
    assert set(mee_traj.element_history()) == {"t", "a", "f", "g", "h", "k", "L"}
    assert set(mee_traj.element_history("kep")) == {
        "t",
        "a",
        "e",
        "i",
        "raan",
        "argp",
        "nu",
    }

    with pytest.raises(ValueError, match="kep.*mee"):
        traj.element_history("cartesian")


def test_trajectory_sample_interpolation():
    times = np.array([0.0, 10.0, 20.0])
    states = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0, 2.0, 0.0, 0.0],
            [20.0, 0.0, 0.0, 4.0, 0.0, 0.0],
        ]
    )
    controls = np.array([[1.0, 0.0, 0.0], [3.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    traj = Trajectory(
        times=times,
        states=states,
        controls=controls,
        control_type="accel_lvlh",
        metadata={"tag": "linear"},
    )

    sampled = traj.sample([5.0, 15.0])
    assert np.allclose(sampled.times, [5.0, 15.0])
    assert np.allclose(sampled.states[:, 0], [5.0, 15.0])
    assert np.allclose(sampled.states[:, 3], [1.0, 3.0])
    assert np.allclose(sampled.controls[:, 0], [2.0, 4.0])
    assert sampled.state_type == "cartesian"
    assert sampled.control_type == "accel_lvlh"
    assert sampled.metadata == {"tag": "linear"}

    scalar = traj.sample(5.0)
    assert scalar.times.shape == (1,)
    assert np.allclose(scalar.states, [[5.0, 0.0, 0.0, 1.0, 0.0, 0.0]])

    # Single-sample trajectory can only be sampled at its own time.
    one = Trajectory(
        times=[2.0],
        states=[[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]],
        controls=[[1.0, 1.0, 1.0]],
        control_type="accel_lvlh",
    )
    assert one.total_tof == 0.0
    sampled_one = one.sample([2.0, 2.0])
    assert sampled_one.states.shape == (2, 6)
    assert np.allclose(sampled_one.states[0], one.states[0])

    for bad in ([-1.0], [21.0], [], [np.nan]):
        with pytest.raises(ValueError):
            traj.sample(bad)


def test_trajectory_validation():
    times = [0.0, 1.0]
    states = np.zeros((2, 6))

    with pytest.raises(ValueError, match="state_type"):
        Trajectory(times, states, state_type="bogus")
    with pytest.raises(ValueError, match="1D"):
        Trajectory(np.zeros((2, 1)), states)
    with pytest.raises(ValueError, match="at least one"):
        Trajectory([], np.zeros((0, 6)))
    with pytest.raises(ValueError, match="finite"):
        Trajectory([0.0, np.nan], states)
    with pytest.raises(ValueError, match="non-decreasing"):
        Trajectory([0.0, -1.0], states)
    with pytest.raises(ValueError, match="shape"):
        Trajectory(times, np.zeros((2, 5)))
    with pytest.raises(ValueError, match="same length"):
        Trajectory(times, np.zeros((3, 6)))
    bad_states = states.copy()
    bad_states[0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        Trajectory(times, bad_states)
    with pytest.raises(ValueError, match="controls"):
        Trajectory(times, states, controls=np.zeros((2, 2)))
    with pytest.raises(ValueError, match="controls"):
        Trajectory(times, states, controls=np.zeros((3, 3)))
    bad_controls = np.zeros((2, 3))
    bad_controls[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        Trajectory(times, states, controls=bad_controls)
    with pytest.raises(TypeError, match="metadata"):
        Trajectory(times, states, metadata=["not", "a", "mapping"])
    with pytest.raises(TypeError, match="control_type"):
        Trajectory(times, states, control_type=123)


def test_discrete_result_metrics():
    times = np.array([0.0, 1000.0, 5000.0])
    chaser = _cartesian_trajectory(KEP0_CHASER, times)
    target = _cartesian_trajectory(KEP0_TARGET, times)

    impulse_times = np.array([1000.0, 5000.0])
    impulse_vals = np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 12.0]])
    sequence = ImpulseSequence(
        r0=jnp.asarray(chaser.states[0, :3]),
        v0=jnp.asarray(chaser.states[0, 3:]),
        impulse_times=jnp.asarray(impulse_times),
        impulse_vals=jnp.asarray(impulse_vals),
        mu=MU_EARTH,
    )
    clf_values = np.array([0.5, 0.2, 0.001])
    result = DiscreteResult(
        sequence=sequence,
        trajectory=chaser,
        target_trajectory=target,
        clf_values=jnp.asarray(clf_values),
        extras={
            "separation_at_impulse_m": jnp.array([1.0, 2.0]),
            "phase_rad": 0.1,
        },
        metadata={"conv_tol": 1e-2, "mode": "test"},
    )

    assert isinstance(result.clf_values, np.ndarray)
    assert isinstance(result.extras["separation_at_impulse_m"], np.ndarray)
    assert result.metadata == {"conv_tol": 1e-2, "mode": "test"}

    metrics = result.metrics
    assert isinstance(metrics, TrajectoryMetrics)
    assert metrics.total_tof == pytest.approx(5000.0)
    assert metrics.total_dv == pytest.approx(17.0)
    assert metrics.n_impulses == 2
    assert metrics.initial_clf == pytest.approx(0.5)
    assert metrics.final_clf == pytest.approx(0.001)
    assert metrics.converged is True
    assert np.allclose(metrics.final_state, chaser.states[-1])
    assert np.allclose(metrics.final_target_state, target.states[-1])

    ch_mee = np.asarray(
        jax.vmap(lambda s: cartesian_to_mee(s, MU_EARTH))(
            jnp.asarray(chaser.states)
        )
    )
    tg_mee = np.asarray(
        jax.vmap(lambda s: cartesian_to_mee(s, MU_EARTH))(
            jnp.asarray(target.states)
        )
    )
    expected_final = np.concatenate(
        [
            [(ch_mee[-1, 0] - tg_mee[-1, 0]) / tg_mee[-1, 0]],
            ch_mee[-1, 1:5] - tg_mee[-1, 1:5],
        ]
    )
    assert np.allclose(metrics.final_element_error, expected_final)
    assert metrics.final_element_error_norm == pytest.approx(
        float(np.linalg.norm(expected_final))
    )
    expected_max_rel_a = np.max(
        np.abs((ch_mee[:, 0] - tg_mee[:, 0]) / tg_mee[:, 0])
    )
    expected_max_abs = np.max(np.abs(ch_mee[:, 1:5] - tg_mee[:, 1:5]))
    assert metrics.max_rel_sma_error == pytest.approx(float(expected_max_rel_a))
    assert metrics.max_abs_element_error == pytest.approx(float(expected_max_abs))

    metrics_dict = metrics.as_dict()
    assert metrics_dict["n_impulses"] == 2
    assert metrics_dict["final_element_error"] is not metrics.final_element_error
    assert np.allclose(metrics_dict["final_element_error"], expected_final)

    # Explicit converged flag overrides tolerance; target-less result has
    # None element metrics.
    result_no_target = DiscreteResult(
        sequence=sequence,
        trajectory=chaser,
        target_trajectory=None,
        clf_values=[0.5, 0.001],
        metadata={"conv_tol": 1e-6},
        extras={"converged": True},
    )
    no_target_metrics = result_no_target.metrics
    assert no_target_metrics.converged is True
    assert no_target_metrics.final_state is not None
    assert no_target_metrics.final_target_state is None
    assert no_target_metrics.final_element_error is None
    assert no_target_metrics.final_element_error_norm is None
    assert no_target_metrics.max_rel_sma_error is None
    assert no_target_metrics.max_abs_element_error is None

    # Missing CLF and empty sequence are handled gracefully.
    empty_sequence = ImpulseSequence(
        r0=jnp.asarray(chaser.states[0, :3]),
        v0=jnp.asarray(chaser.states[0, 3:]),
        impulse_times=jnp.zeros((0,)),
        impulse_vals=jnp.zeros((0, 3)),
        mu=MU_EARTH,
    )
    empty_result = DiscreteResult(
        sequence=empty_sequence,
        trajectory=chaser,
        target_trajectory=None,
        clf_values=None,
    )
    empty_metrics = empty_result.metrics
    assert empty_metrics.n_impulses == 0
    assert empty_metrics.total_dv == 0.0
    assert empty_metrics.initial_clf is None
    assert empty_metrics.final_clf is None
    assert empty_metrics.converged is False
    assert empty_metrics.total_tof == pytest.approx(5000.0)


def test_discrete_result_aligned_and_interpolated_target_errors():
    times = np.array([0.0, 100.0, 200.0])
    chaser = _cartesian_trajectory(KEP0_CHASER, times)
    target = _cartesian_trajectory(KEP0_TARGET, times)
    # Target trajectory sampled on a different grid covering the chaser times.
    target_other = _cartesian_trajectory(KEP0_TARGET, np.array([0.0, 200.0]))

    sequence = ImpulseSequence(
        r0=jnp.asarray(chaser.states[0, :3]),
        v0=jnp.asarray(chaser.states[0, 3:]),
        impulse_times=jnp.asarray([200.0]),
        impulse_vals=jnp.asarray([[1.0, 0.0, 0.0]]),
        mu=MU_EARTH,
    )
    metrics_same = DiscreteResult(
        sequence, chaser, target, clf_values=[1.0, 0.0]
    ).metrics
    metrics_other = DiscreteResult(
        sequence, chaser, target_other, clf_values=[1.0, 0.0]
    ).metrics
    assert metrics_other.max_rel_sma_error is not None
    assert metrics_other.max_abs_element_error is not None
    # Target sampling on a coarser grid interpolates the target MEE history;
    # the max errors occur at shared endpoint times and match the aligned grid.
    assert metrics_same.max_rel_sma_error is not None
    assert metrics_other.max_rel_sma_error == pytest.approx(
        metrics_same.max_rel_sma_error
    )
    assert metrics_other.max_abs_element_error == pytest.approx(
        metrics_same.max_abs_element_error
    )
    assert metrics_other.max_rel_sma_error < 0.05
    assert metrics_other.max_abs_element_error < 0.25


def test_discrete_result_validation():
    times = np.array([0.0, 1.0])
    traj = Trajectory(times, np.zeros((2, 6)))
    sequence = ImpulseSequence(
        r0=jnp.zeros(3),
        v0=jnp.zeros(3),
        impulse_times=jnp.zeros((0,)),
        impulse_vals=jnp.zeros((0, 3)),
        mu=MU_EARTH,
    )

    with pytest.raises(TypeError, match="sequence"):
        DiscreteResult(object(), traj)
    with pytest.raises(TypeError, match="trajectory"):
        DiscreteResult(sequence, "not a trajectory")
    with pytest.raises(TypeError, match="target_trajectory"):
        DiscreteResult(sequence, traj, target_trajectory="nope")
    with pytest.raises(ValueError, match="clf_values"):
        DiscreteResult(sequence, traj, clf_values=np.zeros((2, 1)))
    with pytest.raises(ValueError, match="clf_values"):
        DiscreteResult(sequence, traj, clf_values=[1.0, np.nan])
    with pytest.raises(TypeError, match="extras"):
        DiscreteResult(sequence, traj, extras=["bad"])
    with pytest.raises(TypeError, match="metadata"):
        DiscreteResult(sequence, traj, metadata=["bad"])


def test_keplerian_to_mee_preserves_si_length_for_trajectory():
    # Direct check for the SI boundary convention noted in states.py.
    kep = KEP0_CHASER
    mee = keplerian_to_mee(kep)
    assert float(mee[0]) == pytest.approx(float(kep[0]))
    times = np.array([0.0])
    cart = np.asarray(keplerian_to_cartesian(kep, MU_EARTH))[None, :]
    traj = Trajectory(times, cart, state_type="cartesian")
    assert traj.to_mee().states[0, 0] == pytest.approx(kep[0], rel=1e-9)
