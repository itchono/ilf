import jax.numpy as jnp
import numpy as np
import pytest

from ilf.maneuvers import hohmann_transfer
from ilf.nondim import MU_EARTH
from ilf.orbit import propagate_lagrange_dim
from ilf.sequence import ImpulseSequence
from ilf.trajectory import Trajectory


def test_impulse_sequence():
    starting_radius = 7000e3
    ending_radius = 10000e3

    r0 = np.array([starting_radius, 0, 0])
    v_circ = np.sqrt(MU_EARTH / np.linalg.norm(r0))
    v0 = np.array([0, v_circ, 0])

    T0 = (
        2 * np.pi * np.sqrt(starting_radius**3 / MU_EARTH)
    )  # orbital period of starting orbit

    # hohmann transfer
    impulse_times, impulse_dvs = hohmann_transfer(
        starting_radius, ending_radius, MU_EARTH
    )
    impulse_times += (
        T0 / 2
    )  # shift impulse times to be after one half orbit of starting orbit

    # modify impulse dvs to be in given coordinate system
    impulse_vals = np.array(
        [
            [0, -impulse_dvs[0], 0],
            [0, impulse_dvs[1], 0],
        ]
    )  # hack: we are half an orbit ahead, so everything is backwards

    seq = ImpulseSequence(r0, v0, impulse_times, impulse_vals, MU_EARTH)

    positions, velocities = seq.pos_vel_at_impulses

    expected_positions = np.array(
        [
            [-7.00000000e06, 6.86309549e-09, 0.00000000e00],
            [1.00000000e07, -3.21366388e-08, 0.00000000e00],
        ]
    )
    expected_velocities = np.array(
        [
            [-7.89589247e-12, -8.18484397e03, 0.00000000e00],
            [1.56781161e-11, 6.31348115e03, 0.00000000e00],
        ]
    )

    assert np.allclose(positions, expected_positions, rtol=1e-6, atol=1)
    assert np.allclose(velocities, expected_velocities, rtol=1e-6, atol=1)


def _circular_sequence(impulse_times, impulse_vals=None):
    """Build a simple circular-orbit sequence with the given impulses."""
    radius = 7000e3
    r0 = np.array([radius, 0.0, 0.0])
    v_circ = np.sqrt(MU_EARTH / radius)
    v0 = np.array([0.0, v_circ, 0.0])
    times = np.asarray(impulse_times, dtype=float)
    if impulse_vals is None:
        impulse_vals = np.tile(np.array([[0.0, 100.0, 0.0]]), (len(times), 1))
    return ImpulseSequence(
        r0=jnp.asarray(r0),
        v0=jnp.asarray(v0),
        impulse_times=jnp.asarray(times),
        impulse_vals=jnp.asarray(np.asarray(impulse_vals, dtype=float)),
        mu=MU_EARTH,
    )


def test_sample_trajectory_exact_impulse_epochs_use_post_impulse_state():
    seq = _circular_sequence([100.0, 200.0])
    pos_ckpts, vel_ckpts = seq.pos_vel_at_impulses
    pos_ckpts = np.asarray(pos_ckpts)
    vel_ckpts = np.asarray(vel_ckpts)

    positions, velocities = seq.sample_trajectory(np.array([100.0, 200.0]))
    assert np.allclose(positions, pos_ckpts, atol=1e-6)
    assert np.allclose(velocities, vel_ckpts, atol=1e-9)

    # Exact epoch 0 is pre-impulse when the first impulse is later.
    p0, v0 = seq.sample_trajectory(0.0)
    assert np.allclose(p0, np.asarray(seq.r0), atol=1e-9)
    assert np.allclose(v0, np.asarray(seq.v0), atol=1e-12)

    # Just before an impulse differs from the post-impulse state.
    p_before, v_before = seq.sample_trajectory(100.0 - 1e-6)
    r_exp, v_exp = propagate_lagrange_dim(
        100.0 - 1e-6, seq.r0, seq.v0, MU_EARTH
    )
    assert np.allclose(p_before, r_exp, atol=1e-6)
    assert np.allclose(v_before, v_exp, atol=1e-9)
    assert not np.allclose(v_before, vel_ckpts[0], atol=1.0)


def test_sample_trajectory_between_impulses_and_beyond():
    seq = _circular_sequence([100.0, 200.0])
    pos_ckpts, vel_ckpts = seq.pos_vel_at_impulses
    pos_ckpts = np.asarray(pos_ckpts)
    vel_ckpts = np.asarray(vel_ckpts)

    # Between impulses: propagate from the first post-impulse checkpoint.
    p_mid, v_mid = seq.sample_trajectory(150.0)
    r_expected, v_expected = propagate_lagrange_dim(
        50.0, pos_ckpts[0], vel_ckpts[0], MU_EARTH
    )
    assert np.allclose(p_mid, r_expected, atol=1e-6)
    assert np.allclose(v_mid, v_expected, atol=1e-9)

    # Beyond the last impulse: propagate from the last checkpoint.
    p_after, v_after = seq.sample_trajectory(350.0)
    r_expected, v_expected = propagate_lagrange_dim(
        150.0, pos_ckpts[-1], vel_ckpts[-1], MU_EARTH
    )
    assert np.allclose(p_after, r_expected, atol=1e-6)
    assert np.allclose(v_after, v_expected, atol=1e-9)


def test_sample_trajectory_negative_times_and_t0_impulse():
    seq = _circular_sequence([100.0])
    radius = np.linalg.norm(np.asarray(seq.r0))

    p_back, v_back = seq.sample_trajectory(-50.0)
    p_fwd, _v_fwd = seq.sample_trajectory(50.0)
    r_exp, v_exp = propagate_lagrange_dim(-50.0, seq.r0, seq.v0, MU_EARTH)
    assert np.allclose(p_back, r_exp, atol=1e-6)
    assert np.allclose(v_back, v_exp, atol=1e-9)
    assert np.linalg.norm(p_back) == pytest.approx(radius, rel=1e-12)
    assert np.linalg.norm(v_back) == pytest.approx(np.linalg.norm(seq.v0), rel=1e-12)
    # Forward/backward symmetry on a circular orbit.
    assert p_back[0] == pytest.approx(p_fwd[0], rel=1e-12)
    assert p_back[1] == pytest.approx(-p_fwd[1], abs=1e-3)

    # Impulse at t=0: exact t=0 returns post-impulse, negative t pre-impulse.
    seq0 = _circular_sequence([0.0, 10.0])
    _pos_ckpts, vel_ckpts = seq0.pos_vel_at_impulses
    p0, v0 = seq0.sample_trajectory(0.0)
    assert np.allclose(p0, np.asarray(seq0.r0), atol=1e-9)
    assert np.allclose(v0, np.asarray(vel_ckpts[0]), atol=1e-9)
    p_neg, v_neg = seq0.sample_trajectory(-10.0)
    r_exp, v_exp = propagate_lagrange_dim(
        -10.0, seq0.r0, seq0.v0, MU_EARTH
    )
    assert np.allclose(p_neg, r_exp, atol=1e-6)
    assert np.allclose(v_neg, v_exp, atol=1e-9)


def test_sample_trajectory_empty_sequence_scalar_and_array_inputs():
    seq = _circular_sequence([])
    positions, velocities = seq.sample_trajectory(np.array([-10.0, 0.0, 10.0]))
    assert positions.shape == (3, 3)
    assert velocities.shape == (3, 3)
    for index, t_eval in enumerate((-10.0, 0.0, 10.0)):
        r_exp, v_exp = propagate_lagrange_dim(t_eval, seq.r0, seq.v0, MU_EARTH)
        assert np.allclose(positions[index], r_exp, atol=1e-6)
        assert np.allclose(velocities[index], v_exp, atol=1e-9)

    p_scalar, v_scalar = seq.sample_trajectory(25.0)
    assert p_scalar.shape == (3,)
    assert v_scalar.shape == (3,)
    r_exp, v_exp = propagate_lagrange_dim(25.0, seq.r0, seq.v0, MU_EARTH)
    assert np.allclose(p_scalar, r_exp, atol=1e-6)
    assert np.allclose(v_scalar, v_exp, atol=1e-9)

    # Array/scalar consistency for a non-empty sequence.
    seq2 = _circular_sequence([100.0])
    p_arr, v_arr = seq2.sample_trajectory([0.0, 50.0, 100.0])
    assert p_arr.shape == (3, 3)
    p_s, v_s = seq2.sample_trajectory(50.0)
    assert np.allclose(p_s, p_arr[1], atol=1e-12)
    assert np.allclose(v_s, v_arr[1], atol=1e-12)

    empty_times = seq2.sample_trajectory(np.array([]))
    assert empty_times[0].shape == (0, 3)
    assert empty_times[1].shape == (0, 3)

    with pytest.raises(ValueError, match="finite"):
        seq2.sample_trajectory(np.nan)


def test_as_latex_table_total_row_has_clf_placeholder_cell():
    seq = _circular_sequence([100.0, 200.0])
    clf_values = np.array([1.0, 0.1, 0.01])

    def total_row(table: str) -> str:
        matches = [line for line in table.splitlines() if r"\text{(Total)}" in line]
        assert len(matches) == 1
        return matches[0]

    with_clf = total_row(seq.as_latex_table(clf_values=clf_values))
    cells_with_clf = with_clf.split(r"\\")[0].split("&")
    assert len(cells_with_clf) == 4
    assert cells_with_clf[-1].strip() == ""

    without_clf = total_row(seq.as_latex_table())
    cells_without_clf = without_clf.split(r"\\")[0].split("&")
    assert len(cells_without_clf) == 3


def test_as_latex_table_clf_values_use_explicit_num_and_compile_safe():
    seq = _circular_sequence([100.0, 200.0])
    clf_values = np.array([1.0, 0.1, 0.01])
    table = seq.as_latex_table(clf_values=clf_values)

    # No column-level \num command (it would wrap the empty total cell).
    assert r"column{4}={cmd=\num}" not in table
    assert r"\num{}" not in table

    rows = table.splitlines()
    initial = next(line for line in rows if r"\text{(Initial)}" in line)
    assert r"& \num{1.0000e+00} \\" in initial
    step1 = next(line for line in rows if line.strip().startswith("1 "))
    step2 = next(line for line in rows if line.strip().startswith("2 "))
    assert r"& \num{1.0000e-01} \\" in step1
    assert r"& \num{1.0000e-02} \\" in step2

    total = next(line for line in rows if r"\text{(Total)}" in line)
    cells = total.split(r"\\")[0].split("&")
    assert len(cells) == 4
    assert cells[-1].strip() == ""
    assert r"\num" not in total

    # Without CLF the table remains a plain three-column table.
    plain = seq.as_latex_table()
    assert r"\num" not in plain
    assert r"column{4}" not in plain


def test_to_trajectory_helper():
    seq = _circular_sequence([100.0, 200.0])
    defaults = seq.to_trajectory(n_samples=11)
    assert isinstance(defaults, Trajectory)
    assert defaults.state_type == "cartesian"
    assert defaults.times.shape == (11,)
    assert defaults.times[0] == 0.0
    assert defaults.times[-1] == pytest.approx(200.0)
    assert defaults.states.shape == (11, 6)
    assert defaults.metadata["mu"] == pytest.approx(MU_EARTH)

    custom_times = np.array([0.0, 100.0, 250.0])
    custom = seq.to_trajectory(times=custom_times)
    pos, vel = seq.sample_trajectory(custom_times)
    assert np.allclose(custom.states, np.column_stack([pos, vel]), atol=1e-9)

    empty = _circular_sequence([]).to_trajectory()
    assert empty.times.shape == (1,)
    assert empty.total_tof == 0.0
    assert np.allclose(empty.states[0], np.concatenate([seq.r0, seq.v0]))
