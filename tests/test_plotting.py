import matplotlib

matplotlib.use("Agg")

import jax.numpy as jnp
import numpy as np
import pytest
from matplotlib import pyplot as plt
from matplotlib.figure import Figure

from ilf.guidance.framework import DiscreteGuidance
from ilf.nondim import MU_EARTH
from ilf.orbit import propagate_lagrange_dim
from ilf.plotting import (
    FIG_LARGE,
    FIG_SMALL,
    finish_figure,
    parse_percentiles,
    plot_clf,
    plot_control_history,
    plot_elements,
    plot_impulse_stem,
    plot_trajectory_3d,
    robust_limits,
    validate_percentiles,
)
from ilf.sequence import ImpulseSequence
from ilf.trajectory import Trajectory


class _ToyDiscreteGuidance(DiscreteGuidance):
    """Minimal discrete guidance law for effectivity-scan plotting tests."""

    @property
    def state_type(self) -> str:
        return "mee"

    def nondimensionalize_params(self) -> None:
        pass

    def clf(self, state, target):
        dx = state[:5] - target[:5]
        return jnp.sum(dx * dx)

    def wait_for_max_effectivity(self, state, target):
        return jnp.asarray(0.5)


def _circular_trajectory(
    radius: float = 7000e3, n: int = 50, periods: float = 1.0, **kwargs
) -> Trajectory:
    r0 = np.array([radius, 0.0, 0.0])
    v_circ = np.sqrt(MU_EARTH / radius)
    v0 = np.array([0.0, v_circ, 0.0])
    period = 2.0 * np.pi * np.sqrt(radius**3 / MU_EARTH)
    times = np.linspace(0.0, periods * period, n)
    states = []
    for t_eval in times:
        r, v = propagate_lagrange_dim(float(t_eval), r0, v0, MU_EARTH)
        states.append(np.concatenate([np.asarray(r), np.asarray(v)]))
    return Trajectory(
        times=times, states=np.asarray(states), state_type="cartesian", **kwargs
    )


def _simple_sequence() -> ImpulseSequence:
    radius = 7000e3
    r0 = np.array([radius, 0.0, 0.0])
    v_circ = np.sqrt(MU_EARTH / radius)
    v0 = np.array([0.0, v_circ, 0.0])
    return ImpulseSequence(
        r0=jnp.asarray(r0),
        v0=jnp.asarray(v0),
        impulse_times=jnp.asarray([0.0, 1800.0, 7200.0]),
        impulse_vals=jnp.asarray(
            [[10.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 5.0]]
        ),
        mu=MU_EARTH,
    )


def test_finish_figure_saves_pdf_no_show_by_default(tmp_path, monkeypatch):
    show_calls = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: show_calls.append(True))

    fig, ax = plt.subplots(figsize=FIG_SMALL)
    ax.plot([0.0, 1.0], [0.0, 1.0])
    save_path = tmp_path / "nested" / "figure.pdf"
    recorded = {}
    original_savefig = fig.savefig

    def spy_savefig(*args, **kwargs):
        recorded.update(kwargs)
        return original_savefig(*args, **kwargs)

    fig.savefig = spy_savefig
    returned = finish_figure(fig, save_path=save_path)

    assert returned is fig
    assert save_path.exists()
    assert save_path.read_bytes().startswith(b"%PDF")
    assert recorded["dpi"] == 300
    assert recorded["bbox_inches"] == "tight"
    assert show_calls == []
    assert not plt.fignum_exists(fig.number)

    # show=True invokes plt.show and leaves the figure open.
    fig2, _ = plt.subplots(figsize=FIG_SMALL)
    save_path2 = tmp_path / "shown.pdf"
    finish_figure(fig2, save_path=save_path2, show=True)
    assert show_calls == [True]
    assert save_path2.read_bytes().startswith(b"%PDF")
    assert plt.fignum_exists(fig2.number)
    plt.close(fig2)

    # No save path and show=False closes without showing.
    fig3, _ = plt.subplots(figsize=FIG_SMALL)
    finish_figure(fig3)
    assert show_calls == [True]
    assert not plt.fignum_exists(fig3.number)


def test_plot_clf_figure_size_lines_and_validation(monkeypatch):
    show_calls = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: show_calls.append(True))

    clf = np.array([0.5, 0.1, 0.001])
    times = np.array([0.0, 3600.0, 7200.0])
    fig = plot_clf(clf, times, conv_tol=1e-2, title="CLF test")

    assert tuple(fig.get_size_inches()) == FIG_SMALL
    assert len(fig.axes) == 1
    ax = fig.axes[0]
    assert len(ax.lines) == 2
    assert ax.get_title() == "CLF test"
    assert ax.get_xlabel() == "Time (h)"
    assert np.allclose(ax.lines[0].get_xdata(), [0.0, 1.0, 2.0])
    assert np.allclose(ax.lines[0].get_ydata(), clf)
    assert ax.lines[1].get_ydata()[0] == pytest.approx(1e-2)
    assert show_calls == []
    plt.close(fig)

    fig_step = plot_clf(clf)
    assert fig_step.axes[0].get_xlabel() == "Step"
    assert np.allclose(fig_step.axes[0].lines[0].get_xdata(), [0, 1, 2])
    plt.close(fig_step)

    with pytest.raises(ValueError, match="non-empty"):
        plot_clf([])
    with pytest.raises(ValueError, match="same shape"):
        plot_clf(clf, times[:2])
    with pytest.raises(ValueError, match="finite"):
        plot_clf([1.0, np.nan])


def test_plot_impulse_stem_renders_impulses():
    seq = _simple_sequence()
    fig = plot_impulse_stem(seq)

    assert tuple(fig.get_size_inches()) == FIG_SMALL
    assert len(fig.axes) == 1
    ax = fig.axes[0]
    assert ax.get_xlabel() == "Time (h)"
    assert "m/s" in ax.get_ylabel()
    # Ball-and-stick: one LineCollection of vertical stems + one marker line.
    assert len(ax.collections) == 1
    assert len(ax.collections[0].get_segments()) == 3
    marker_lines = [line for line in ax.lines if line.get_marker() == "o"]
    assert len(marker_lines) == 1
    assert np.allclose(marker_lines[0].get_xdata(), [0.0, 0.5, 2.0])
    assert np.allclose(marker_lines[0].get_ydata(), [10.0, 20.0, 5.0])
    plt.close(fig)

    fig_raw = plot_impulse_stem(
        np.array([0.0, 3600.0]),
        np.array([[3.0, 4.0, 0.0], [0.0, 6.0, 8.0]]),
        time_unit="s",
    )
    raw_ax = fig_raw.axes[0]
    assert raw_ax.get_xlabel() == "Time (s)"
    assert len(raw_ax.collections[0].get_segments()) == 2
    raw_markers = [line for line in raw_ax.lines if line.get_marker() == "o"]
    assert np.allclose(raw_markers[0].get_ydata(), [5.0, 10.0])
    plt.close(fig_raw)

    empty = ImpulseSequence(
        r0=jnp.zeros(3),
        v0=jnp.zeros(3),
        impulse_times=jnp.zeros((0,)),
        impulse_vals=jnp.zeros((0, 3)),
        mu=MU_EARTH,
    )
    fig_empty = plot_impulse_stem(empty)
    assert len(fig_empty.axes) == 1
    assert len(fig_empty.axes[0].collections) == 0
    plt.close(fig_empty)

    with pytest.raises(ValueError, match="matching"):
        plot_impulse_stem([0.0, 1.0], [1.0])
    with pytest.raises(ValueError, match="time_unit"):
        plot_impulse_stem(seq, time_unit="days")


def test_plot_elements_two_by_three_grid_and_target(tmp_path):
    chaser = _circular_trajectory(radius=7000e3, n=20)
    target = _circular_trajectory(radius=7200e3, n=20)

    fig = plot_elements(chaser, target=target, title="Elements")
    assert tuple(fig.get_size_inches()) == FIG_LARGE
    assert len(fig.axes) == 6
    for ax in fig.axes:
        assert len(ax.lines) == 2
    assert fig.axes[0].get_ylabel() == "a (km)"
    assert fig.axes[0].get_legend() is not None
    assert fig.axes[3].get_xlabel() == "Time (h)"
    assert fig.axes[5].get_xlabel() == "Time (h)"
    assert np.allclose(fig.axes[0].lines[0].get_ydata(), 7000.0, rtol=1e-9)
    assert np.allclose(fig.axes[0].lines[1].get_ydata(), 7200.0, rtol=1e-9)
    plt.close(fig)

    # MEE display from a Cartesian trajectory.
    fig_mee = plot_elements(chaser, state_type="mee")
    assert len(fig_mee.axes) == 6
    assert fig_mee.axes[0].get_ylabel() == "a (km)"
    assert "L" in fig_mee.axes[5].get_ylabel()
    for ax in fig_mee.axes:
        assert len(ax.lines) == 1
    plt.close(fig_mee)

    # Raw states + times, display defaults to Keplerian.
    fig_raw = plot_elements(
        np.asarray(chaser.states),
        chaser.times,
        state_type="cartesian",
        save_path=tmp_path / "elements.pdf",
    )
    assert len(fig_raw.axes) == 6
    assert (tmp_path / "elements.pdf").read_bytes().startswith(b"%PDF")
    assert not plt.fignum_exists(fig_raw.number)
    assert fig_raw.axes[0].get_ylabel() == "a (km)"

    with pytest.raises(ValueError, match="times are required"):
        plot_elements(np.asarray(chaser.states))


def test_plot_elements_wraps_angles_for_display_only():
    times = np.array([0.0, 3600.0, 7200.0])
    chaser_kep = np.tile(
        np.array([7000e3, 0.01, 0.5, 0.3, 4.0, 0.0]), (times.size, 1)
    )
    chaser_kep[:, 5] = [-0.5, 1.0, 7.0]
    target_kep = np.array([[7050e3, 0.02, 0.4, 2.8, 5.0, 6.6759]])
    chaser = Trajectory(times=times, states=chaser_kep, state_type="kep")
    target = Trajectory(
        times=np.array([0.0]), states=target_kep, state_type="kep"
    )

    fig = plot_elements(chaser, state_type="kep", target=target)
    for index in (3, 4, 5):
        chaser_deg = fig.axes[index].lines[0].get_ydata()
        target_deg = fig.axes[index].lines[1].get_ydata()
        assert np.all((chaser_deg >= 0.0) & (chaser_deg < 360.0))
        assert np.all((target_deg >= 0.0) & (target_deg < 360.0))
    assert np.allclose(
        fig.axes[5].lines[0].get_ydata(),
        np.degrees(np.mod([-0.5, 1.0, 7.0], 2.0 * np.pi)),
        atol=1e-9,
    )
    assert np.allclose(
        fig.axes[5].lines[1].get_ydata(),
        [np.degrees(np.mod(6.6759, 2.0 * np.pi))],
        atol=1e-9,
    )
    assert "0, 360" in fig.axes[5].get_ylabel()
    # Plotting wraps a display copy; stored trajectory states are untouched.
    assert np.allclose(chaser.states[:, 5], [-0.5, 1.0, 7.0])
    assert np.allclose(target.states[0, 5], 6.6759)
    plt.close(fig)

    chaser_mee = np.tile(
        np.array([7000e3, 0.0, 0.0, 0.0, 0.0, 0.0]), (times.size, 1)
    )
    chaser_mee[:, 5] = [-0.2, 6.9, 12.0]
    target_mee = np.array([[7050e3, 0.0, 0.0, 0.0, 0.0, 6.6759]])
    chaser_m = Trajectory(times=times, states=chaser_mee, state_type="mee")
    target_m = Trajectory(
        times=np.array([0.0]), states=target_mee, state_type="mee"
    )
    fig_mee = plot_elements(chaser_m, state_type="mee", target=target_m)
    assert np.allclose(
        fig_mee.axes[5].lines[0].get_ydata(),
        np.degrees(np.mod([-0.2, 6.9, 12.0], 2.0 * np.pi)),
        atol=1e-9,
    )
    assert np.allclose(
        fig_mee.axes[5].lines[1].get_ydata(),
        [np.degrees(np.mod(6.6759, 2.0 * np.pi))],
        atol=1e-9,
    )
    assert "L" in fig_mee.axes[5].get_ylabel()
    assert "0, 360" in fig_mee.axes[5].get_ylabel()
    assert np.allclose(chaser_m.states[:, 5], [-0.2, 6.9, 12.0])
    plt.close(fig_mee)


def test_plot_control_history():
    controls = np.array(
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]
    )
    base = _circular_trajectory(radius=7000e3, n=3)
    times = base.times.copy()
    traj = Trajectory(
        times=times,
        states=base.states,
        controls=controls,
        control_type="accel_lvlh",
    )

    fig = plot_control_history(traj)
    assert tuple(fig.get_size_inches()) == FIG_SMALL
    assert len(fig.axes) == 1
    ax = fig.axes[0]
    assert len(ax.lines) == 3
    assert ax.get_xlabel() == "Time (h)"
    assert "accel_lvlh" in ax.get_ylabel()
    assert ax.get_legend() is not None
    assert np.allclose(ax.lines[0].get_ydata(), controls[:, 0])
    plt.close(fig)

    fig_raw = plot_control_history(controls, times=times)
    assert len(fig_raw.axes[0].lines) == 3
    plt.close(fig_raw)

    traj_no_controls = _circular_trajectory(radius=7000e3, n=10)
    with pytest.raises(ValueError, match="No control history"):
        plot_control_history(traj_no_controls)
    with pytest.raises(ValueError, match="matching"):
        plot_control_history(controls, times=times[:2])


def test_plot_trajectory_3d_earth_and_impulses(tmp_path):
    traj = _circular_trajectory(radius=7000e3, n=40)
    seq = _simple_sequence()

    fig = plot_trajectory_3d(traj, impulses=seq, title="3D orbit")
    assert tuple(fig.get_size_inches()) == FIG_LARGE
    ax = fig.axes[0]
    assert ax.name == "3d"
    assert ax.get_title() == "3D orbit"
    # Decluttered 3D view hides axes/ticks/labels but keeps the plot content.
    assert ax.axison is False
    assert ax.get_xlabel() == ""
    assert ax.get_ylabel() == ""
    assert ax.get_zlabel() == ""
    # Earth surface, trajectory collection, impulse scatter.
    assert len(ax.collections) >= 3
    labels = [text.get_text() for text in ax.get_legend().get_texts()]
    assert "Impulses" in labels
    plt.close(fig)

    # Target overlay and raw impulse positions.
    target = _circular_trajectory(radius=7200e3, n=20)
    impulse_positions = np.array(
        [[7000e3, 0.0, 0.0], [0.0, 7000e3, 0.0]]
    )
    fig2 = plot_trajectory_3d(
        times=traj.times,
        states=traj.states,
        target=target,
        impulses=impulse_positions,
    )
    labels2 = [text.get_text() for text in fig2.axes[0].get_legend().get_texts()]
    assert "Target" in labels2
    assert "Impulses" in labels2
    plt.close(fig2)

    save_path = tmp_path / "traj3d.pdf"
    fig3 = plot_trajectory_3d(traj, save_path=save_path)
    assert save_path.read_bytes().startswith(b"%PDF")
    assert not plt.fignum_exists(fig3.number)

    with pytest.raises(ValueError, match="Provide a Trajectory"):
        plot_trajectory_3d()
    with pytest.raises(ValueError, match="either a Trajectory"):
        plot_trajectory_3d(traj, times=traj.times)


def test_impulse_sequence_plot_trajectory_saves_immediately(tmp_path, monkeypatch):
    show_calls = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: show_calls.append(True))

    seq = _simple_sequence()
    times = np.linspace(0.0, float(seq.impulse_times[-1]), 20)
    save_path = tmp_path / "seq_traj.pdf"

    fig = seq.plot_trajectory(times, save_path=str(save_path), show=False)
    assert save_path.exists()
    assert save_path.read_bytes().startswith(b"%PDF")
    assert show_calls == []
    assert not plt.fignum_exists(fig.number)

    # Legacy interactive default when neither save_path nor show is given.
    fig_legacy = seq.plot_trajectory(times)
    assert show_calls == [True]
    assert plt.fignum_exists(fig_legacy.number)
    plt.close(fig_legacy)


def test_robust_limits_percentiles_padding_log_and_clipping():
    values = np.concatenate([np.linspace(0.0, 100.0, 1000), [1e6]])
    limits = robust_limits(
        values, lower_pct=1.0, upper_pct=99.0, pad=0.0
    )
    q_lo, q_hi = np.percentile(values, [1.0, 99.0])
    assert limits.lower == pytest.approx(q_lo)
    assert limits.upper == pytest.approx(q_hi)
    assert limits.n_finite == values.size
    assert limits.n_clipped_low == int(np.sum(values < limits.lower))
    assert limits.n_clipped_high == int(np.sum(values > limits.upper))
    assert limits.n_clipped_high >= 1
    assert "p1-p99" in limits.annotation("y")
    assert "clipped" in limits.annotation("y")

    padded = robust_limits(
        values, lower_pct=1.0, upper_pct=99.0, pad=0.1
    )
    assert padded.lower < limits.lower
    assert padded.upper > limits.upper

    zeroed = robust_limits(
        np.array([10.0, 20.0, 30.0]),
        lower_pct=0.0,
        upper_pct=100.0,
        pad=0.0,
        include_zero=True,
    )
    assert zeroed.lower == 0.0
    assert zeroed.upper == pytest.approx(30.0)

    # Log-space limits stay positive and ignore/count non-positive values.
    positive = np.geomspace(1e-3, 1e3, 500)
    log_limits = robust_limits(
        np.concatenate([positive, [0.0, -1.0]]),
        lower_pct=1.0,
        upper_pct=99.0,
        pad=0.0,
        log=True,
    )
    expected_lo = np.exp(np.percentile(np.log(positive), 1.0))
    expected_hi = np.exp(np.percentile(np.log(positive), 99.0))
    assert log_limits.lower == pytest.approx(expected_lo)
    assert log_limits.upper == pytest.approx(expected_hi)
    assert log_limits.lower > 0.0
    assert log_limits.n_clipped_low >= 2
    with pytest.raises(ValueError, match="include_zero"):
        robust_limits(positive, log=True, include_zero=True)

    # Degenerate, empty, and all-non-finite input fall back safely.
    constant = robust_limits([5.0, 5.0, 5.0])
    assert constant.lower < 5.0 < constant.upper
    assert not constant.used_fallback
    empty = robust_limits([np.nan, np.inf])
    assert empty.n_finite == 0
    assert empty.used_fallback
    assert (empty.lower, empty.upper) == (0.0, 1.0)
    assert "no finite data" in empty.annotation("y")
    assert "fallback" in empty.annotation("y")
    empty_log = robust_limits([0.0, -2.0], log=True)
    assert empty_log.used_fallback and empty_log.lower > 0.0
    assert "no positive finite data" in empty_log.annotation("y")
    assert "fallback" in empty_log.annotation("y")

    # Usable values can still hit fallback when padded bounds overflow.
    max_float = np.finfo(float).max
    with np.errstate(over="ignore"):
        overflow = robust_limits([max_float, max_float])
    assert overflow.n_finite == 2
    assert overflow.used_fallback
    assert "fallback" in overflow.annotation("x")

    for bad in ((150.0, 200.0), (-1.0, 50.0), (50.0, 50.0), (0.0, 101.0)):
        with pytest.raises(ValueError, match="percentiles"):
            robust_limits(values, lower_pct=bad[0], upper_pct=bad[1])


def test_parse_and_validate_percentiles():
    assert validate_percentiles((0.5, 99.5)) == (0.5, 99.5)
    assert parse_percentiles("1, 99") == (1.0, 99.0)
    assert parse_percentiles("0.5 99.5") == (0.5, 99.5)
    for bad in ("1", "1,99,100", "a,b", "99,1", "-1,50", "nan,99"):
        with pytest.raises(ValueError):
            parse_percentiles(bad)


def test_plot_effectivity_scan_saves_headlessly(tmp_path, monkeypatch):
    show_calls = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: show_calls.append(True))

    guidance = _ToyDiscreteGuidance(params={}, gamma=1.0)
    state = jnp.array([1.1, 0.01, 0.0, 0.0, 0.0, 0.0])
    target = jnp.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    save_path = tmp_path / "effectivity.pdf"
    fig = guidance.plot_effectivity_scan(
        state, target, num_points=10, save_path=save_path
    )
    assert isinstance(fig, Figure)
    assert tuple(fig.get_size_inches()) == FIG_SMALL
    assert len(fig.axes) == 1
    assert len(fig.axes[0].lines) >= 2
    assert save_path.read_bytes().startswith(b"%PDF")
    assert show_calls == []
    assert not plt.fignum_exists(fig.number)

    # Default (no save path, show=False) returns an open figure without show.
    fig_default = guidance.plot_effectivity_scan(state, target, num_points=5)
    assert show_calls == []
    assert plt.fignum_exists(fig_default.number)
    plt.close(fig_default)
