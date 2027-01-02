"""Tests for the E1 single-case paper-asset script."""

import csv
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
from matplotlib import pyplot as plt

from ilf.nondim import MU_EARTH
from ilf.sequence import ImpulseSequence

SCRIPT_PATH = (
    Path(__file__).resolve().parents[1] / "scripts" / "paper_single_case.py"
)


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "paper_single_case_script", SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def module():
    return _load_script()


def _fake_elements(n=40, offset=0.0):
    t = np.linspace(0.0, 1.0, n)
    return {
        "t": t,
        "a": 7.0e6 + offset + 1.0e4 * t,
        "e": 0.002 + 1.0e-4 * t,
        "i": 1.5 + 1.0e-3 * t,
        "raan": 2.8 - 0.1 * t,
        "argp": 0.9 + 0.2 * t,
        "nu": 0.2 + 0.1 * t,
    }


def _fake_sequence(times_s=(600.0, 1800.0, 3600.0)):
    radius = 7000e3
    r0 = np.array([radius, 0.0, 0.0])
    v0 = np.array([0.0, np.sqrt(MU_EARTH / radius), 0.0])
    times = np.asarray(times_s, dtype=float)
    vals = np.tile(np.array([[10.0, 0.0, 0.0]]), (len(times), 1))
    return ImpulseSequence(
        r0=jnp.asarray(r0),
        v0=jnp.asarray(v0),
        impulse_times=jnp.asarray(times),
        impulse_vals=jnp.asarray(vals),
        mu=MU_EARTH,
    )


def _fake_discrete_run(module, key, label, color, *, tof_h=5.0):
    seq = _fake_sequence((600.0, 1800.0, tof_h * 3600.0))
    clf = np.array([0.3, 0.01, 0.001, 3.0e-7])
    times_h = np.linspace(0.0, tof_h, 40)
    return module.DiscreteRun(
        key=key,
        label=label,
        color=color,
        sequence=seq,
        clf_values=clf,
        times_h=times_h,
        clf_times_h=np.array([0.0, 600.0 / 3600.0, 0.5, tof_h]),
        elements=_fake_elements(),
        wall_s=0.01,
    )


def _fake_continuous_run(
    module, key, label, discrete_label, color, *, tof_h=800.0
):
    n = 40
    times_h = np.linspace(0.0, tof_h, n)
    result = SimpleNamespace(
        n_steps=123,
        total_dv=2800.0,
        total_tof=tof_h * 3600.0,
        initial_clf=0.05,
        final_clf=8.0e-7,
        converged=True,
        status="converged",
    )
    return module.ContinuousRun(
        key=key,
        label=label,
        discrete_label=discrete_label,
        color=color,
        result=result,
        clf_values=np.geomspace(0.05, 8.0e-7, n),
        times_h=times_h,
        clf_times_h=times_h.copy(),
        elements=_fake_elements(n=n),
        wall_s=0.1,
    )


def test_cli_defaults_and_validation(module):
    args = module.parse_args([])
    assert args.output_dir == Path("results/paper_assets/e1")
    assert args.gamma == pytest.approx(100.0)
    assert args.conv_tol == pytest.approx(1e-6)
    assert args.max_steps == 50
    assert args.max_accel == pytest.approx(0.001)
    assert args.max_time_h == pytest.approx(1200.0)
    assert args.n_samples >= 2

    custom = module.parse_args(
        [
            "--output-dir",
            "/tmp/e1",
            "--gamma",
            "50",
            "--conv-tol",
            "1e-5",
            "--max-steps",
            "10",
            "--max-accel",
            "0.002",
            "--max-time-h",
            "10",
            "--n-samples",
            "50",
        ]
    )
    assert custom.output_dir == Path("/tmp/e1")
    assert custom.gamma == pytest.approx(50.0)
    assert custom.conv_tol == pytest.approx(1e-5)
    assert custom.max_steps == 10
    assert custom.max_accel == pytest.approx(0.002)
    assert custom.max_time_h == pytest.approx(10.0)
    assert custom.n_samples == 50

    for bad in (
        ["--gamma", "0"],
        ["--gamma", "nan"],
        ["--conv-tol", "0"],
        ["--max-steps", "0"],
        ["--max-accel", "-0.1"],
        ["--max-time-h", "0"],
        ["--n-samples", "1"],
    ):
        with pytest.raises(SystemExit):
            module.parse_args(bad)


def test_wrap_angle_deg_and_target_display(module):
    wrapped = module.wrap_angle_deg(
        np.array([0.0, np.pi / 2.0, 2.0 * np.pi, -np.pi / 2.0])
    )
    np.testing.assert_allclose(wrapped, [0.0, 90.0, 0.0, 270.0], atol=1e-9)

    assert module._target_display("a") == pytest.approx(
        module.KEPT[0] * 1e-3
    )
    assert module._target_display("e") == pytest.approx(module.KEPT[1])
    assert module._target_display("i") == pytest.approx(
        np.degrees(module.KEPT[2])
    )
    assert module._target_display("raan") == pytest.approx(
        np.degrees(module.KEPT[3])
    )
    assert module._target_display("argp") == pytest.approx(
        np.degrees(module.KEPT[4])
    )


def test_build_base_cases_figure_no_titles_colors_and_legend(module):
    runs = [
        _fake_discrete_run(module, key, label, color)
        for key, label, color in module.DISCRETE_SPECS
    ]
    fig = module.build_base_cases_figure(runs)
    assert len(fig.axes) == 6
    assert all(ax.get_title() == "" for ax in fig.axes)
    assert [ax.get_ylabel() for ax in fig.axes[:5]] == [
        "a (km)",
        "e",
        "i (deg)",
        r"$\Omega$ (deg)",
        r"$\omega$ (deg)",
    ]
    assert "Impulse" in fig.axes[5].get_ylabel()
    assert [ax.get_xlabel() for ax in fig.axes[3:]] == [
        "Time (h)",
        "Time (h)",
        "Time (h)",
    ]

    panel0_colors = {line.get_color() for line in fig.axes[0].lines}
    assert {"tab:blue", "tab:orange", "tab:green", "black"} <= panel0_colors
    # Angular panels contain wrapped [0, 360) values in degrees.
    for ax in (fig.axes[3], fig.axes[4]):
        for line in ax.lines:
            data = np.asarray(line.get_ydata(), dtype=float)
            assert np.all((data >= 0.0) & (data <= 360.0))

    # Target lines are black dashed on panels 231-235.
    for ax in fig.axes[:5]:
        target_lines = [
            line
            for line in ax.lines
            if line.get_color() == "black"
            and line.get_linestyle() == "--"
        ]
        assert len(target_lines) == 1

    # Impulse panel has ball-and-stick stems and circle markers.
    assert len(fig.axes[5].collections) == 3
    marker_lines = [
        line for line in fig.axes[5].lines if line.get_marker() == "o"
    ]
    assert len(marker_lines) == 3
    assert {line.get_color() for line in marker_lines} == {
        "tab:blue",
        "tab:orange",
        "tab:green",
    }

    assert len(fig.legends) == 1
    legend_labels = [text.get_text() for text in fig.legends[0].get_texts()]
    assert legend_labels == ["IMCCM", "IQ-law", "IM-Ilgen", "Target"]
    plt.close(fig)


def test_build_base_cases_cont_figure_styles_and_secondary_axis(module):
    continuous = [
        _fake_continuous_run(module, key, label, disc_label, color)
        for key, label, disc_label, color in module.CONTINUOUS_SPECS
    ]
    discrete = [
        _fake_discrete_run(module, key, label, color)
        for key, label, color in module.DISCRETE_SPECS
    ]
    fig = module.build_base_cases_cont_figure(continuous, discrete)
    assert len(fig.axes) == 6
    assert all(ax.get_title() == "" for ax in fig.axes)
    assert fig.axes[5].get_yscale() == "log"
    assert fig.axes[5].get_ylabel() == "CLF"

    # Solid continuous lines and dashed square-marker discrete lines share
    # the paired explicit colors.
    pair_colors = {"tab:blue", "tab:orange", "tab:green"}
    solid = [
        line
        for line in fig.axes[0].lines
        if line.get_linestyle() == "-"
        and line.get_color() in pair_colors
    ]
    dashed = [
        line
        for line in fig.axes[0].lines
        if line.get_linestyle() == "--"
        and line.get_color() in pair_colors
    ]
    assert {line.get_color() for line in solid} == pair_colors
    assert {line.get_color() for line in dashed} == pair_colors
    assert all(line.get_marker() == "s" for line in dashed)

    # Secondary top time axis only on the top row; ticks 0..7 discrete hours.
    fig.canvas.draw()
    top_max_h = 800.0
    disc_max_h = 5.0
    expected_xmax = top_max_h * 1.02 / (top_max_h / disc_max_h)
    for ax in fig.axes[:3]:
        assert len(ax.child_axes) == 1
        secondary = ax.child_axes[0]
        np.testing.assert_allclose(
            secondary.get_xticks(), [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        )
        assert secondary.get_xlim()[1] == pytest.approx(
            expected_xmax, rel=1e-6
        )
    for ax in fig.axes[3:]:
        assert len(ax.child_axes) == 0

    assert len(fig.legends) == 1
    labels = [text.get_text() for text in fig.legends[0].get_texts()]
    assert labels == [
        "CCM",
        "IMCCM",
        "Q-law",
        "IQ-law",
        "M-Ilgen",
        "IM-Ilgen",
        "Target",
    ]
    plt.close(fig)


def test_main_writes_metrics_tables_and_pdfs_with_fake_runs(
    module, monkeypatch, tmp_path
):
    discrete_runs = [
        _fake_discrete_run(module, key, label, color)
        for key, label, color in module.DISCRETE_SPECS
    ]
    continuous_runs = [
        _fake_continuous_run(module, key, label, disc_label, color)
        for key, label, disc_label, color in module.CONTINUOUS_SPECS
    ]
    discrete_iter = iter(discrete_runs)
    continuous_iter = iter(continuous_runs)
    monkeypatch.setattr(
        module,
        "run_discrete_law",
        lambda key, **kwargs: next(discrete_iter),
    )
    monkeypatch.setattr(
        module,
        "run_continuous_law",
        lambda key, **kwargs: next(continuous_iter),
    )

    out_dir = tmp_path / "e1"
    result = module.main(["--output-dir", str(out_dir)])

    metrics_path = out_dir / "metrics.csv"
    assert metrics_path.exists()
    rows = list(
        csv.DictReader(
            metrics_path.read_text(encoding="utf-8").splitlines()
        )
    )
    assert list(rows[0].keys()) == module.METRICS_COLUMNS
    assert len(rows) == 6
    assert [row["law"] for row in rows] == [
        "iccm",
        "iqlaw",
        "impilgen",
        "ccm",
        "qlaw",
        "ilgen",
    ]
    assert [row["family"] for row in rows] == [
        "discrete",
        "discrete",
        "discrete",
        "continuous",
        "continuous",
        "continuous",
    ]
    assert rows[0]["converged"] == "true"
    assert rows[0]["n_impulses"] == "3"
    assert float(rows[0]["total_dv_ms"]) == pytest.approx(30.0)
    assert rows[3]["status"] == "converged"
    assert float(rows[3]["max_accel_ms2"]) == pytest.approx(0.001)
    assert float(rows[3]["n_steps"]) == pytest.approx(123.0)

    for key in ("iccm", "iqlaw", "impilgen"):
        table_path = out_dir / f"{key}_table.tex"
        assert table_path.exists()
        text = table_path.read_text(encoding="utf-8")
        assert r"column{4}={cmd=\num}" not in text
        assert r"\num{" in text
        assert r"Impulse" in text

    for filename in ("base_cases.pdf", "base_cases_cont.pdf"):
        pdf_path = out_dir / filename
        assert pdf_path.exists()
        payload = pdf_path.read_bytes()
        assert payload.startswith(b"%PDF-")
        assert len(payload) > 1000
    assert result["metrics"] == metrics_path
    assert len(result["tables"]) == 3


def test_run_discrete_law_wrapper_and_source_checks(module, monkeypatch):
    seq = _fake_sequence((600.0, 1800.0, 3600.0))
    clf = np.array([0.3, 0.01, 0.001, 3.0e-7])
    monkeypatch.setattr(
        module,
        "propagate_discrete_guidance",
        lambda *args, **kwargs: (seq, clf),
    )
    run = module.run_discrete_law(
        "iqlaw", gamma=100.0, conv_tol=1e-6, max_steps=50, n_samples=20
    )
    assert run.key == "iqlaw"
    assert run.label == "IQ-law"
    assert run.color == "tab:orange"
    assert run.n_impulses == 3
    assert run.total_dv_ms == pytest.approx(30.0)
    assert run.total_tof_s == pytest.approx(3600.0)
    assert run.times_h[-1] == pytest.approx(1.0)
    np.testing.assert_allclose(
        run.clf_times_h, [0.0, 1.0 / 6.0, 0.5, 1.0]
    )
    for key in ("a", "e", "i", "raan", "argp"):
        assert run.elements[key].shape == run.times_h.shape

    source = SCRIPT_PATH.read_text(encoding="utf-8")
    assert 'matplotlib.use("Agg")' in source
    assert "plt.show" not in source
    assert "set_title" not in source
    assert "suptitle" not in source
    assert "tab:blue" in source
    assert "tab:orange" in source
    assert "tab:green" in source
