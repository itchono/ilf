"""Tests for the merged two-body rendezvous paper assets."""

import csv
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
from matplotlib import pyplot as plt

from ilf.sequence import ImpulseSequence
from ilf.trajectory import Trajectory

SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "paper_rendezvous_assets.py"
)


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "paper_rendezvous_assets_script", SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def module():
    return _load_script()


def _fake_series(module, spec, *, scale=1.0):
    n = 4
    times_h = np.linspace(0.0, 2.0, n)
    phase_deg = scale * np.array([120.0, 60.0, 10.0, 0.0])
    separation_km = scale * np.geomspace(1000.0, 1e-4, n)
    offset_km = np.linspace(50.0, 0.0, n)
    step_times = np.linspace(0.0, 2.0, n)
    impulse_vals = np.tile(np.array([10.0, 0.0, 0.0]), (2, 1))
    return module.RendezvousSeries(
        spec=spec,
        times_h=times_h,
        phase_deg=phase_deg,
        separation_km=separation_km,
        aug_offset_km=offset_km * 0.5,
        aug_step_times_h=step_times,
        aug_step_values_km=offset_km,
        impulse_times_h=np.array([1.0, 2.0]),
        impulse_vals_ms=impulse_vals,
        metrics={
            "mode": spec.mode,
            "k": spec.phasing_k,
            "impulses": 2,
            "n_iqlaw": 1,
            "total_dv_ms": 20.0,
            "tof_h": 2.0,
            "final_sep_m": 10.0 * spec.phasing_k,
            "final_sep_km": 0.01 * spec.phasing_k,
            "final_phase_rad": 0.01,
            "final_phase_deg": 0.5729578,
            "final_vel_err_ms": 1.5,
            "note": spec.note,
        },
    )


def test_cli_defaults_and_validation(module):
    args = module.parse_args([])
    assert args.output_dir == Path("results/paper_assets/rendezvous")
    assert args.gamma == pytest.approx(100.0)
    assert args.max_steps == 50
    assert args.conv_tol == pytest.approx(1e-6)
    assert args.n_rev == 3
    assert args.n_samples == 500

    custom = module.parse_args(
        [
            "--gamma",
            "50",
            "--max-steps",
            "7",
            "--conv-tol",
            "1e-5",
            "--n-rev",
            "2",
            "--n-samples",
            "33",
        ]
    )
    assert custom.gamma == pytest.approx(50.0)
    assert custom.max_steps == 7
    assert custom.conv_tol == pytest.approx(1e-5)
    assert custom.n_rev == 2
    assert custom.n_samples == 33

    for bad in (
        ["--gamma", "0"],
        ["--gamma", "nan"],
        ["--max-steps", "0"],
        ["--conv-tol", "0"],
        ["--n-rev", "0"],
        ["--n-samples", "1"],
    ):
        with pytest.raises(SystemExit):
            module.parse_args(bad)


def test_series_specs_figure_colors_no_titles_excludes_guardrail(
    module, tmp_path
):
    specs = module.SERIES_SPECS
    by_series = {spec.series: spec for spec in specs}
    assert by_series["hybrid"].color == "tab:blue"
    assert by_series["traditional"].color == "tab:orange"
    assert by_series["direct_k0p05"].color == "tab:green"
    assert by_series["hybrid"].in_figure is True
    assert by_series["traditional"].in_figure is True
    assert by_series["direct_k0p05"].in_figure is True
    assert by_series["direct_k0p005"].in_figure is False
    assert by_series["direct_k0p05"].phasing_k == pytest.approx(0.05)
    assert by_series["direct_k0p005"].phasing_k == pytest.approx(0.005)

    series = [
        _fake_series(module, spec, scale=1.0 + index * 0.1)
        for index, spec in enumerate(specs)
    ]
    fig = module.build_rendezvous_phase_figure(series)
    assert len(fig.axes) == 3
    assert all(ax.get_title() == "" for ax in fig.axes)
    assert fig.axes[1].get_yscale() == "log"
    assert fig.axes[0].get_ylabel() == r"$\Delta L$ (deg)"
    assert fig.axes[1].get_ylabel() == "Separation (km)"
    assert fig.axes[2].get_ylabel() == r"$a_t^* - a_t$ (km)"
    for ax in fig.axes:
        assert ax.get_xlabel() == "Time (h)"
        colors = {line.get_color() for line in ax.lines}
        assert {"tab:blue", "tab:orange", "tab:green"} <= colors
        assert "tab:red" not in colors

    assert len(fig.legends) == 1
    labels = [text.get_text() for text in fig.legends[0].get_texts()]
    assert labels == [
        "Hybrid (k=0.005)",
        "Traditional",
        "Direct (k=0.05)",
    ]
    plt.close(fig)

    pdf_path = tmp_path / "rendezvous_phase.pdf"
    out = module.build_rendezvous_phase_figure(
        series, save_path=pdf_path
    )
    plt.close(out)
    payload = pdf_path.read_bytes()
    assert payload.startswith(b"%PDF-")
    assert len(payload) > 1000


def test_extract_series_histories_and_terminal_offset_drop(module):
    a = 7000e3
    times_s = np.array([0.0, 1800.0, 3600.0, 5400.0, 7200.0])
    ch_states = np.tile([a, 0.0, 0.0, 0.0, 0.0, 0.0], (5, 1))
    tg_states = np.tile([a, 0.0, 0.0, 0.0, 0.0, 0.0], (5, 1))
    ch_states[:, 5] = np.linspace(0.2, 0.3, 5)
    tg_states[:, 5] = np.linspace(0.1, 0.2, 5)
    ch_traj = Trajectory(
        times=times_s, states=ch_states, state_type="mee"
    )
    tg_traj = Trajectory(
        times=times_s, states=tg_states, state_type="mee"
    )
    r0 = np.array([a, 0.0, 0.0])
    v0 = np.array([0.0, np.sqrt(3.986004418e14 / a), 0.0])
    sequence = ImpulseSequence(
        r0=jnp.asarray(r0),
        v0=jnp.asarray(v0),
        impulse_times=jnp.asarray([1800.0, 7200.0]),
        impulse_vals=jnp.asarray([[10.0, 0.0, 0.0], [5.0, 0.0, 0.0]]),
        mu=3.986004418e14,
    )
    result = SimpleNamespace(
        trajectory=ch_traj,
        target_trajectory=tg_traj,
        sequence=sequence,
        extras={
            "augmented_target_sma": np.array([7000e3 + 100e3]),
            "actual_target_sma": np.array([7000e3]),
            "steps_executed": 1,
        },
        metadata={"n_iqlaw": 1},
        final_separation_m=12.5,
        final_phase_diff_rad=0.25,
        final_velocity_error=3.5,
        metrics=SimpleNamespace(
            n_impulses=2, total_dv=15.0, total_tof=7200.0
        ),
    )
    spec = module.SERIES_SPECS[0]
    series = module.extract_series(spec, result)

    assert series.times_h.shape == (5,)
    assert series.phase_deg.shape == (5,)
    assert series.separation_km.shape == (5,)
    np.testing.assert_allclose(series.phase_deg, np.degrees(0.1))
    assert series.aug_step_times_h[0] == pytest.approx(0.0)
    assert series.aug_step_times_h[1] == pytest.approx(0.5)
    assert series.aug_step_times_h[-1] == pytest.approx(2.0)
    np.testing.assert_allclose(
        series.aug_step_values_km, [100.0, 0.0, 0.0]
    )
    assert series.aug_offset_km[0] == pytest.approx(100.0)
    assert series.aug_offset_km[1] == pytest.approx(100.0)
    assert np.all(series.aug_offset_km[2:] == 0.0)
    assert series.metrics["impulses"] == 2
    assert series.metrics["n_iqlaw"] == 1
    assert series.metrics["total_dv_ms"] == pytest.approx(15.0)
    assert series.metrics["final_sep_m"] == pytest.approx(12.5)
    assert series.metrics["final_sep_km"] == pytest.approx(0.0125)
    assert series.metrics["final_phase_deg"] == pytest.approx(
        np.degrees(0.25)
    )
    assert series.metrics["final_vel_err_ms"] == pytest.approx(3.5)
    assert series.metrics["note"] == spec.note


def test_run_series_forwards_config(module, monkeypatch):
    captured = {}

    def _fake_run(config):
        captured["config"] = config
        return SimpleNamespace(marker="result")

    def _fake_extract(spec, result):
        assert result.marker == "result"
        return _fake_series(module, spec)

    monkeypatch.setattr(module, "run_rendezvous", _fake_run)
    monkeypatch.setattr(module, "extract_series", _fake_extract)
    args = module.parse_args(
        [
            "--gamma",
            "55",
            "--max-steps",
            "7",
            "--conv-tol",
            "1e-5",
            "--n-rev",
            "2",
            "--n-samples",
            "33",
        ]
    )
    spec = module.SERIES_SPECS[2]
    series = module.run_series(spec, args)
    config = captured["config"]
    assert config.mode == "direct"
    assert config.phasing_k == pytest.approx(0.05)
    assert config.gamma == pytest.approx(55.0)
    assert config.max_steps == 7
    assert config.conv_tol == pytest.approx(1e-5)
    assert config.n_revs == 2
    assert config.trajectory_samples == 33
    assert series.spec.series == "direct_k0p05"


def test_writers_and_main_with_fake_runs(module, monkeypatch, tmp_path):
    series = [
        _fake_series(module, spec, scale=1.0 + index * 0.2)
        for index, spec in enumerate(module.SERIES_SPECS)
    ]
    metrics_path = module.write_metrics_csv(
        series, tmp_path / "metrics.csv"
    )
    with metrics_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == module.METRICS_COLUMNS
        rows = list(reader)
    assert len(rows) == 4
    assert [row["mode"] for row in rows] == [
        "hybrid",
        "traditional",
        "direct",
        "direct",
    ]
    assert float(rows[0]["k"]) == pytest.approx(0.005)
    assert rows[3]["note"].startswith("Guardrail")

    hist_csv = module.write_histories_csv(
        series, tmp_path / "histories.csv"
    )
    with hist_csv.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == module.HISTORY_COLUMNS
        hist_rows = list(reader)
    assert len(hist_rows) == 4 * 4
    assert {row["in_figure"] for row in hist_rows} == {"true", "false"}

    hist_npz = module.write_histories_npz(
        series, tmp_path / "histories.npz"
    )
    data = np.load(hist_npz)
    assert list(data["series_names"]) == [
        "hybrid",
        "traditional",
        "direct_k0p05",
        "direct_k0p005",
    ]
    assert list(data["figure_series"]) == [
        "hybrid",
        "traditional",
        "direct_k0p05",
    ]
    assert data["hybrid_phase_deg"].shape == (4,)
    assert data["direct_k0p05_impulse_vals_ms"].shape == (2, 3)

    sequence = iter(series)

    def _fake_run_series(spec, args):
        item = next(sequence)
        assert item.spec is spec
        return item

    monkeypatch.setattr(module, "run_series", _fake_run_series)
    out_dir = tmp_path / "out"
    result = module.main(["--output-dir", str(out_dir)])
    assert result["phase_pdf"] == out_dir / "rendezvous_phase.pdf"
    assert result["metrics_csv"].exists()
    assert result["histories_csv"].exists()
    assert result["histories_npz"].exists()
    assert result["phase_pdf"].read_bytes().startswith(b"%PDF-")
    assert result["metrics_csv"].read_text(encoding="utf-8").count("\n") == 5


def test_script_source_headless_and_explicit_colors():
    source = SCRIPT_PATH.read_text(encoding="utf-8")
    assert 'matplotlib.use("Agg")' in source
    assert "plt.show" not in source
    assert "set_title" not in source
    assert "suptitle" not in source
    assert "tab:blue" in source
    assert "tab:orange" in source
    assert "tab:green" in source
    assert "tab:red" in source
