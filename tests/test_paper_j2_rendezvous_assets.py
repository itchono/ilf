"""Tests for the J2 rendezvous (E7) compact table and phase assets."""

import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from matplotlib import pyplot as plt

SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "paper_j2_rendezvous_assets.py"
)

_TERMINAL_VALUES = {
    ("paper", "traditional", "baseline"): (468.571011128, 2672.60642283, 34.8632995263),
    ("paper", "traditional", "aim"): (556.36915263, 2685.61003984, 120.873191112),
    ("paper", "hybrid", "baseline"): (499.852624187, 2572.21824144, 61.32530286),
    ("paper", "hybrid", "aim"): (587.668379591, 2584.24873366, 147.983340141),
    ("strong50", "traditional", "baseline"): (91.2224623713, 2879.07294126, 57.0907052117),
    ("strong50", "traditional", "aim"): (117.897250475, 2887.12861963, 8.93162268565),
    ("strong50", "hybrid", "baseline"): (191.173242138, 2741.09375803, 150.286668626),
    ("strong50", "hybrid", "aim"): (181.29066824, 2750.24197687, 107.237527176),
    ("high70", "traditional", "baseline"): (49.4350277654, 2126.08622209, 235.313290674),
    ("high70", "traditional", "aim"): (102.590660535, 2158.55995928, 183.377000995),
    ("high70", "hybrid", "baseline"): (40.8411598917, 2109.80359806, 242.104885942),
    ("high70", "hybrid", "aim"): (93.8635447427, 2144.8586925, 190.334978734),
}


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "paper_j2_rendezvous_assets_script", SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def module():
    return _load_script()


def _synthetic_rows(module):
    rows = []
    for key, (sep, dv, pred) in _TERMINAL_VALUES.items():
        case_name, mode, strategy = key
        row = {column: "" for column in module.COMPACT_COLUMNS}
        row.update(
            {
                "case": case_name,
                "mode": mode,
                "strategy": strategy,
                "iqlaw_impulses": 6,
                "total_impulses": 7,
                "stage_dv_ms": 1860.0,
                "stage_tof_h": 4.5,
                "total_dv_ms": dv,
                "total_tof_h": 9.4,
                "terminal_separation_km": sep,
                "final_phase_rad": -0.07,
                "final_phase_deg": -4.0,
                "final_velocity_error_ms": 520.0,
                "target_prediction_error_km": pred,
                "chaser_j2_deviation_km": 440.0,
                "lambert_revs": 2,
                "lambert_is_low_path": "false",
                "status": "ok",
            }
        )
        rows.append(row)
    direct = {column: "" for column in module.COMPACT_COLUMNS}
    direct.update(
        {
            "case": "paper",
            "mode": "direct",
            "strategy": "none",
            "iqlaw_impulses": 26,
            "total_impulses": 26,
            "stage_dv_ms": 2068.84428034,
            "stage_tof_h": 20.8294565806,
            "total_dv_ms": 2068.84428034,
            "total_tof_h": 20.8294565806,
            "terminal_separation_km": 55.9312432512,
            "final_phase_rad": 0.00804262629277,
            "final_phase_deg": 0.460808542777,
            "final_velocity_error_ms": 60.3769860181,
            "direct_clf_converged": "true",
            "direct_phase_converged": "true",
            "direct_physical_converged": "false",
            "status": "converged",
        }
    )
    rows.append(direct)
    return rows


def _write_rows(module, path: Path, rows) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=module.COMPACT_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def _fake_history(module):
    n = 21
    times_s = np.linspace(0.0, 33900.0, n)
    phase_deg = np.linspace(142.0, -4.08, n)
    separation_km = np.geomspace(12755.0, 499.83, n)
    chaser_states = np.zeros((n, 6), dtype=float)
    target_states = np.zeros((n, 6), dtype=float)
    return module.PhaseHistory(
        case_name="paper",
        mode="hybrid",
        times_s=times_s,
        phase_rad=np.radians(phase_deg),
        phase_deg=phase_deg,
        separation_km=separation_km,
        chaser_states_si=chaser_states,
        target_states_si=target_states,
        impulse_times_s=np.array([1835.0, 4568.0, 16394.0, 33900.0]),
        impulse_vals_ms=np.tile([10.0, 0.0, 0.0], (4, 1)),
        stage_impulse_times_s=np.array([1835.0, 4568.0, 16394.0]),
        stage_impulse_vals_ms=np.tile([10.0, 0.0, 0.0], (3, 1)),
        terminal_epoch_s=16394.0,
        arrival_epoch_s=33900.0,
        lambert_dv1_ms=np.array([1.0, 2.0, 3.0]),
        lambert_dv2_ms=np.array([4.0, 5.0, 6.0]),
        lambert_tof_s=17506.0,
        metrics={
            "case": "paper",
            "mode": "hybrid",
            "n_impulses": 4,
            "n_iqlaw": 3,
            "total_dv_ms": 2572.22,
            "total_tof_s": 33900.0,
            "total_tof_h": 33900.0 / 3600.0,
            "final_separation_km": 499.83,
            "final_phase_rad": -0.0712,
            "final_phase_deg": -4.08,
            "final_velocity_error_ms": 521.75,
        },
    )


def test_cli_defaults_and_validation(module):
    args = module.parse_args([])
    assert args.metrics_csv == Path(
        "results/j2_rendezvous/current/j2_rendezvous_metrics.csv"
    )
    assert args.output_dir == Path("results/paper_assets/j2")
    assert args.case == "paper"
    assert args.mode == "hybrid"
    assert args.n_rev == 3
    assert args.phasing_k == pytest.approx(0.005)
    assert args.gamma == pytest.approx(100.0)
    assert args.max_steps == 50
    assert args.conv_tol == pytest.approx(1e-6)
    assert args.j2_rtol == pytest.approx(1e-8)
    assert args.j2_atol == pytest.approx(1e-8)
    assert args.j2_max_steps == 4096
    assert args.j2_solver == "Tsit5"
    assert args.trajectory_samples == 500
    assert args.skip_phase is False

    for bad in (
        ["--n-rev", "0"],
        ["--phasing-k", "-1"],
        ["--gamma", "0"],
        ["--max-steps", "0"],
        ["--conv-tol", "0"],
        ["--j2-rtol", "0"],
        ["--j2-atol", "0"],
        ["--j2-max-steps", "0"],
        ["--trajectory-samples", "1"],
    ):
        with pytest.raises(SystemExit):
            module.parse_args(bad)


def test_load_compact_csv_and_table_generation(module, tmp_path):
    rows = _synthetic_rows(module)
    csv_path = _write_rows(
        module, tmp_path / "metrics.csv", rows
    )
    loaded = module.load_metrics(csv_path)
    assert len(loaded) == 13

    compact_path = module.write_compact_csv(
        loaded, tmp_path / "compact.csv"
    )
    with compact_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == module.COMPACT_COLUMNS
        compact_rows = list(reader)
    assert len(compact_rows) == 13
    direct_rows = [row for row in compact_rows if row["mode"] == "direct"]
    assert len(direct_rows) == 1
    assert direct_rows[0]["strategy"] == "none"
    assert direct_rows[0]["direct_clf_converged"] == "true"
    assert direct_rows[0]["direct_physical_converged"] == "false"
    assert float(direct_rows[0]["terminal_separation_km"]) == pytest.approx(
        55.9312432512
    )

    table = module.build_compact_table(loaded)
    assert r"\begin{tblr}" in table
    assert r"\end{tblr}" in table
    assert r"\scriptsize" in table
    assert r"\SetCell[c=3]{c} Separation (km)" in table
    assert r"\SetCell[c=3]{c} Total $\Delta v$ (m/s)" in table
    assert r"\SetCell[c=3]{c} Pred.\ err.\ (km)" in table
    assert r"\toprule" in table and r"\bottomrule" in table
    assert "direct" not in table
    for expected in (
        (
            "paper & traditional & 468.57 & 556.37 & +87.80 & "
            "2672.61 & 2685.61 & +13.00 & 34.86 & 120.87 & +86.01"
        ),
        "paper & hybrid & 499.85 & 587.67 & +87.82",
        (
            "strong50 & hybrid & 191.17 & 181.29 & -9.88 & "
            "2741.09 & 2750.24 & +9.15 & 150.29 & 107.24 & -43.05"
        ),
        "high70 & hybrid & 40.84 & 93.86 & +53.02",
    ):
        assert expected in table
    data_start = table.index(r"\midrule") + len(r"\midrule")
    data_end = table.index(r"\bottomrule")
    data_lines = [
        line for line in table[data_start:data_end].splitlines() if line.strip()
    ]
    assert len(data_lines) == 6
    assert all(line.count("&") == 10 for line in data_lines)

    missing_row_rows = [
        row
        for row in loaded
        if not (
            row["case"] == "high70"
            and row["mode"] == "hybrid"
            and row["strategy"] == "aim"
        )
    ]
    with pytest.raises(ValueError, match="Missing terminal row"):
        module.build_compact_table(missing_row_rows)

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("case,mode\npaper,hybrid\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing columns"):
        module.load_metrics(bad_csv)


def test_phase_figure_and_history_writers(module, tmp_path):
    history = _fake_history(module)
    fig = module.build_j2_rendezvous_phase_figure(history)
    assert len(fig.axes) == 2
    assert all(ax.get_title() == "" for ax in fig.axes)
    assert fig.axes[0].get_ylabel() == r"$\Delta L$ (deg)"
    assert fig.axes[1].get_ylabel() == "Separation (km)"
    assert fig.axes[1].get_yscale() == "log"
    for ax in fig.axes:
        assert ax.get_xlabel() == "Time (h)"
        colors = {line.get_color() for line in ax.lines}
        assert "tab:blue" in colors or "tab:orange" in colors
        assert "tab:red" in colors
        assert "tab:green" in colors
        red = [
            line
            for line in ax.lines
            if line.get_color() == "tab:red"
            and line.get_linestyle() == "--"
        ]
        green = [
            line
            for line in ax.lines
            if line.get_color() == "tab:green"
            and line.get_linestyle() == ":"
        ]
        assert len(red) == 1
        assert len(green) == 1
    assert len(fig.legends) == 1
    labels = [text.get_text() for text in fig.legends[0].get_texts()]
    assert labels == [
        "Phase difference",
        "Separation",
        "Terminal epoch (dv1)",
        "Arrival (dv2)",
    ]
    plt.close(fig)

    pdf_path = tmp_path / "j2_rendezvous_phase.pdf"
    out = module.build_j2_rendezvous_phase_figure(
        history, save_path=pdf_path
    )
    plt.close(out)
    payload = pdf_path.read_bytes()
    assert payload.startswith(b"%PDF-")
    assert len(payload) > 1000

    history_csv = module.write_phase_history_csv(
        history, tmp_path / "history.csv"
    )
    with history_csv.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == module.PHASE_HISTORY_COLUMNS
        rows = list(reader)
    assert len(rows) == 21
    assert float(rows[-1]["separation_km"]) == pytest.approx(499.83)
    assert float(rows[0]["time_h"]) == pytest.approx(0.0)

    npz_path = module.write_phase_trajectory_npz(
        history, tmp_path / "trajectory.npz"
    )
    data = np.load(npz_path)
    assert data["time_s"].shape == (21,)
    np.testing.assert_allclose(data["phase_deg"], history.phase_deg)
    assert data["chaser_states_si"].shape == (21, 6)
    assert data["target_states_si"].shape == (21, 6)
    assert data["impulse_times_s"].shape == (4,)
    assert data["impulse_vals_ms"].shape == (4, 3)
    assert float(data["terminal_epoch_s"]) == pytest.approx(16394.0)
    assert float(data["arrival_epoch_s"]) == pytest.approx(33900.0)
    assert float(data["metric_total_dv_ms"]) == pytest.approx(2572.22)


def test_main_table_only_and_phase_with_monkeypatch(
    module, monkeypatch, tmp_path
):
    rows = _synthetic_rows(module)
    metrics_csv = _write_rows(
        module, tmp_path / "metrics.csv", rows
    )

    out_table = tmp_path / "table_only"
    table_result = module.main(
        [
            "--metrics-csv",
            str(metrics_csv),
            "--output-dir",
            str(out_table),
            "--skip-phase",
        ]
    )
    assert table_result["table_tex"].exists()
    assert table_result["compact_csv"].exists()
    assert table_result["phase_pdf"] is None
    assert not (out_table / "j2_rendezvous_phase.pdf").exists()

    history = _fake_history(module)

    def _fake_run_phase_case(case_name, mode, args):
        assert case_name == "paper"
        assert mode == "hybrid"
        return history

    monkeypatch.setattr(module, "run_phase_case", _fake_run_phase_case)
    out = tmp_path / "with_phase"
    result = module.main(
        [
            "--metrics-csv",
            str(metrics_csv),
            "--output-dir",
            str(out),
        ]
    )
    assert result["table_tex"].exists()
    assert result["compact_csv"].exists()
    assert result["phase_pdf"].exists()
    assert result["phase_history_csv"].exists()
    assert result["phase_trajectory_npz"].exists()
    assert result["phase_pdf"].read_bytes().startswith(b"%PDF-")
    assert result["phase_history_csv"].read_text(
        encoding="utf-8"
    ).count("\n") == 22


def test_missing_input_metrics_csv_exits(module, tmp_path):
    with pytest.raises(SystemExit) as exc_info:
        module.main(
            [
                "--metrics-csv",
                str(tmp_path / "missing.csv"),
                "--output-dir",
                str(tmp_path / "out"),
                "--skip-phase",
            ]
        )
    assert exc_info.value.code == 2


def test_script_source_headless_and_explicit_colors():
    source = SCRIPT_PATH.read_text(encoding="utf-8")
    assert 'matplotlib.use("Agg")' in source
    assert "plt.show" not in source
    assert "set_title" not in source
    assert "suptitle" not in source
    assert "tab:blue" in source
    assert "tab:orange" in source
    assert "tab:red" in source
    assert "tab:green" in source
    assert r"\SetCell" in source
    assert "sample_j2_trajectory" in source
    assert "apply_lambert_terminal" in source
