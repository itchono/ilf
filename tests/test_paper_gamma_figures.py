"""Tests for the E3 gamma-tradeoff paper figures and script."""

import csv
import importlib.util
import math
from pathlib import Path

import colorcet
import numpy as np
import pytest
from matplotlib import pyplot as plt

from ilf.plotting import robust_limits
from ilf.studies import gamma_sweep as gs
from ilf.studies import mc

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "paper_gamma_figures.py"
MODULE_PATH = ROOT / "src" / "ilf" / "studies" / "gamma_sweep.py"


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "paper_gamma_figures_script", SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def script_module():
    return _load_script()


def _summary_row(
    law: str,
    gamma: float,
    *,
    tof_med: float = 10.0,
    tof_iqr: float = 1.0,
    dv_med: float = 2000.0,
    dv_iqr: float = 100.0,
):
    return {
        "law": law,
        "gamma": gamma,
        "conv_total_tof_median_h": tof_med,
        "conv_total_tof_q25_h": tof_med - tof_iqr,
        "conv_total_tof_q75_h": tof_med + tof_iqr,
        "conv_total_dv_median_ms": dv_med,
        "conv_total_dv_q25_ms": dv_med - dv_iqr,
        "conv_total_dv_q75_ms": dv_med + dv_iqr,
    }


def _wide_row(
    case_id: int,
    gamma: float,
    *,
    status: str = "converged",
    total_tof: float = 7200.0,
    total_dv: float = 1500.0,
):
    row = {column: 0.0 for column in mc.WIDE_CSV_COLUMNS}
    row.update(
        {
            "ch_a": 7100e3,
            "ch_e": 0.01,
            "ch_i": 0.8,
            "ch_raan": 0.5,
            "ch_argp": 1.0,
            "ch_nu": 2.0,
            "tg_a": 7050e3,
            "tg_e": 0.012,
            "tg_i": 0.78,
            "tg_raan": 0.52,
            "tg_argp": 1.01,
            "tg_nu": 2.2,
            "total_dv": total_dv,
            "total_tof": total_tof,
            "num_steps": 8,
            "initial_lyapunov_value": 0.5,
            "converged": 1 if status == "converged" else 0,
            "final_clf": 1e-7 if status == "converged" else 1e-3,
            "case_id": case_id,
            "law": "iqlaw",
            "gamma": gamma,
            "status": status,
            "failure_reason": "" if status == "converged" else "max_steps",
            "max_impulse_dv": 100.0,
            "final_rp": 6900e3,
        }
    )
    return row


def _write_wide(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=mc.WIDE_CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def test_paper_labels_colors_and_load_summary_csv(tmp_path):
    assert gs.PAPER_LAW_ORDER == ("iccm", "iqlaw", "impilgen")
    assert gs.PAPER_LAW_LABELS == {
        "iccm": "IMCCM",
        "iqlaw": "IQ-law",
        "impilgen": "IM-Ilgen",
    }
    assert gs.PAPER_LAW_COLORS == {
        "iccm": "tab:blue",
        "iqlaw": "tab:orange",
        "impilgen": "tab:green",
    }

    rows = [
        _summary_row("IQLaw", 50.0),
        _summary_row("iccm", 5.0),
    ]
    path = gs.write_summary_csv(rows, tmp_path / "summary.csv")
    loaded = gs.load_summary_csv(path)
    assert len(loaded) == 2
    by_law = {row["law"]: row for row in loaded}
    assert set(by_law) == {"iqlaw", "iccm"}
    assert by_law["iqlaw"]["gamma"] == pytest.approx(50.0)
    assert by_law["iqlaw"]["conv_total_dv_median_ms"] == pytest.approx(2000.0)
    assert by_law["iqlaw"]["conv_total_tof_q25_h"] == pytest.approx(9.0)
    # Missing optional columns are read as NaN.
    assert math.isnan(by_law["iqlaw"]["conv_num_steps_median"])

    missing = tmp_path / "missing.csv"
    missing.write_text("law,gamma\niccm,5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing columns"):
        gs.load_summary_csv(missing)
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        gs.load_summary_csv(empty)


def test_build_gamma_tradeoff_figure_explicit_colors_legend_and_log_axis():
    rows = []
    for law, offset in (("iccm", 0.0), ("iqlaw", 5.0), ("impilgen", 10.0)):
        for gamma in (5.0, 50.0, 200.0):
            rows.append(
                _summary_row(
                    law,
                    gamma,
                    tof_med=10.0 + offset + 0.1 * gamma,
                    dv_med=2000.0 - offset - 0.5 * gamma,
                )
            )
    fig = gs.build_gamma_tradeoff_figure(rows)
    assert len(fig.axes) == 2
    assert all(ax.get_title() == "" for ax in fig.axes)

    expected_colors = ["tab:blue", "tab:orange", "tab:green"]
    for ax in fig.axes:
        assert ax.get_xscale() == "log"
        assert ax.get_yscale() == "linear"
        assert len(ax.lines) == 3
        assert [line.get_color() for line in ax.lines] == expected_colors
        assert len(ax.collections) == 3
        facecolors = {
            tuple(collection.get_facecolor()[0])
            for collection in ax.collections
        }
        assert len(facecolors) == 3
    assert fig.axes[0].get_ylabel() == "Total ToF (h)"
    assert fig.axes[1].get_ylabel() == r"Total $\Delta v$ (m/s)"
    assert fig.axes[0].get_legend() is not None
    assert fig.axes[1].get_legend() is None
    labels = [
        text.get_text() for text in fig.axes[0].get_legend().get_texts()
    ]
    assert labels == ["IMCCM", "IQ-law", "IM-Ilgen"]
    assert fig.legends == []
    plt.close(fig)

    empty = gs.build_gamma_tradeoff_figure([])
    assert len(empty.axes) == 2
    assert empty.axes[0].get_legend() is None
    assert any("No converged runs" in text.get_text() for text in empty.axes[0].texts)
    plt.close(empty)


def test_build_gamma_iqlaw_scatter_colorcet_bounds_and_annotation():
    rng = np.random.default_rng(42)
    n = 1200
    gammas = rng.choice(np.geomspace(5.0, 2000.0, 15), size=n)
    tof_h = np.exp(rng.normal(2.5, 0.7, n))
    dv_ms = np.exp(rng.normal(7.8, 0.5, n))
    tof_h[0] = 1e7
    dv_ms[1] = 1e7
    tof_h[2] = 1e-4

    fig = gs.build_gamma_iqlaw_scatter_figure(
        gammas, tof_h, dv_ms, percentiles=(0.5, 99.5)
    )
    assert len(fig.axes) == 2  # scatter axis + colorbar axis
    ax = fig.axes[0]
    cbar_ax = fig.axes[1]
    assert ax.get_title() == ""
    assert ax.get_xscale() == "log"
    assert ax.get_yscale() == "log"
    assert ax.get_xlabel() == "Total ToF (h)"
    assert ax.get_ylabel() == r"Total $\Delta v$ (m/s)"
    assert "log" in cbar_ax.get_ylabel()
    assert "gamma" in cbar_ax.get_ylabel()

    scatter_collections = [
        collection
        for collection in ax.collections
        if hasattr(collection, "get_cmap")
        and collection.get_cmap() is not None
    ]
    assert len(scatter_collections) == 1
    collection = scatter_collections[0]
    assert collection.get_cmap().name == colorcet.cm["rainbow"].name

    x_limits = robust_limits(
        tof_h, lower_pct=0.5, upper_pct=99.5, log=True
    )
    y_limits = robust_limits(
        dv_ms, lower_pct=0.5, upper_pct=99.5, log=True
    )
    assert ax.get_xlim() == pytest.approx(
        (x_limits.lower, x_limits.upper)
    )
    assert ax.get_ylim() == pytest.approx(
        (y_limits.lower, y_limits.upper)
    )
    offsets = collection.get_offsets()
    assert offsets.shape[0] < n  # outliers clipped from display
    notes = "\n".join(text.get_text() for text in ax.texts)
    assert "p0.5-p99.5" in notes
    assert "clipped" in notes
    assert "shown" in notes
    assert "x x" not in notes
    assert "y y" not in notes
    assert f"/{n}" in notes
    plt.close(fig)

    empty = gs.build_gamma_iqlaw_scatter_figure([], [], [])
    assert len(empty.axes) == 1
    assert any(
        "No converged runs" in text.get_text()
        for text in empty.axes[0].texts
    )
    plt.close(empty)

    with pytest.raises(ValueError, match="matching shapes"):
        gs.build_gamma_iqlaw_scatter_figure([1.0, 2.0], [1.0], [1.0])


def test_script_cli_and_main_outputs(script_module, tmp_path):
    defaults = script_module.parse_args([])
    assert defaults.input_dir == Path("results/mc_gamma")
    assert defaults.output_dir == Path("results/paper_assets/e3")
    assert defaults.plot_percentiles == (0.5, 99.5)
    custom = script_module.parse_args(
        [
            "--input-dir",
            "/tmp/in",
            "--output-dir",
            "/tmp/out",
            "--plot-percentiles",
            "1,99",
        ]
    )
    assert custom.input_dir == Path("/tmp/in")
    assert custom.output_dir == Path("/tmp/out")
    assert custom.plot_percentiles == (1.0, 99.0)
    with pytest.raises(SystemExit):
        script_module.parse_args(["--plot-percentiles", "99,1"])

    input_dir = tmp_path / "in"
    summary_rows = [
        _summary_row(law, gamma)
        for law in ("iccm", "iqlaw", "impilgen")
        for gamma in (5.0, 50.0, 200.0)
    ]
    gs.write_summary_csv(summary_rows, input_dir / "summary.csv")
    wide_rows = [
        _wide_row(1, 5.0, total_tof=2.0 * 3600.0, total_dv=300.0),
        _wide_row(2, 50.0, total_tof=5.0 * 3600.0, total_dv=400.0),
        _wide_row(3, 200.0, total_tof=8.0 * 3600.0, total_dv=500.0),
        _wide_row(4, 200.0, total_tof=9.0 * 3600.0, total_dv=600.0),
        _wide_row(5, 200.0, status="max_steps"),
        _wide_row(6, 200.0, total_tof=math.nan, total_dv=math.nan),
    ]
    _write_wide(input_dir / "gamma_iqlaw.csv", wide_rows)

    output_dir = tmp_path / "out"
    result = script_module.main(
        ["--input-dir", str(input_dir), "--output-dir", str(output_dir)]
    )
    assert result["n_summary_rows"] == 9
    assert result["n_iqlaw_converged"] == 4
    for key in ("gamma_tradeoff", "gamma_iqlaw_scatter"):
        path = result[key]
        assert path.exists(), path
        payload = path.read_bytes()
        assert payload.startswith(b"%PDF-")
        assert len(payload) > 1000

    with pytest.raises(SystemExit) as missing:
        script_module.main(
            [
                "--input-dir",
                str(tmp_path / "missing"),
                "--output-dir",
                str(tmp_path / "missing_out"),
            ]
        )
    assert missing.value.code == 2


def test_script_and_helpers_source_checks():
    script_source = SCRIPT_PATH.read_text(encoding="utf-8")
    helper_source = MODULE_PATH.read_text(encoding="utf-8")
    assert 'matplotlib.use("Agg")' in script_source
    assert "plt.show" not in script_source
    assert "set_title" not in script_source
    assert "suptitle" not in script_source
    assert 'colorcet.cm["rainbow"]' in helper_source
    assert "figsize=FIG_LARGE" in helper_source
    for name in (
        "build_gamma_tradeoff_figure",
        "build_gamma_iqlaw_scatter_figure",
    ):
        start = helper_source.index(f"def {name}")
        end = helper_source.find("\ndef ", start + 1)
        block = helper_source[start : end if end != -1 else None]
        assert "set_title" not in block
        assert "suptitle" not in block
