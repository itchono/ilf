"""Tests for E2 Monte Carlo statistics and estimator/CLF paper figures."""

import csv
import importlib.util
import math
from pathlib import Path
from typing import Any

import matplotlib.colors as mcolors
import numpy as np
import pytest
from matplotlib import pyplot as plt

from ilf.plotting import FIG_SMALL, robust_limits
from ilf.studies import mc
from ilf.studies import mc_paper as mp
from ilf.studies import postprocess as postprocess_lib

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
FIGURES_SCRIPT = SCRIPTS_DIR / "paper_mc_figures.py"
STATS_SCRIPT = SCRIPTS_DIR / "mc_campaign_stats.py"
MODULE_PATH = ROOT / "src" / "ilf" / "studies" / "mc_paper.py"

CH_BASE = np.array(
    [7100e3, 0.01, np.radians(45.0), 0.50, 1.00, 2.00], dtype=float
)
TG_BASE = np.array(
    [7050e3, 0.012, np.radians(44.5), 0.52, 1.01, 2.20], dtype=float
)


def _load_script(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def figures_script():
    return _load_script(FIGURES_SCRIPT, "paper_mc_figures_script")


@pytest.fixture(scope="module")
def stats_script():
    return _load_script(STATS_SCRIPT, "mc_campaign_stats_script")


def _wide_row(
    case_id: int,
    law: str,
    gamma: float,
    *,
    status: str = "converged",
    total_dv: float = 1500.0,
    total_tof: float = 7200.0,
    num_steps: int = 8,
    initial_clf: float = 0.5,
    final_clf: float = 1e-7,
    ch: np.ndarray | None = None,
    tg: np.ndarray | None = None,
) -> list[Any]:
    if status in ("nonfinite", "exception"):
        result = mc.CaseResult(
            status=status,
            failure_reason="non-finite step" if status == "nonfinite" else "boom",
            converged=False,
        )
    else:
        converged = status == "converged"
        result = mc.CaseResult(
            total_dv=total_dv,
            total_tof=total_tof,
            num_steps=num_steps,
            initial_lyapunov_value=initial_clf,
            converged=converged,
            final_clf=final_clf,
            status=status,
            failure_reason="" if converged else f"final_clf {final_clf:.3e}",
            max_impulse_dv=100.0,
            final_rp=6900e3,
        )
    return mc.build_row(
        CH_BASE if ch is None else ch,
        TG_BASE if tg is None else tg,
        result,
        case_id=case_id,
        law=law,
        gamma=gamma,
    )


def _write_rows(path: Path, rows: list[list[Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(mc.WIDE_CSV_COLUMNS)
        writer.writerows(rows)
    return path


def _estimator_table(path: Path) -> tuple[Any, float]:
    est_value = float(
        postprocess_lib.estimate_dv_ms(CH_BASE[None, :], TG_BASE[None, :])[0]
    )
    specs = {
        "iccm": (
            [1.0, 2.0],
            4.0,
            "nonfinite",
        ),
        "iqlaw": (
            [1.5, 0.75, 1.25],
            2.5,
            "nonfinite",
        ),
        "impilgen": (
            [1.1],
            1.3,
            "exception",
        ),
    }
    rows: list[list[Any]] = []
    case_id = 1
    for law, (converged_ratios, max_ratio, failure_status) in specs.items():
        for ratio in converged_ratios:
            rows.append(
                _wide_row(
                    case_id,
                    law,
                    100.0,
                    total_dv=est_value / ratio,
                    initial_clf=0.5,
                )
            )
            case_id += 1
        rows.append(
            _wide_row(
                case_id,
                law,
                100.0,
                status="max_steps",
                total_dv=est_value / max_ratio,
                final_clf=1e-4,
            )
        )
        case_id += 1
        rows.append(
            _wide_row(case_id, law, 100.0, status=failure_status)
        )
        case_id += 1
    _write_rows(path, rows)
    return mp.load_campaign_table(path), est_value


def _expected_ratio_stats(
    ratios: list[float],
    est_value: float,
) -> dict[str, float]:
    arr = np.asarray(ratios, dtype=float)
    log_ratio = np.log(arr)
    actual = est_value / arr
    return {
        "mu_g": float(np.exp(np.mean(log_ratio))),
        "gsd": float(np.exp(np.std(log_ratio))),
        "median_ratio": float(np.median(arr)),
        "mean_ratio": float(np.mean(arr)),
        "mean_actual_dv_ms": float(np.mean(actual)),
        "median_actual_dv_ms": float(np.median(actual)),
        "mean_est_dv_ms": float(est_value),
        "median_est_dv_ms": float(est_value),
    }


def test_paper_labels_colors_and_law_order():
    assert mp.PAPER_LAW_ORDER == ("iccm", "iqlaw", "impilgen")
    assert mp.PAPER_LAW_LABELS == {
        "iccm": "IMCCM",
        "iqlaw": "IQ-law",
        "impilgen": "IM-Ilgen",
    }
    assert mp.PAPER_LAW_COLORS == {
        "iccm": "tab:blue",
        "iqlaw": "tab:orange",
        "impilgen": "tab:green",
    }
    assert mp.PANEL_COLUMNS == ("clf_dv", "est_vs_actual", "logratio")
    assert mp.GRID_FILENAME == "mc_grid.pdf"


def test_estimator_stats_all_laws_and_finite_all(tmp_path):
    path = tmp_path / "all_laws.csv"
    table, est_value = _estimator_table(path)
    estimates = mp.compute_estimates(table)
    assert estimates.shape == (table.n,)
    assert np.allclose(estimates, est_value)
    # ImpIlgen rows are estimated too (not restricted to ICCM/IQLaw).
    impilgen_estimates = mp.compute_estimates(table, law="impilgen")
    impilgen_mask = table.law == "impilgen"
    assert np.all(np.isfinite(impilgen_estimates[impilgen_mask]))
    assert np.allclose(impilgen_estimates[impilgen_mask], est_value)
    assert np.all(np.isnan(impilgen_estimates[~impilgen_mask]))

    rows = mp.compute_estimator_stats(table, estimates=estimates)
    by_law = {row["law"]: row for row in rows}
    assert list(by_law) == ["iccm", "iqlaw", "impilgen"]

    specs = {
        "iccm": ([1.0, 2.0], 4.0, 2, 3),
        "iqlaw": ([1.5, 0.75, 1.25], 2.5, 3, 4),
        "impilgen": ([1.1], 1.3, 1, 2),
    }
    for law, (conv_ratios, max_ratio, n_conv, n_finite) in specs.items():
        row = by_law[law]
        expected = _expected_ratio_stats(conv_ratios, est_value)
        expected_all = _expected_ratio_stats(
            [*conv_ratios, max_ratio], est_value
        )
        assert row["n_converged"] == n_conv
        assert row["n_finite_all"] == n_finite
        assert row["n_ratio_converged"] == n_conv
        assert row["n_ratio_finite_all"] == n_finite
        for key, value in expected.items():
            assert row[key] == pytest.approx(value, rel=1e-12), (law, key)
            assert row[f"finite_all_{key}"] == pytest.approx(
                expected_all[key], rel=1e-12
            ), (law, key)

    stats_path = mp.write_estimator_stats_csv(
        rows, tmp_path / "estimator_stats.csv"
    )
    lines = stats_path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == ",".join(mp.ESTIMATOR_STATS_COLUMNS)
    parsed = list(csv.DictReader(lines))
    assert [row["law"] for row in parsed] == ["iccm", "iqlaw", "impilgen"]
    assert float(parsed[1]["mu_g"]) == pytest.approx(
        by_law["iqlaw"]["mu_g"]
    )


def test_compute_estimates_handles_all_laws_and_filter(tmp_path, monkeypatch):
    rows = [
        _wide_row(case_id, law, 100.0)
        for case_id, law in enumerate(
            ["iccm", "iqlaw", "impilgen", "iccm", "iqlaw", "impilgen"],
            start=1,
        )
    ]
    calls: list[int] = []

    def fake_estimate(ch: np.ndarray, tg: np.ndarray) -> np.ndarray:
        calls.append(int(ch.shape[0]))
        return np.full(ch.shape[0], 42.0)

    monkeypatch.setattr(mp, "estimate_dv_ms", fake_estimate)
    path = _write_rows(tmp_path / "all_laws.csv", rows)
    table = postprocess_lib.load_wide_runs(path)
    estimates = mp.compute_estimates(table)
    assert calls == [6]
    assert np.all(estimates == 42.0)
    iqlaw_estimates = mp.compute_estimates(table, law="IQLaw")
    assert calls == [6, 2]
    mask = table.law == "iqlaw"
    assert np.all(iqlaw_estimates[mask] == 42.0)
    assert np.all(np.isnan(iqlaw_estimates[~mask]))


def test_campaign_summary_counts_and_quantiles(tmp_path):
    rows = [
        _wide_row(
            1,
            "iccm",
            100.0,
            total_dv=1000.0,
            total_tof=3600.0,
            num_steps=4,
            initial_clf=0.1,
        ),
        _wide_row(
            2,
            "iccm",
            100.0,
            total_dv=2000.0,
            total_tof=7200.0,
            num_steps=6,
            initial_clf=0.2,
        ),
        _wide_row(
            3,
            "iccm",
            100.0,
            status="max_steps",
            total_dv=3000.0,
            total_tof=10800.0,
            num_steps=8,
            final_clf=1e-4,
        ),
        _wide_row(4, "iccm", 100.0, status="nonfinite"),
        _wide_row(5, "iqlaw", 100.0, total_dv=1500.0),
        _wide_row(6, "iqlaw", 100.0, status="exception"),
    ]
    path = _write_rows(tmp_path / "wide.csv", rows)
    table = mp.load_campaign_table(path)
    summary = mp.compute_campaign_summary(table)
    assert [row["law"] for row in summary] == ["iccm", "iqlaw"]
    iccm = summary[0]
    assert iccm["n_total"] == 4
    assert iccm["n_finite_all"] == 3
    assert iccm["n_converged"] == 2
    assert iccm["n_max_steps"] == 1
    assert iccm["n_nonfinite"] == 1
    assert iccm["n_exception"] == 0
    assert iccm["success_rate"] == pytest.approx(0.5)
    assert iccm["conv_total_dv_median_ms"] == pytest.approx(1500.0)
    assert iccm["conv_total_dv_mean_ms"] == pytest.approx(1500.0)
    assert iccm["conv_total_dv_q25_ms"] == pytest.approx(1250.0)
    assert iccm["conv_total_dv_q75_ms"] == pytest.approx(1750.0)
    assert iccm["conv_total_dv_p95_ms"] == pytest.approx(1950.0)
    assert iccm["conv_total_tof_median_h"] == pytest.approx(1.5)
    assert iccm["conv_num_steps_median"] == pytest.approx(5.0)
    assert iccm["finite_all_total_dv_median_ms"] == pytest.approx(2000.0)
    assert iccm["finite_all_total_dv_mean_ms"] == pytest.approx(2000.0)
    assert iccm["finite_all_total_tof_median_h"] == pytest.approx(2.0)
    assert iccm["finite_all_num_steps_median"] == pytest.approx(6.0)
    iqlaw = summary[1]
    assert iqlaw["n_total"] == 2
    assert iqlaw["n_finite_all"] == 1
    assert iqlaw["n_converged"] == 1
    assert iqlaw["n_exception"] == 1
    assert iqlaw["success_rate"] == pytest.approx(0.5)

    summary_csv = mp.write_campaign_summary_csv(
        summary, tmp_path / "summary.csv"
    )
    lines = summary_csv.read_text(encoding="utf-8").splitlines()
    assert lines[0] == ",".join(mp.CAMPAIGN_SUMMARY_COLUMNS)
    assert len(lines) == 3
    parsed = list(csv.DictReader(lines))
    assert float(parsed[0]["n_total"]) == 4.0
    assert float(parsed[0]["conv_total_dv_median_ms"]) == pytest.approx(1500.0)

    estimates = mp.compute_estimates(table)
    estimator_rows = mp.compute_estimator_stats(table, estimates=estimates)
    text = mp.format_campaign_summary_text(
        summary,
        estimator_rows,
        settings={"cases_file": "cases.csv", "gamma": 100, "max_steps": 200},
    )
    assert "Settings:" in text
    assert "gamma=100" in text
    assert "max_steps=200" in text
    assert "Law iccm (IMCCM)" in text
    assert "success_rate=0.5000" in text
    assert "conditional converged total_dv [m/s]" in text
    assert "estimator [converged]" in text
    assert "mu_g=" in text
    assert "GSD=" in text


def test_combine_and_load_campaign_tables(tmp_path):
    rows_iccm = [_wide_row(1, "iccm", 100.0)]
    rows_iq = [_wide_row(2, "iqlaw", 100.0)]
    path_iccm = _write_rows(tmp_path / "iccm_gamma100.csv", rows_iccm)
    path_iq = _write_rows(tmp_path / "iqlaw_gamma100.csv", rows_iq)
    combined = mp.combine_wide_csvs(
        [path_iccm, path_iq], tmp_path / "dir" / "all_laws.csv"
    )
    lines = combined.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    table = mp.load_campaign_table(combined)
    assert table.n == 2
    assert list(table.law) == ["iccm", "iqlaw"]

    fallback_dir = tmp_path / "fallback"
    fallback_dir.mkdir()
    _write_rows(fallback_dir / "iccm_gamma100.csv", rows_iccm)
    _write_rows(fallback_dir / "impilgen_gamma100.csv", rows_iq[:0])
    fallback_table = mp.load_campaign_table(fallback_dir)
    assert fallback_table.n == 1
    with pytest.raises(FileNotFoundError):
        mp.load_campaign_table(tmp_path / "missing")


def _synthetic_panel_arrays(seed: int = 7, n: int = 300):
    rng = np.random.default_rng(seed)
    initial_clf = np.exp(rng.uniform(-2.0, 1.0, n))
    actual = np.exp(rng.normal(np.log(2000.0), 0.35, n))
    est = actual * np.exp(rng.normal(0.25, 0.20, n))
    # Outliers exercise robust bounds and clipping annotations.
    initial_clf[0] = 1e6
    actual[1] = 1e9
    est[2] = 1e9
    return initial_clf, actual, est


def test_clf_dv_panel_robust_bounds_color_and_no_title():
    initial_clf, actual, _est = _synthetic_panel_arrays()
    fig = mp.build_clf_dv_figure("iccm", initial_clf, actual)
    assert fig.get_size_inches() == pytest.approx(FIG_SMALL)
    assert fig._suptitle is None
    ax = fig.axes[0]
    assert ax.get_title() == ""
    assert ax.get_xscale() == "log"
    assert ax.get_yscale() == "linear"
    x_limits = robust_limits(
        initial_clf, lower_pct=0.5, upper_pct=99.5, log=True
    )
    y_limits = robust_limits(
        actual, lower_pct=0.5, upper_pct=99.5, include_zero=True
    )
    assert ax.get_xlim() == pytest.approx((x_limits.lower, x_limits.upper))
    assert ax.get_ylim() == pytest.approx((y_limits.lower, y_limits.upper))
    scatter = next(
        collection for collection in ax.collections
        if hasattr(collection, "get_offsets")
    )
    color = scatter.get_facecolor()[0]
    assert color[:3] == pytest.approx(mcolors.to_rgba("tab:blue")[:3])
    assert color[3] == pytest.approx(0.28)
    offsets = scatter.get_offsets()
    assert offsets.shape[0] < initial_clf.size
    notes = "\n".join(text.get_text() for text in ax.texts)
    assert "N=300" in notes
    assert "p0.5-p99.5" in notes
    assert "clipped" in notes
    assert "CLF" in ax.get_xlabel()
    assert "Delta" in ax.get_ylabel() or r"\Delta" in ax.get_ylabel()
    plt.close(fig)

    empty = mp.build_clf_dv_figure(
        "iqlaw", [np.nan], [np.nan]
    )
    assert any(
        "No converged rows" in text.get_text()
        for text in empty.axes[0].texts
    )
    assert empty.axes[0].get_title() == ""
    plt.close(empty)


def test_est_vs_actual_panel_wedge_stats_and_finite_handling():
    _clf, actual, est = _synthetic_panel_arrays()
    fig = mp.build_est_vs_actual_figure("iqlaw", actual, est)
    assert fig.get_size_inches() == pytest.approx(FIG_SMALL)
    assert fig._suptitle is None
    ax = fig.axes[0]
    assert ax.get_title() == ""
    assert ax.get_xscale() == "log"
    assert ax.get_yscale() == "log"
    x_limits = robust_limits(actual, lower_pct=0.5, upper_pct=99.5, log=True)
    y_limits = robust_limits(est, lower_pct=0.5, upper_pct=99.5, log=True)
    assert ax.get_xlim() == pytest.approx((x_limits.lower, x_limits.upper))
    assert ax.get_ylim() == pytest.approx((y_limits.lower, y_limits.upper))
    scatter = next(
        collection for collection in ax.collections
        if hasattr(collection, "get_offsets")
    )
    assert scatter.get_facecolor()[0][:3] == pytest.approx(
        mcolors.to_rgba("tab:orange")[:3]
    )
    assert scatter.get_facecolor()[0][3] == pytest.approx(0.28)
    assert scatter.get_offsets().shape[0] < actual.size
    identity = [
        line
        for line in ax.lines
        if line.get_linestyle() == "--" and line.get_color() == "black"
    ]
    assert identity
    assert np.allclose(identity[0].get_xdata(), identity[0].get_ydata())
    assert len(ax.collections) >= 2  # scatter + wedge fill
    stats = mp.estimator_ratio_stats(actual, est)
    notes = "\n".join(text.get_text() for text in ax.texts)
    assert "N=300" in notes
    assert f"{stats['mu_g']:.2f}" in notes
    assert f"GSD={stats['gsd']:.2f}" in notes
    assert "p0.5-p99.5" in notes
    assert "clipped" in notes
    legend = ax.get_legend()
    assert legend is not None
    labels = [text.get_text() for text in legend.get_texts()]
    assert any("Ideal" in label for label in labels)
    assert any("GSD" in label for label in labels)
    assert r"\sigma_{\ln}" in "".join(labels)
    assert "Actual" in ax.get_xlabel()
    assert "estimated" in ax.get_ylabel()
    plt.close(fig)

    # Non-finite and non-positive pairs are ignored; valid pairs still plot.
    partial = mp.build_est_vs_actual_figure(
        "impilgen",
        [0.0, -1.0, np.nan, 100.0, 200.0],
        [1.0, 2.0, 3.0, 110.0, 220.0],
    )
    notes = "\n".join(
        text.get_text() for text in partial.axes[0].texts
    )
    assert "N=2" in notes
    assert partial.axes[0].get_title() == ""
    plt.close(partial)

    empty = mp.build_est_vs_actual_figure(
        "iccm", [0.0, np.nan], [1.0, 2.0]
    )
    assert any(
        "No converged rows" in text.get_text()
        for text in empty.axes[0].texts
    )
    assert empty.axes[0].get_legend() is None
    plt.close(empty)


def test_logratio_panel_histogram_fit_mean_and_bounds():
    _clf, actual, est = _synthetic_panel_arrays()
    fig = mp.build_logratio_figure("impilgen", actual, est)
    assert fig.get_size_inches() == pytest.approx(FIG_SMALL)
    assert fig._suptitle is None
    ax = fig.axes[0]
    assert ax.get_title() == ""
    assert ax.get_xscale() == "linear"
    log_ratio = np.log(est / actual)
    limits = robust_limits(log_ratio, lower_pct=0.5, upper_pct=99.5)
    assert ax.get_xlim() == pytest.approx((limits.lower, limits.upper))
    assert len(ax.patches) == 30
    first_patch_color = ax.patches[0].get_facecolor()
    assert first_patch_color[:3] == pytest.approx(
        mcolors.to_rgba("tab:green")[:3]
    )
    assert first_patch_color[3] == pytest.approx(0.35)
    mu = float(np.mean(log_ratio))
    sigma = float(np.std(log_ratio))
    mean_lines = [
        line
        for line in ax.lines
        if line.get_linestyle() == "--"
        and np.allclose(line.get_xdata(), [mu, mu])
    ]
    assert mean_lines
    fit_lines = [
        line
        for line in ax.lines
        if line.get_linestyle() == "-" and line.get_linewidth() == 1.0
    ]
    assert fit_lines
    inside = (log_ratio >= limits.lower) & (log_ratio <= limits.upper)
    n_inside = int(np.sum(inside))
    bin_width = (limits.upper - limits.lower) / 30
    expected_peak = (
        n_inside * bin_width / (sigma * math.sqrt(2.0 * math.pi))
    )
    assert float(np.max(fit_lines[0].get_ydata())) == pytest.approx(
        expected_peak, rel=0.02
    )
    stats = mp.estimator_ratio_stats(actual, est)
    notes = "\n".join(text.get_text() for text in ax.texts)
    assert "N=300" in notes
    assert f"{stats['mu_g']:.2f}" in notes
    assert f"GSD={stats['gsd']:.2f}" in notes
    assert "x p0.5-p99.5" in notes
    assert "clipped" in notes
    # Clipped count appears once (not duplicated via limits.annotation()).
    assert notes.count("clipped") == 1
    legend = ax.get_legend()
    assert legend is not None
    labels = [text.get_text() for text in legend.get_texts()]
    assert "Normal fit" in labels
    assert any(r"\mu_{\ln}" in label for label in labels)
    assert r"\ln(" in ax.get_xlabel()
    plt.close(fig)

    empty = mp.build_logratio_figure("iccm", [np.nan], [1.0])
    assert any(
        "No converged rows" in text.get_text()
        for text in empty.axes[0].texts
    )
    assert empty.axes[0].get_title() == ""
    plt.close(empty)


def test_mc_grid_figure_3x3_labels_colors_and_no_titles():
    rng = np.random.default_rng(11)
    panel_data = {}
    for law in mp.PAPER_LAW_ORDER:
        n = 80
        actual = np.exp(rng.normal(np.log(2000.0), 0.3, n))
        est = actual * np.exp(rng.normal(0.2, 0.2, n))
        panel_data[law] = mp.McPanelData(
            law=law,
            initial_clf=np.exp(rng.uniform(-2.0, 1.0, n)),
            total_dv=actual,
            actual_dv=actual,
            est_dv=est,
        )
    fig = mp.build_mc_grid_figure(panel_data)
    assert len(fig.axes) == 9
    assert fig.get_size_inches() == pytest.approx((10.5, 7.5))
    assert fig._suptitle is None
    assert all(ax.get_title() == "" for ax in fig.axes)
    for row, law in enumerate(mp.PAPER_LAW_ORDER):
        scatter = next(
            collection
            for collection in fig.axes[row * 3].collections
            if hasattr(collection, "get_offsets")
        )
        assert scatter.get_facecolor()[0][:3] == pytest.approx(
            mcolors.to_rgba(mp.PAPER_LAW_COLORS[law])[:3]
        )
        texts = [text.get_text() for text in fig.axes[row * 3].texts]
        assert mp.PAPER_LAW_LABELS[law] in texts
    column_labels = [
        text.get_text() for text in fig.axes[0].texts
    ]
    assert any("Initial CLF" in text for text in column_labels)

    empty = mp.build_mc_grid_figure({})
    assert len(empty.axes) == 9
    assert all(ax.get_title() == "" for ax in empty.axes)
    assert any(
        "No converged rows" in text.get_text()
        for ax in empty.axes
        for text in ax.texts
    )
    plt.close(fig)
    plt.close(empty)


def _campaign_rows_for_assets() -> list[list[Any]]:
    est_value = float(
        postprocess_lib.estimate_dv_ms(CH_BASE[None, :], TG_BASE[None, :])[0]
    )
    rng = np.random.default_rng(123)
    rows: list[list[Any]] = []
    case_id = 1
    for law in mp.PAPER_LAW_ORDER:
        for index in range(12):
            ratio = float(np.exp(rng.normal(0.25, 0.25)))
            rows.append(
                _wide_row(
                    case_id,
                    law,
                    100.0,
                    total_dv=est_value / ratio,
                    total_tof=(6.0 + 0.1 * index) * 3600.0,
                    num_steps=4 + index,
                    initial_clf=float(10.0 ** (-2.0 + 0.25 * index)),
                )
            )
            case_id += 1
        rows.append(
            _wide_row(
                case_id,
                law,
                100.0,
                status="nonfinite",
                ch=CH_BASE,
                tg=TG_BASE,
            )
        )
        case_id += 1
    return rows


def test_generate_e2_assets_and_script_outputs(figures_script, tmp_path):
    csv_path = _write_rows(
        tmp_path / "campaign.csv", _campaign_rows_for_assets()
    )
    output_dir = tmp_path / "e2"
    result = figures_script.main(
        [
            "--input-dir",
            str(csv_path),
            "--output-dir",
            str(output_dir),
        ]
    )
    assert result["grid_path"] == output_dir / "mc_grid.pdf"
    assert len(result["figures"]) == 10
    expected_names = [
        f"mc_{law}_{column}.pdf"
        for law in mp.PAPER_LAW_ORDER
        for column in mp.PANEL_COLUMNS
    ] + ["mc_grid.pdf"]
    assert sorted(path.name for path in result["figures"]) == sorted(
        expected_names
    )
    for name in expected_names:
        path = output_dir / name
        assert path.exists(), name
        payload = path.read_bytes()
        assert payload.startswith(b"%PDF-"), name
        assert len(payload) > 1000, name
    assert set(result["estimator_stats"]) == set(mp.PAPER_LAW_ORDER)


def test_scripts_cli_parsing_and_missing_inputs(
    figures_script, stats_script, tmp_path
):
    defaults = figures_script.parse_args([])
    assert defaults.input_dir == Path("results/mc_wide_g100_s200")
    assert defaults.output_dir == Path("results/paper_assets/e2")
    assert defaults.plot_percentiles == (0.5, 99.5)
    custom = figures_script.parse_args(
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
        figures_script.parse_args(["--plot-percentiles", "99,1"])
    with pytest.raises(SystemExit) as missing:
        figures_script.main(
            [
                "--input-dir",
                str(tmp_path / "missing"),
                "--output-dir",
                str(tmp_path / "out"),
            ]
        )
    assert missing.value.code == 2

    stats_defaults = stats_script.parse_args([])
    assert stats_defaults.input_dir == Path("results/mc_wide_g100_s200")
    assert stats_defaults.output_dir is None
    stats_custom = stats_script.parse_args(
        ["--input-dir", "/tmp/campaign", "--output-dir", "/tmp/stats"]
    )
    assert stats_custom.input_dir == Path("/tmp/campaign")
    assert stats_custom.output_dir == Path("/tmp/stats")
    with pytest.raises(SystemExit) as stats_missing:
        stats_script.main(["--input-dir", str(tmp_path / "missing")])
    assert stats_missing.value.code == 2


def test_campaign_stats_script_outputs(stats_script, tmp_path):
    campaign_dir = tmp_path / "campaign"
    rows = _campaign_rows_for_assets()
    _write_rows(campaign_dir / "all_laws.csv", rows)
    (campaign_dir / "metadata.json").write_text(
        '{"cases_file": "cases.csv", "seed": 7, "n_cases": 39, '
        '"gamma": 100.0, "max_steps": 200, "conv_tol": 1e-06}\n',
        encoding="utf-8",
    )
    output_dir = tmp_path / "stats"
    result = stats_script.main(
        [
            "--input-dir",
            str(campaign_dir),
            "--output-dir",
            str(output_dir),
        ]
    )
    for key in ("summary_csv", "summary_txt", "estimator_stats_csv"):
        path = Path(result[key])
        assert path.exists(), key
        assert path.parent == output_dir
        assert path.stat().st_size > 0
    summary_lines = Path(result["summary_csv"]).read_text(
        encoding="utf-8"
    ).splitlines()
    assert summary_lines[0] == ",".join(mp.CAMPAIGN_SUMMARY_COLUMNS)
    assert len(summary_lines) == 4
    estimator_lines = Path(result["estimator_stats_csv"]).read_text(
        encoding="utf-8"
    ).splitlines()
    assert estimator_lines[0] == ",".join(mp.ESTIMATOR_STATS_COLUMNS)
    assert len(estimator_lines) == 4
    text = Path(result["summary_txt"]).read_text(encoding="utf-8")
    assert "gamma=100.0" in text
    assert "max_steps=200" in text
    assert "estimator [converged]" in text
    assert "estimator [finite-all]" in text


def test_figure_sources_headless_and_no_titles():
    module_source = MODULE_PATH.read_text(encoding="utf-8")
    for path in (FIGURES_SCRIPT, STATS_SCRIPT):
        source = path.read_text(encoding="utf-8")
        assert 'matplotlib.use("Agg")' in source
        assert "plt.show" not in source
        assert "set_title" not in source
        assert "suptitle" not in source
    assert "colorcet" not in module_source
    assert "set_title" not in module_source
    assert "suptitle" not in module_source
    assert "plt.show" not in module_source
    assert "figsize=FIG_SMALL" in module_source
