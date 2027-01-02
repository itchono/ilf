"""Tests for wide Monte Carlo postprocessing and legacy compatibility."""

import csv
import importlib.util
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from ilf.converters import keplerian_to_cartesian, keplerian_to_mee
from ilf.guidance.qlaw import est_dv_go
from ilf.nondim import LU, MU_EARTH, TU, nondimensionalize_elements
from ilf.sequence import ImpulseSequence
from ilf.studies import mc
from ilf.studies import postprocess as postprocess_lib
from ilf.studies.legacy import LEGACY_CSV_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"

CH_BASE = np.array(
    [7100e3, 0.01, np.radians(45.0), 0.50, 1.00, 2.00], dtype=float
)
TG_BASE = np.array(
    [7050e3, 0.012, np.radians(44.5), 0.52, 1.01, 2.20], dtype=float
)
CH_NEAR_SINGULAR = np.array(
    [7100e3, 5e-4, np.radians(45.0), 0.50, 1.00, 2.00], dtype=float
)


def _load_script(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(
        f"_wide_postprocess_test_{name}", SCRIPTS_DIR / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def postprocess_module():
    return _load_script("monte_carlo_postprocess")


def _success_row(
    case_id: int,
    law: str,
    gamma: float,
    *,
    status: str = "converged",
    total_dv: float = 1500.0,
    total_tof: float = 5.0 * 3600.0,
    num_steps: int = 8,
    initial_clf: float = 0.5,
    final_clf: float = 1e-7,
    max_impulse_dv: float = 300.0,
    final_rp: float = 6900e3,
    ch: np.ndarray | None = None,
    tg: np.ndarray | None = None,
) -> list[Any]:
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
        max_impulse_dv=max_impulse_dv,
        final_rp=final_rp,
    )
    return mc.build_row(
        CH_BASE if ch is None else ch,
        TG_BASE if tg is None else tg,
        result,
        case_id=case_id,
        law=law,
        gamma=gamma,
    )


def _failure_row(
    case_id: int,
    law: str,
    gamma: float,
    *,
    status: str,
    reason: str,
    ch: np.ndarray | None = None,
) -> list[Any]:
    result = mc.CaseResult(status=status, failure_reason=reason, converged=False)
    return mc.build_row(
        CH_BASE if ch is None else ch,
        TG_BASE,
        result,
        case_id=case_id,
        law=law,
        gamma=gamma,
    )


def _synthetic_rows() -> list[list[Any]]:
    return [
        _success_row(1, "iccm", 200.0),
        _success_row(
            2, "iccm", 200.0, total_dv=5000.0, initial_clf=2.0,
            total_tof=10.0 * 3600.0, num_steps=12, final_rp=6950e3
        ),
        _success_row(
            3, "iccm", 200.0, status="max_steps", final_clf=1e-4,
            total_dv=2500.0, total_tof=20.0 * 3600.0, num_steps=50,
            initial_clf=0.8,
        ),
        _success_row(
            4, "iccm", 200.0, status="max_steps", final_clf=0.4,
            total_dv=2000.0, total_tof=25.0 * 3600.0, num_steps=50,
            initial_clf=0.9,
        ),
        _success_row(
            5, "iqlaw", 100.0, total_dv=1200.0, total_tof=4.0 * 3600.0,
            num_steps=6, initial_clf=0.3, final_clf=2e-7, final_rp=6910e3
        ),
        _success_row(
            6, "iqlaw", 100.0, status="max_steps", total_dv=3000.0,
            total_tof=30.0 * 3600.0, num_steps=50, initial_clf=0.1,
            final_clf=5.0,
        ),
        _success_row(
            7, "iqlaw", 100.0, total_dv=12000.0, total_tof=6.0 * 3600.0,
            num_steps=5, initial_clf=0.4, final_clf=1e-7
        ),
        _success_row(
            8, "iqlaw", 100.0, total_dv=900.0,
            total_tof=600.0 * 3600.0, num_steps=7, initial_clf=0.4,
            final_clf=1e-7
        ),
        _success_row(
            9, "impilgen", 50.0, total_dv=1100.0,
            total_tof=3.0 * 3600.0, num_steps=6, initial_clf=0.2,
            final_clf=1e-7, ch=CH_NEAR_SINGULAR
        ),
        _success_row(
            10, "impilgen", 50.0, total_dv=1100.0,
            total_tof=3.0 * 3600.0, num_steps=6, initial_clf=0.2,
            final_clf=1e-7, final_rp=6800e3
        ),
        _failure_row(
            11, "impilgen", 50.0, status="nonfinite",
            reason="non-finite clf_values"
        ),
        _failure_row(
            12, "impilgen", 50.0, status="exception",
            reason="RuntimeError: boom"
        ),
        _success_row(
            13, "impilgen", 50.0, total_dv=800.0,
            total_tof=2.0 * 3600.0, num_steps=4, initial_clf=0.25,
            final_clf=1e-8
        ),
    ]


def _write_wide_csv(path: Path, rows: list[list[Any]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(mc.WIDE_CSV_COLUMNS)
        writer.writerows(rows)
    return path


def _capture_pdf_pages(monkeypatch) -> list[Any]:
    """Replace PdfPages with a context manager that keeps figures in memory."""
    captured: list[Any] = []

    class _FakePdfPages:
        def __init__(self, path: Any, *args: Any, **kwargs: Any) -> None:
            self.path = path

        def savefig(self, fig: Any, **kwargs: Any) -> None:
            captured.append(fig)

    @contextmanager
    def _factory(path: Any, *args: Any, **kwargs: Any):
        yield _FakePdfPages(path)

    monkeypatch.setattr(postprocess_lib, "PdfPages", _factory)
    return captured


def _write_legacy_csv(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


LEGACY_HEADER = ",".join(LEGACY_CSV_COLUMNS)
STATE_CH_CSV = "7164040.5518,0.0019,1.5079,2.8765,0.8909,5.3923"
STATE_TG_CSV = "6989199.3166,0.0030,1.5081,2.6417,2.1655,1.8687"
OTHER_CH_CSV = "7000000,0.001,1.5,0.5,1.0,2.0"
OTHER_TG_CSV = "7000000,0.002,1.5,0.6,1.1,2.1"


def test_detect_csv_format_and_wide_loading(tmp_path):
    wide_path = _write_wide_csv(tmp_path / "wide.csv", _synthetic_rows())
    assert postprocess_lib.detect_csv_format(wide_path) == "wide"
    table = postprocess_lib.load_wide_runs(wide_path)
    assert table.n == 13
    assert table.columns == mc.WIDE_CSV_COLUMNS
    assert list(table.law[:3]) == ["iccm"] * 3
    assert table.status[-3] == "nonfinite"
    assert table.status[-2] == "exception"
    assert table.failure_reason[-2] == "RuntimeError: boom"
    assert np.isnan(table.numeric("total_dv")[10])
    assert table.numeric("total_dv")[6] == pytest.approx(12000.0)
    assert table.numeric("final_rp")[9] == pytest.approx(6800e3)

    legacy_path = _write_legacy_csv(
        tmp_path / "legacy.csv",
        [
            LEGACY_HEADER,
            f"{STATE_CH_CSV},{STATE_TG_CSV},1800.0,33000.0,11,0.3",
        ],
    )
    assert postprocess_lib.detect_csv_format(legacy_path) == "legacy"
    # Headerless legacy detection by column count.
    headerless = tmp_path / "headerless.csv"
    headerless.write_text(
        f"{STATE_CH_CSV},{STATE_TG_CSV},1800.0,33000.0,11,0.3\n",
        encoding="utf-8",
    )
    assert postprocess_lib.detect_csv_format(headerless) == "legacy"
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        postprocess_lib.detect_csv_format(empty)
    unknown = tmp_path / "unknown.csv"
    unknown.write_text("foo,bar\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unrecognized"):
        postprocess_lib.detect_csv_format(unknown)


def test_classify_runs_and_summary_counts(tmp_path):
    path = _write_wide_csv(tmp_path / "wide.csv", _synthetic_rows())
    result = postprocess_lib.process_wide(
        path, tmp_path / "out", max_problem_cases=0
    )
    assert result.table.n == 13
    assert result.analysis.n_problem == 9
    assert result.analysis.counts == {
        "max_steps_near_tol": 1,
        "max_steps_stalled": 2,
        "nonfinite": 1,
        "exception": 1,
        "clf_growth": 1,
        "huge_dv": 1,
        "huge_tof": 1,
        "near_singular": 1,
        "final_rp_below_rp_min": 1,
    }
    by_law = {row["law"]: row for row in result.summary_rows}
    assert list(by_law) == ["iccm", "iqlaw", "impilgen"]

    iccm = by_law["iccm"]
    assert iccm["n_total"] == 4
    assert iccm["n_converged"] == 2
    assert iccm["n_max_steps"] == 2
    assert iccm["n_nonfinite"] == 0
    assert iccm["n_exception"] == 0
    assert iccm["success_rate"] == pytest.approx(0.5)
    assert iccm["n_max_steps_near_tol"] == 1
    assert iccm["n_max_steps_stalled"] == 1
    assert iccm["n_flagged"] == 2
    assert iccm["conv_total_dv_median_ms"] == pytest.approx(3250.0)
    assert iccm["conv_total_dv_mean_ms"] == pytest.approx(3250.0)
    assert iccm["conv_num_steps_median"] == pytest.approx(10.0)
    assert iccm["conv_total_tof_median_h"] == pytest.approx(7.5)

    iqlaw = by_law["iqlaw"]
    assert iqlaw["n_total"] == 4
    assert iqlaw["n_converged"] == 3
    assert iqlaw["n_max_steps"] == 1
    assert iqlaw["success_rate"] == pytest.approx(0.75)
    assert iqlaw["n_clf_growth"] == 1
    assert iqlaw["n_huge_dv"] == 1
    assert iqlaw["n_huge_tof"] == 1
    assert iqlaw["n_flagged"] == 3
    assert iqlaw["conv_total_dv_median_ms"] == pytest.approx(1200.0)
    assert iqlaw["conv_total_dv_mean_ms"] == pytest.approx(4700.0)
    assert iqlaw["conv_total_dv_q25_ms"] == pytest.approx(1050.0)

    impilgen = by_law["impilgen"]
    assert impilgen["n_total"] == 5
    assert impilgen["n_converged"] == 3
    assert impilgen["n_nonfinite"] == 1
    assert impilgen["n_exception"] == 1
    assert impilgen["success_rate"] == pytest.approx(0.6)
    assert impilgen["n_near_singular"] == 1
    assert impilgen["n_final_rp_below_rp_min"] == 1
    assert impilgen["n_flagged"] == 4
    assert impilgen["conv_total_dv_median_ms"] == pytest.approx(1100.0)

    # Conditional stats only use converged rows (NaNs in failures excluded).
    assert impilgen["conv_num_steps_q25"] == pytest.approx(5.0)
    # All-run counts include the large-dv / large-clf0 rows despite legacy filters.
    assert result.summary_rows[0]["n_total"] == 4
    assert "iccm" in result.summary_text
    assert "Comparison across laws" in result.summary_text

    summary_lines = result.summary_csv_path.read_text(
        encoding="utf-8"
    ).splitlines()
    summary_header = summary_lines[0].split(",")
    assert summary_header == postprocess_lib.SUMMARY_COLUMNS
    assert len(summary_header) == len(set(summary_header))
    assert summary_header.count("n_nonfinite") == 1
    assert summary_header.count("n_exception") == 1
    summary_rows = list(csv.DictReader(summary_lines))
    assert len(summary_rows) == 3
    assert {row["law"] for row in summary_rows} == {"iccm", "iqlaw", "impilgen"}
    assert float(summary_rows[0]["n_total"]) == 4.0


def test_summary_columns_are_unique_and_cover_status_and_categories():
    columns = postprocess_lib.SUMMARY_COLUMNS
    assert len(set(columns)) == len(columns)
    assert columns.count("n_nonfinite") == 1
    assert columns.count("n_exception") == 1
    for status_col in postprocess_lib.STATUS_COUNT_COLUMNS:
        assert status_col in columns
    for category in postprocess_lib.PROBLEM_CATEGORY_ORDER:
        assert f"n_{category}" in columns
    # Status categories are not expanded twice.
    assert "nonfinite" not in postprocess_lib.SUMMARY_CATEGORY_ORDER
    assert "exception" not in postprocess_lib.SUMMARY_CATEGORY_ORDER


def test_problem_cases_csv_and_threshold_overrides(tmp_path):
    path = _write_wide_csv(tmp_path / "wide.csv", _synthetic_rows())
    out_dir = tmp_path / "out"
    result = postprocess_lib.process_wide(path, out_dir, max_problem_cases=0)
    lines = result.problem_cases_path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == ",".join([*mc.WIDE_CSV_COLUMNS, "categories"])
    rows = list(csv.DictReader(lines))
    assert len(rows) == 9
    categories = {
        (row["law"], int(float(row["case_id"]))): set(row["categories"].split(";"))
        for row in rows
    }
    assert categories[("iccm", 3)] == {"max_steps_near_tol"}
    assert categories[("iccm", 4)] == {"max_steps_stalled"}
    assert categories[("iqlaw", 6)] == {"max_steps_stalled", "clf_growth"}
    assert categories[("iqlaw", 7)] == {"huge_dv"}
    assert categories[("iqlaw", 8)] == {"huge_tof"}
    assert categories[("impilgen", 9)] == {"near_singular"}
    assert categories[("impilgen", 10)] == {"final_rp_below_rp_min"}
    assert categories[("impilgen", 11)] == {"nonfinite"}
    assert categories[("impilgen", 12)] == {"exception"}
    assert ("iccm", 1) not in categories
    assert ("iccm", 2) not in categories  # wide mode keeps large dv/clf0 rows

    # Configurable thresholds change taxonomy without filtering rows.
    stricter = postprocess_lib.process_wide(
        path,
        tmp_path / "out2",
        huge_dv=4000.0,
        near_tol=1e-5,
        max_problem_cases=0,
    )
    assert stricter.summary_rows[0]["n_total"] == 4
    assert stricter.analysis.counts["huge_dv"] == 2
    assert stricter.analysis.counts["max_steps_near_tol"] == 0
    assert stricter.analysis.counts["max_steps_stalled"] == 3
    assert stricter.analysis.counts["near_singular"] == 1


def test_wide_postprocess_writes_headless_pdfs_and_tables(
    tmp_path, postprocess_module
):
    path = _write_wide_csv(tmp_path / "wide.csv", _synthetic_rows())
    out_dir = tmp_path / "figures"
    result = postprocess_module.main(
        [str(path), "--output-dir", str(out_dir), "--max-problem-cases", "0"]
    )
    assert result is not None
    assert result.summary_csv_path.exists()
    assert result.summary_txt_path.exists()
    assert result.problem_cases_path.exists()

    expected_names = [
        "sampling_distributions.pdf",
        "offset_histograms.pdf",
        "success_rates.pdf",
        "dv_tof_ecdf.pdf",
        "dv_tof_distributions.pdf",
        "failure_vs_elements.pdf",
        "failure_vs_offsets.pdf",
        "failure_scatter.pdf",
        "initial_clf_vs_dv.pdf",
        "est_dv_vs_actual.pdf",
    ]
    for name in expected_names:
        pdf = out_dir / name
        assert pdf.exists(), name
        payload = pdf.read_bytes()
        assert payload.startswith(b"%PDF-"), name
        assert len(payload) > 1000, name

    # No rookie legacy outputs should appear in wide mode.
    assert not (out_dir / "mc_results.pdf").exists()
    assert not (out_dir / "mc_est.pdf").exists()


def test_wide_plots_use_robust_limits_and_annotate_clipping(
    tmp_path, monkeypatch
):
    from matplotlib import pyplot as plt

    rows = [
        _success_row(
            case_id,
            "iccm",
            200.0,
            total_dv=1000.0 + 10.0 * case_id,
            total_tof=(5.0 + 0.01 * case_id) * 3600.0,
            initial_clf=0.5 + 0.001 * case_id,
            final_rp=6900e3,
        )
        for case_id in range(1, 201)
    ]
    rows.append(
        _success_row(
            999,
            "iccm",
            200.0,
            total_dv=2e6,
            total_tof=1e8 * 3600.0,
            initial_clf=0.5,
            final_rp=6900e3,
        )
    )
    path = _write_wide_csv(tmp_path / "wide_outlier.csv", rows)
    table = postprocess_lib.load_wide_runs(path)
    captured: dict[str, Any] = {}

    def fake_save(fig: Any, pdf_path: Path) -> Path:
        captured[Path(pdf_path).name] = fig
        return Path(pdf_path)

    monkeypatch.setattr(postprocess_lib, "_save_fig", fake_save)

    postprocess_lib._plot_dv_tof_distributions(
        table, ["iccm"], tmp_path / "dist.pdf"
    )
    fig = captured["dist.pdf"]
    # The 2e6 m/s and 1e8 h outliers must not set the histogram bounds.
    assert fig.axes[0].get_xlim()[1] < 1e5
    assert fig.axes[1].get_xlim()[1] < 1e4
    notes = [text.get_text() for ax in fig.axes for text in ax.texts]
    assert any("p0.5-p99.5" in note for note in notes)
    assert any("clipped" in note for note in notes)
    plt.close(fig)

    captured.clear()
    postprocess_lib._plot_dv_tof_ecdf(
        table, ["iccm"], tmp_path / "ecdf.pdf"
    )
    fig = captured["ecdf.pdf"]
    assert fig.axes[0].get_xlim()[1] < 1e5
    assert fig.axes[1].get_xlim()[1] < 1e4
    plt.close(fig)


def test_plot_failure_rate_adaptive_ylimits_and_log_x():
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    x = np.arange(100, dtype=float)
    mask = np.ones(x.shape, dtype=bool)
    fail_rare = np.zeros(x.shape, dtype=bool)
    fail_rare[50] = True
    fail_common = np.zeros(x.shape, dtype=bool)
    fail_common[40:60] = True

    fig_rare, ax_rare = plt.subplots()
    postprocess_lib._plot_failure_rate(
        ax_rare,
        x,
        fail_rare,
        "x",
        law_masks={"iccm": mask},
        laws=["iccm"],
    )
    assert ax_rare.get_xscale() == "linear"
    assert ax_rare.get_ylim() == pytest.approx((0.0, 0.12))
    assert isinstance(
        ax_rare.yaxis.get_major_formatter(), PercentFormatter
    )
    plt.close(fig_rare)

    fig_common, ax_common = plt.subplots()
    postprocess_lib._plot_failure_rate(
        ax_common,
        x,
        fail_common,
        "x",
        law_masks={"iccm": mask},
        laws=["iccm"],
    )
    assert ax_common.get_ylim() == pytest.approx((0.0, 1.0))
    plt.close(fig_common)

    fig_zero, ax_zero = plt.subplots()
    postprocess_lib._plot_failure_rate(
        ax_zero,
        x,
        np.zeros(x.shape, dtype=bool),
        "x",
        law_masks={"iccm": mask},
        laws=["iccm"],
    )
    assert ax_zero.get_ylim() == pytest.approx((0.0, 0.05))
    plt.close(fig_zero)

    # Log-x curves use log-space deciles and ignore non-positive inputs.
    x_log = np.concatenate([[-2.0, 0.0], np.geomspace(1e-2, 1e2, 100)])
    fail_log = np.zeros(x_log.shape, dtype=bool)
    fail_log[:2] = True
    fail_log[52] = True
    mask_log = np.ones(x_log.shape, dtype=bool)
    fig_log, ax_log = plt.subplots()
    postprocess_lib._plot_failure_rate(
        ax_log,
        x_log,
        fail_log,
        "Initial CLF",
        law_masks={"iccm": mask_log},
        laws=["iccm"],
        log_x=True,
    )
    assert ax_log.get_xscale() == "log"
    assert ax_log.get_xlim()[0] > 0.0
    assert ax_log.get_ylim() == pytest.approx((0.0, 0.12))
    assert ax_log.lines[0].get_xdata().size > 0
    assert np.all(
        (ax_log.lines[0].get_xdata() >= 1e-2)
        & (ax_log.lines[0].get_xdata() <= 1e2)
    )
    plt.close(fig_log)


def test_initial_clf_plot_robust_log_bounds_and_notes(tmp_path, monkeypatch):
    from matplotlib import pyplot as plt

    rows = [
        _success_row(
            case_id,
            "iccm",
            200.0,
            total_dv=1000.0 + 5.0 * case_id,
            initial_clf=0.2 + 0.003 * case_id,
            final_rp=6900e3,
        )
        for case_id in range(1, 201)
    ]
    rows.append(
        _success_row(
            999,
            "iccm",
            200.0,
            total_dv=1e9,
            initial_clf=1e6,
            final_rp=6900e3,
        )
    )
    path = _write_wide_csv(tmp_path / "clf_outlier.csv", rows)
    table = postprocess_lib.load_wide_runs(path)
    captured = _capture_pdf_pages(monkeypatch)
    postprocess_lib._plot_initial_clf_vs_dv(
        table, ["iccm"], tmp_path / "initial_clf_vs_dv.pdf"
    )
    assert len(captured) == 1
    ax = captured[0].axes[0]
    assert ax.get_xscale() == "log"
    x_lo, x_hi = ax.get_xlim()
    y_lo, y_hi = ax.get_ylim()
    assert 0.0 < x_lo < x_hi < 10.0
    assert y_lo == pytest.approx(0.0)
    assert y_hi < 1e5
    notes = [text.get_text() for text in ax.texts]
    assert any("p0.5-p99.5" in note and "clipped" in note for note in notes)
    assert any("x p0.5-p99.5" in note for note in notes)
    assert any("y p0.5-p99.5" in note for note in notes)
    assert ax.collections
    plt.close(captured[0])


def test_est_dv_plot_ratio_panel_wedge_and_labels(tmp_path, monkeypatch):
    from matplotlib import pyplot as plt

    dv_est = float(
        postprocess_lib.estimate_dv_ms(CH_BASE[None, :], TG_BASE[None, :])[0]
    )
    ratios = np.exp(np.linspace(-0.35, 0.35, 60))
    rows = [
        _success_row(
            case_id,
            "iccm",
            200.0,
            total_dv=float(dv_est / ratio),
            final_rp=6900e3,
        )
        for case_id, ratio in enumerate(ratios, start=1)
    ]
    path = _write_wide_csv(tmp_path / "est_dv.csv", rows)
    table = postprocess_lib.load_wide_runs(path)
    captured = _capture_pdf_pages(monkeypatch)
    postprocess_lib._plot_est_dv_vs_actual(
        table, ["iccm"], tmp_path / "est_dv_vs_actual.pdf"
    )
    assert len(captured) == 1
    fig = captured[0]
    ax_scatter = next(
        ax for ax in fig.axes if "est_dv_go vs actual" in ax.get_title()
    )
    ax_ratio = next(
        ax for ax in fig.axes if "log ratio distribution" in ax.get_title()
    )

    assert ax_scatter.get_xscale() == "linear"
    assert ax_scatter.get_yscale() == "linear"
    assert len(ax_scatter.collections) >= 2  # hexbin + wedge fill
    legend = ax_scatter.get_legend()
    assert legend is not None
    legend_labels = [text.get_text() for text in legend.get_texts()]
    assert any("Ideal" in label for label in legend_labels)
    expected_gsd = float(np.exp(np.std(np.log(ratios))))
    wedge_labels = [label for label in legend_labels if "GSD" in label]
    assert len(wedge_labels) == 1
    assert f"GSD={expected_gsd:.2f}" in wedge_labels[0]
    assert r"\sigma_{\ln}" in wedge_labels[0]
    assert "sigma_g" not in wedge_labels[0]
    scatter_notes = [text.get_text() for text in ax_scatter.texts]
    assert any("GSD=" in note for note in scatter_notes)
    assert any(
        "p0.5-p99.5" in note and "outside view" in note
        for note in scatter_notes
    )

    # Ratio panel is a linear histogram of ln(ratio), not a log axis.
    assert ax_ratio.get_xscale() == "linear"
    assert "ln(" in ax_ratio.get_xlabel()
    assert "Frequency" in ax_ratio.get_ylabel()
    assert len(ax_ratio.patches) > 0
    ratio_legend = ax_ratio.get_legend()
    assert ratio_legend is not None
    ratio_labels = [text.get_text() for text in ratio_legend.get_texts()]
    assert any("Normal fit" in label for label in ratio_labels)
    assert len(ax_ratio.lines) >= 2
    log_lo, log_hi = ax_ratio.get_xlim()
    assert -1.0 < log_lo < log_hi < 1.0
    ratio_notes = [text.get_text() for text in ax_ratio.texts]
    assert any("p0.5-p99.5" in note for note in ratio_notes)
    plt.close(fig)


def test_problem_case_detailed_plot_pdf(tmp_path):
    cart = np.asarray(keplerian_to_cartesian(CH_BASE, MU_EARTH), dtype=float)
    sequence = ImpulseSequence(
        r0=cart[:3],
        v0=cart[3:],
        impulse_times=np.array([1800.0, 5400.0]),
        impulse_vals=np.array([[10.0, 0.0, 0.0], [0.0, -5.0, 0.0]]),
        mu=MU_EARTH,
    )
    simulation = mc.CaseSimulation(
        result=mc.CaseResult(
            status="max_steps",
            failure_reason="final_clf 1e-4",
            converged=False,
            final_clf=1e-4,
            num_steps=2,
        ),
        impulses=sequence,
        clf_values=np.array([0.5, 0.05, 1e-4]),
    )
    output = tmp_path / "problem_iccm_case3.pdf"
    postprocess_lib.plot_problem_case_details(
        simulation,
        CH_BASE,
        TG_BASE,
        law="iccm",
        gamma=200.0,
        output_path=output,
        conv_tol=1e-6,
        n_samples=30,
        case_id=3,
    )
    assert output.exists()
    payload = output.read_bytes()
    assert payload.startswith(b"%PDF-")
    assert len(payload) > 5000


def test_generate_problem_case_figures_selection_and_bounds(
    tmp_path, monkeypatch
):
    path = _write_wide_csv(tmp_path / "wide.csv", _synthetic_rows())
    out_dir = tmp_path / "out"
    table = postprocess_lib.load_wide_runs(path)
    analysis = postprocess_lib.classify_runs(table)
    recorded: list[Path] = []

    def fake_run_detailed(guidance, kep_ch, kep_tg, conv_tol=1e-6, max_steps=50):
        return mc.CaseSimulation(
            result=mc.CaseResult(status="max_steps", converged=False),
            impulses=mc.ImpulseSequence(
                r0=np.zeros(3),
                v0=np.zeros(3),
                impulse_times=np.array([1.0]),
                impulse_vals=np.array([[1.0, 0.0, 0.0]]),
                mu=MU_EARTH,
            ),
            clf_values=np.array([1.0, 0.1]),
        )

    def fake_plot(
        simulation, kep_ch, kep_tg, *, law, gamma, output_path, **kwargs
    ):
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"%PDF-fake")
        recorded.append(output_path)
        return output_path

    monkeypatch.setattr(postprocess_lib, "run_case_detailed", fake_run_detailed)
    monkeypatch.setattr(postprocess_lib, "plot_problem_case_details", fake_plot)
    outputs = postprocess_lib.generate_problem_case_figures(
        table, analysis, out_dir, max_cases=3, max_steps=2
    )
    assert len(outputs) == 3
    assert len(recorded) == 3
    assert len(set(recorded)) == 3
    # Bounded to available categories/rows and never duplicates a row.
    all_outputs = postprocess_lib.generate_problem_case_figures(
        table, analysis, out_dir, max_cases=50, max_steps=2
    )
    assert 0 < len(all_outputs) <= 9
    assert len({p.name for p in all_outputs}) == len(all_outputs)

    # max_cases=0 disables detailed reruns entirely.
    assert (
        postprocess_lib.generate_problem_case_figures(
            table, analysis, out_dir, max_cases=0
        )
        == []
    )


def test_legacy_postprocess_behavior_preserved(tmp_path, postprocess_module):
    path = tmp_path / "legacy.csv"
    _write_legacy_csv(
        path,
        [
            LEGACY_HEADER,
            f"{STATE_CH_CSV},{STATE_TG_CSV},1800.0,33000.0,11,0.3",
            f"{OTHER_CH_CSV},{OTHER_TG_CSV},nan,nan,nan,nan",
            f"{OTHER_CH_CSV},{OTHER_TG_CSV},5000.0,33000.0,5,0.3",
            f"{OTHER_CH_CSV},{OTHER_TG_CSV},1500.0,33000.0,5,1.2",
        ],
    )
    columns, data = postprocess_module.load_runs(path)
    assert columns == postprocess_module.LEGACY_COLUMNS
    assert data.shape == (4, 16)
    valid, mask = postprocess_module.select_valid_runs(columns, data)
    assert mask.tolist() == [True, False, False, False]
    assert valid.shape == (1, 16)
    assert valid[0, 12] == pytest.approx(1800.0)

    extended = tmp_path / "extended.csv"
    _write_legacy_csv(
        extended,
        [
            LEGACY_HEADER + ",converged,final_clf",
            f"{STATE_CH_CSV},{STATE_TG_CSV},1800.0,33000.0,11,0.3,1,4e-8",
            f"{STATE_CH_CSV},{STATE_TG_CSV},nan,nan,nan,nan,0,nan",
        ],
    )
    columns_ext, data_ext = postprocess_module.load_runs(extended)
    assert columns_ext == postprocess_module.EXTENDED_COLUMNS
    assert data_ext.shape == (2, 18)
    valid_ext, mask_ext = postprocess_module.select_valid_runs(
        columns_ext, data_ext
    )
    assert mask_ext.tolist() == [True, False]
    dv_est = postprocess_module.estimate_dv_ms(
        valid_ext[:, 0:6], valid_ext[:, 6:12]
    )
    assert dv_est.shape == (1,)
    assert np.isfinite(dv_est[0]) and dv_est[0] > 0
    ch_mee_nd = nondimensionalize_elements(
        keplerian_to_mee(jnp.asarray(valid_ext[0, 0:6]))
    )
    tg_mee_nd = nondimensionalize_elements(
        keplerian_to_mee(jnp.asarray(valid_ext[0, 6:12]))
    )
    expected_dv_ms = float(est_dv_go(ch_mee_nd, tg_mee_nd)) * float(LU / TU)
    assert dv_est[0] == pytest.approx(expected_dv_ms, rel=1e-12)

    postprocess_module.main([str(path)])
    results_pdf = tmp_path / "mc_results.pdf"
    est_pdf = tmp_path / "mc_est.pdf"
    assert results_pdf.exists() and est_pdf.exists()
    assert results_pdf.read_bytes().startswith(b"%PDF-")
    assert est_pdf.read_bytes().startswith(b"%PDF-")


def test_estimate_dv_ms_chunk_boundary_consistency():
    n_rows = 2050
    rng = np.random.default_rng(20261231)
    ch = np.tile(CH_BASE, (n_rows, 1))
    tg = np.tile(TG_BASE, (n_rows, 1))
    ch[:, 0] = 7000e3 + rng.uniform(0.0, 800e3, n_rows)
    ch[:, 1] = rng.uniform(0.0, 0.03, n_rows)
    tg[:, 0] = 7000e3 + rng.uniform(0.0, 800e3, n_rows)
    tg[:, 1] = rng.uniform(0.0, 0.03, n_rows)

    dv_est = postprocess_lib.estimate_dv_ms(ch, tg)
    assert dv_est.shape == (n_rows,)
    assert np.all(np.isfinite(dv_est))

    # Check rows around the 2048-row chunk boundary against the scalar
    # repo scaling convention est_dv_go(nd_mee) * LU / TU.
    for index in (0, 2047, 2048, 2049):
        ch_nd = nondimensionalize_elements(
            keplerian_to_mee(jnp.asarray(ch[index]))
        )
        tg_nd = nondimensionalize_elements(
            keplerian_to_mee(jnp.asarray(tg[index]))
        )
        expected = float(est_dv_go(ch_nd, tg_nd)) * float(LU / TU)
        assert dv_est[index] == pytest.approx(expected, rel=1e-12)


def test_parse_args_and_input_path_compatibility(postprocess_module):
    assert postprocess_module.parse_input_path(["runs.csv"]) == Path("runs.csv")
    assert postprocess_module.parse_input_path(["--input", "runs.csv"]) == Path(
        "runs.csv"
    )
    with pytest.raises(SystemExit):
        postprocess_module.parse_input_path([])
    with pytest.raises(SystemExit):
        postprocess_module.parse_input_path(["a.csv", "--input", "b.csv"])

    defaults = postprocess_module.parse_args(["runs.csv"])
    assert defaults.max_problem_cases == 12
    assert defaults.near_tol == pytest.approx(1e-3)
    assert defaults.clf_growth_factor == pytest.approx(1.0)
    assert defaults.huge_dv == pytest.approx(10000.0)
    assert defaults.huge_tof_h == pytest.approx(500.0)
    assert defaults.problem_max_steps == 50
    assert defaults.problem_conv_tol == pytest.approx(1e-6)
    assert defaults.plot_percentiles == pytest.approx((0.5, 99.5))
    custom = postprocess_module.parse_args(
        ["runs.csv", "--plot-percentiles", "1,99"]
    )
    assert custom.plot_percentiles == pytest.approx((1.0, 99.0))
    for bad_percentiles in ("99,1", "abc", "1"):
        with pytest.raises(SystemExit):
            postprocess_module.parse_args(
                ["runs.csv", "--plot-percentiles", bad_percentiles]
            )

    with pytest.raises(SystemExit):
        postprocess_module.parse_args(["runs.csv", "--max-problem-cases", "-1"])
    with pytest.raises(SystemExit):
        postprocess_module.parse_args(["runs.csv", "--near-tol", "0"])
    with pytest.raises(SystemExit):
        postprocess_module.parse_args(
            ["runs.csv", "--near-singular-i-min-deg", "180"]
        )
    with pytest.raises(SystemExit):
        postprocess_module.parse_args(["runs.csv", "--problem-max-steps", "0"])
