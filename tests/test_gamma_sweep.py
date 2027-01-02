"""Tests for the gamma (LM damping) parametric sweep and plots."""

import csv
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, ClassVar

import jax.numpy as jnp
import numpy as np
import pytest

from ilf.converters import cartesian_to_keplerian
from ilf.nondim import MU_EARTH
from ilf.sequence import ImpulseSequence
from ilf.studies import gamma_sweep as gs
from ilf.studies import mc
from ilf.studies.cases import generate_cases, write_cases

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "gamma_sweep.py"
MODULE_PATH = ROOT / "src" / "ilf" / "studies" / "gamma_sweep.py"

CH_BASE = np.array(
    [7100e3, 0.01, np.radians(45.0), 0.50, 1.00, 2.00], dtype=float
)
TG_BASE = np.array(
    [7050e3, 0.012, np.radians(44.5), 0.52, 1.01, 2.20], dtype=float
)


def _load_script() -> Any:
    spec = importlib.util.spec_from_file_location(
        "_gamma_sweep_test_script", SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def gamma_script():
    return _load_script()


def _row(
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
) -> list[Any]:
    if status in ("exception", "nonfinite"):
        result = mc.CaseResult(
            status=status,
            failure_reason=f"{status} reason",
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
            failure_reason="" if converged else "final_clf >= conv_tol",
            max_impulse_dv=total_dv / max(num_steps, 1),
            final_rp=6900e3,
        )
    return mc.build_row(
        CH_BASE,
        TG_BASE,
        result,
        case_id=case_id,
        law=law,
        gamma=gamma,
    )


def _write_wide(path: Path, rows: list[list[Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(mc.WIDE_CSV_COLUMNS)
        writer.writerows(rows)
    return path


def _synthetic_cases(n: int) -> np.ndarray:
    cases = np.tile(
        np.concatenate([[0.0], CH_BASE, TG_BASE]), (n, 1)
    )
    cases[:, 0] = np.arange(1, n + 1, dtype=float)
    cases[:, 1] = 7_000_000.0 + np.arange(1, n + 1, dtype=float)
    return cases


class _FakeEngine:
    """Minimal CampaignEngine double for sweep/resume tests."""

    calls: ClassVar[list[tuple[str, float, int]]] = []

    def __init__(
        self,
        law: str = "iccm",
        gamma: float | None = None,
        *,
        max_steps: int = 50,
        conv_tol: float = 1e-6,
    ) -> None:
        self.law = law
        self.gamma = float(mc.resolve_gamma(law, gamma))
        self.max_steps = int(max_steps)
        self.conv_tol = float(conv_tol)

    def run_case(self, kep_ch, kep_tg) -> mc.CaseResult:
        marker = round(float(kep_ch[0]) - 7_000_000.0)
        type(self).calls.append((self.law, self.gamma, marker))
        return mc.CaseResult(
            total_dv=100.0 + marker + self.gamma / 1000.0,
            total_tof=3600.0 * (marker + 1),
            num_steps=marker + 2,
            initial_lyapunov_value=0.5,
            converged=True,
            final_clf=1e-8,
            status="converged",
            failure_reason="",
            max_impulse_dv=10.0,
            final_rp=6900e3,
        )


def test_default_gamma_grid_exact_and_parsing():
    expected = np.geomspace(5.0, 2000.0, 15)
    grid = gs.default_gamma_grid()
    assert grid.shape == (15,)
    assert np.array_equal(grid, expected)
    assert np.array_equal(gs.GAMMA_GRID, expected)
    assert grid[0] == pytest.approx(5.0)
    assert grid[-1] == pytest.approx(2000.0)
    assert np.all(np.diff(grid) > 0.0)

    assert gs.parse_gammas(None) == expected.tolist()
    assert gs.parse_gammas("5,2000") == [5.0, 2000.0]
    assert gs.parse_gammas("2000 5") == [5.0, 2000.0]
    assert gs.parse_gammas([200.0, 50.0, 200.0]) == [50.0, 200.0]
    for bad in ("", " ", "0", "-5", "nan", "inf", "abc", "5,nan"):
        with pytest.raises(ValueError):
            gs.parse_gammas(bad)
    with pytest.raises(ValueError, match="empty"):
        gs.parse_gammas([])

    assert gs.resolve_laws(None) == ["iccm", "iqlaw", "impilgen"]
    assert gs.resolve_laws("all") == ["iccm", "iqlaw", "impilgen"]
    assert gs.resolve_laws("IQLaw") == ["iqlaw"]
    assert gs.resolve_laws("iqlaw, iccm") == ["iqlaw", "iccm"]
    assert gs.resolve_laws(["impilgen"]) == ["impilgen"]
    with pytest.raises(ValueError, match="Unknown law"):
        gs.resolve_laws("magic")
    with pytest.raises(ValueError, match="No laws"):
        gs.resolve_laws([])


def test_sweep_metadata_gamma_grid_derived_from_supplied_gammas():
    def _meta(gammas):
        return gs.build_sweep_metadata(
            laws=["iccm"],
            gammas=gammas,
            cases_source="cases.csv",
            n_cases_requested=5,
            n_cases_selected=5,
            case_ids=[1, 2, 3, 4, 5],
            max_steps=200,
            conv_tol=1e-6,
        )

    default_meta = _meta(gs.default_gamma_grid())
    assert default_meta["gammas"] == pytest.approx(
        gs.default_gamma_grid().tolist()
    )
    assert default_meta["gamma_grid"] == {
        "spacing": "geomspace",
        "min": 5.0,
        "max": 2000.0,
        "count": 15,
    }

    subset_meta = _meta([5.0, 2000.0])
    assert subset_meta["gamma_grid"] == {
        "spacing": "geomspace",
        "min": 5.0,
        "max": 2000.0,
        "count": 2,
    }

    custom_meta = _meta([5.0, 50.0, 100.0, 200.0, 2000.0])
    assert custom_meta["gamma_grid"] == {
        "spacing": "custom",
        "min": 5.0,
        "max": 2000.0,
        "count": 5,
    }

    single_meta = _meta([42.0])
    assert single_meta["gamma_grid"] == {
        "spacing": "custom",
        "min": 42.0,
        "max": 42.0,
        "count": 1,
    }

    # Metadata consistency invariants for every grid shape.
    for meta in (default_meta, subset_meta, custom_meta, single_meta):
        grid = meta["gamma_grid"]
        assert grid["count"] == len(meta["gammas"])
        assert grid["min"] == pytest.approx(min(meta["gammas"]))
        assert grid["max"] == pytest.approx(max(meta["gammas"]))
        assert grid["spacing"] in ("geomspace", "custom")
        assert meta["runs"][0]["gammas"] == meta["gammas"]


def test_select_sweep_cases_first_n_and_shared_subset(tmp_path):
    cases = generate_cases(6, seed=123)
    selected = gs.select_sweep_cases(cases, 4)
    assert selected.shape == (4, 13)
    np.testing.assert_array_equal(selected, cases[:4])
    np.testing.assert_array_equal(selected[:, 0], [1, 2, 3, 4])

    cases_path = tmp_path / "cases.csv"
    write_cases(cases_path, 6, seed=123)
    np.testing.assert_array_equal(
        gs.select_sweep_cases(cases_path, 4), selected
    )
    assert gs.select_sweep_cases(cases, 500).shape == (6, 13)

    many = _synthetic_cases(600)
    first_500 = gs.select_sweep_cases(many, gs.DEFAULT_N_CASES)
    assert gs.DEFAULT_N_CASES == 500
    assert first_500.shape == (500, 13)
    np.testing.assert_array_equal(first_500, many[:500])
    np.testing.assert_array_equal(first_500[:, 0], np.arange(1, 501))
    with pytest.raises(ValueError, match="n_cases"):
        gs.select_sweep_cases(cases, 0)
    with pytest.raises(ValueError, match="shape"):
        gs.select_sweep_cases(np.zeros((3, 5)), 1)


def test_run_gamma_sweep_resume_keys_no_duplicates_and_metadata(
    tmp_path, monkeypatch
):
    _FakeEngine.calls.clear()
    monkeypatch.setattr(gs, "CampaignEngine", _FakeEngine)
    cases = _synthetic_cases(3)
    output_dir = tmp_path / "sweep"

    run = gs.run_gamma_sweep(
        cases,
        output_dir,
        gammas=[5.0, 2000.0],
        laws="iccm",
        n_cases=3,
        max_steps=200,
        conv_tol=1e-6,
        resume=False,
        verbose=False,
    )
    assert run.laws == ["iccm"]
    assert run.gammas == [5.0, 2000.0]
    assert run.n_cases_requested == 3
    assert run.n_cases_selected == 3
    assert run.case_ids == [1, 2, 3]
    assert run.max_steps == 200
    assert run.conv_tol == pytest.approx(1e-6)

    csv_path = output_dir / "gamma_iccm.csv"
    assert run.csv_paths["iccm"] == csv_path
    assert csv_path.exists()
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == ",".join(mc.WIDE_CSV_COLUMNS)
    assert len(lines) == 1 + 6
    rows = list(csv.DictReader(lines))
    keys = [
        (int(row["case_id"]), row["law"], float(row["gamma"]))
        for row in rows
    ]
    assert len(keys) == len(set(keys)) == 6
    assert [key for key in keys if key[2] == 5.0] == [
        (1, "iccm", 5.0),
        (2, "iccm", 5.0),
        (3, "iccm", 5.0),
    ]
    assert all(row["status"] == "converged" for row in rows)
    assert len(_FakeEngine.calls) == 6

    log_path = output_dir / "gamma_iccm.log"
    assert log_path.exists()
    log_text = log_path.read_text(encoding="utf-8")
    assert "gamma=5.0" in log_text
    assert "gamma=2000.0" in log_text
    assert "completed" in log_text

    metadata = json.loads(
        (output_dir / "metadata.json").read_text(encoding="utf-8")
    )
    assert metadata["laws"] == ["iccm"]
    assert metadata["gammas"] == [5.0, 2000.0]
    assert metadata["case_ids"] == [1, 2, 3]
    assert metadata["n_cases_selected"] == 3
    assert metadata["max_steps"] == 200
    assert metadata["conv_tol"] == pytest.approx(1e-6)
    assert metadata["main_mc_max_steps"] == 50
    assert "max_steps=200" in metadata["max_steps_note"]
    assert "50" in metadata["max_steps_note"]
    assert metadata["default_gammas"] == {
        "iccm": 200.0,
        "iqlaw": 100.0,
        "impilgen": 50.0,
    }
    assert metadata["gamma_grid"] == {
        "spacing": "geomspace",
        "min": 5.0,
        "max": 2000.0,
        "count": 2,
    }
    assert len(metadata["runs"]) == 1
    assert metadata["runs"][0]["gammas"] == [5.0, 2000.0]
    assert metadata["runs"][0]["resume"] is False

    def _metadata() -> dict[str, Any]:
        return json.loads(
            (output_dir / "metadata.json").read_text(encoding="utf-8")
        )

    # Resume no-op: nothing runs, no rows appended, history preserved.
    _FakeEngine.calls.clear()
    resumed = gs.run_gamma_sweep(
        cases,
        output_dir,
        gammas=[5.0, 2000.0],
        laws="iccm",
        n_cases=3,
        max_steps=200,
        resume=True,
        verbose=False,
    )
    assert _FakeEngine.calls == []
    assert all(
        summary.n_written == 0 and summary.n_skipped == 3
        for summary in resumed.summaries
    )
    assert len(csv_path.read_text(encoding="utf-8").splitlines()) == 7
    resumed_meta = _metadata()
    assert resumed_meta["gammas"] == [5.0, 2000.0]
    assert resumed_meta["case_ids"] == [1, 2, 3]
    assert len(resumed_meta["runs"]) == 2

    # Resume with a new gamma appends only that gamma's rows and merges
    # metadata (laws/gammas/case ids preserved, run history extended).
    _FakeEngine.calls.clear()
    added = gs.run_gamma_sweep(
        cases,
        output_dir,
        gammas=[100.0],
        laws="iccm",
        n_cases=3,
        resume=True,
        verbose=False,
    )
    assert len(_FakeEngine.calls) == 3
    assert added.summaries[0].n_written == 3
    rows_after = list(
        csv.DictReader(csv_path.read_text(encoding="utf-8").splitlines())
    )
    assert len(rows_after) == 9
    keys_after = [
        (int(row["case_id"]), row["law"], float(row["gamma"]))
        for row in rows_after
    ]
    assert len(keys_after) == len(set(keys_after))
    added_meta = _metadata()
    assert added_meta["gammas"] == [5.0, 100.0, 2000.0]
    assert added_meta["case_ids"] == [1, 2, 3]
    assert added_meta["n_cases_selected"] == 3
    assert added_meta["gamma_grid"] == {
        "spacing": "geomspace",
        "min": 5.0,
        "max": 2000.0,
        "count": 3,
    }
    assert len(added_meta["runs"]) == 3
    assert added_meta["runs"][-1]["gammas"] == [100.0]
    assert added_meta["runs"][-1]["resume"] is True

    # Resume with a case subset skips completed keys without duplicating and
    # preserves the superset metadata.
    _FakeEngine.calls.clear()
    subset = gs.run_gamma_sweep(
        cases,
        output_dir,
        gammas=[5.0],
        laws="iccm",
        n_cases=2,
        resume=True,
        verbose=False,
    )
    assert _FakeEngine.calls == []
    assert subset.summaries[0].n_written == 0
    assert subset.summaries[0].n_skipped == 2
    assert len(csv_path.read_text(encoding="utf-8").splitlines()) == 10
    subset_meta = _metadata()
    assert subset_meta["gammas"] == [5.0, 100.0, 2000.0]
    assert subset_meta["case_ids"] == [1, 2, 3]
    assert subset_meta["n_cases_requested"] == 3
    assert subset_meta["n_cases_selected"] == 3
    assert len(subset_meta["runs"]) == 4

    # Without --resume the first gamma overwrites the per-law CSV and log.
    gs.run_gamma_sweep(
        cases,
        output_dir,
        gammas=[5.0],
        laws="iccm",
        n_cases=2,
        resume=False,
        verbose=False,
    )
    assert len(csv_path.read_text(encoding="utf-8").splitlines()) == 3
    log_after = log_path.read_text(encoding="utf-8")
    assert "gamma=2000.0" not in log_after
    assert "gamma=100.0" not in log_after
    assert "gamma=5.0" in log_after
    assert log_after.count("Gamma sweep law=iccm gammas=") == 1
    fresh_meta = _metadata()
    assert fresh_meta["gammas"] == [5.0]
    assert fresh_meta["case_ids"] == [1, 2]
    assert fresh_meta["n_cases_selected"] == 2
    assert len(fresh_meta["runs"]) == 1

    # "all" laws writes one checkpoint per law.
    all_dir = tmp_path / "all_laws"
    run_all = gs.run_gamma_sweep(
        cases,
        all_dir,
        gammas=[50.0],
        laws="all",
        n_cases=2,
        verbose=False,
    )
    assert run_all.laws == ["iccm", "iqlaw", "impilgen"]
    for law_key in run_all.laws:
        path = all_dir / f"gamma_{law_key}.csv"
        assert path.exists()
        assert len(path.read_text(encoding="utf-8").splitlines()) == 3


def _aggregation_rows(tmp_path: Path) -> list[list[Any]]:
    iccm_rows = [
        _row(1, "iccm", 5.0, total_dv=1000.0, total_tof=7200.0, num_steps=4),
        _row(2, "iccm", 5.0, total_dv=2000.0, total_tof=14400.0, num_steps=8),
        _row(
            3,
            "iccm",
            5.0,
            status="max_steps",
            total_dv=1500.0,
            total_tof=36000.0,
            num_steps=50,
            final_clf=1e-3,
        ),
        _row(4, "iccm", 5.0, status="exception"),
        _row(
            1,
            "iccm",
            2000.0,
            status="max_steps",
            total_dv=3000.0,
            total_tof=7200.0,
            num_steps=50,
            final_clf=1e-3,
        ),
        _row(2, "iccm", 2000.0, total_dv=4000.0, total_tof=28800.0, num_steps=16),
        _row(3, "iccm", 2000.0, status="nonfinite"),
        _row(4, "iccm", 2000.0, status="exception"),
    ]
    impilgen_rows = [
        _row(1, "impilgen", 50.0, status="exception"),
        _row(2, "impilgen", 50.0, status="nonfinite"),
        _row(
            3,
            "impilgen",
            50.0,
            status="max_steps",
            total_dv=500.0,
            total_tof=3600.0,
            num_steps=50,
            final_clf=0.2,
        ),
    ]
    _write_wide(tmp_path / "gamma_iccm.csv", iccm_rows)
    _write_wide(tmp_path / "gamma_impilgen.csv", impilgen_rows)
    return [*iccm_rows, *impilgen_rows]


def test_aggregate_gamma_rows_synthetic_statuses_and_empty(tmp_path):
    _aggregation_rows(tmp_path)
    table = gs.load_gamma_runs(
        [tmp_path / "gamma_iccm.csv", tmp_path / "gamma_impilgen.csv"]
    )
    assert table.n == 11
    assert table.columns == mc.WIDE_CSV_COLUMNS

    rows = gs.aggregate_gamma_rows(
        table, max_steps=200, conv_tol=1e-6
    )
    assert [row["law"] for row in rows] == [
        "iccm",
        "iccm",
        "impilgen",
    ]
    assert [row["gamma"] for row in rows] == [5.0, 2000.0, 50.0]

    iccm_low = rows[0]
    assert iccm_low["n_total"] == 4
    assert iccm_low["n_converged"] == 2
    assert iccm_low["n_max_steps"] == 1
    assert iccm_low["n_nonfinite"] == 0
    assert iccm_low["n_exception"] == 1
    assert iccm_low["n_other_status"] == 0
    assert iccm_low["success_rate"] == pytest.approx(0.5)
    assert iccm_low["conv_total_dv_median_ms"] == pytest.approx(1500.0)
    assert iccm_low["conv_total_dv_mean_ms"] == pytest.approx(1500.0)
    assert iccm_low["conv_total_dv_q25_ms"] == pytest.approx(1250.0)
    assert iccm_low["conv_total_dv_q75_ms"] == pytest.approx(1750.0)
    assert iccm_low["conv_total_tof_median_h"] == pytest.approx(3.0)
    assert iccm_low["conv_total_tof_mean_h"] == pytest.approx(3.0)
    assert iccm_low["conv_total_tof_q25_h"] == pytest.approx(2.5)
    assert iccm_low["conv_total_tof_q75_h"] == pytest.approx(3.5)
    assert iccm_low["conv_num_steps_median"] == pytest.approx(6.0)
    assert iccm_low["conv_num_steps_mean"] == pytest.approx(6.0)
    assert iccm_low["conv_num_steps_q25"] == pytest.approx(5.0)
    assert iccm_low["conv_num_steps_q75"] == pytest.approx(7.0)
    assert iccm_low["max_steps"] == 200
    assert iccm_low["conv_tol"] == pytest.approx(1e-6)

    iccm_high = rows[1]
    assert iccm_high["n_total"] == 4
    assert iccm_high["n_converged"] == 1
    assert iccm_high["n_max_steps"] == 1
    assert iccm_high["n_nonfinite"] == 1
    assert iccm_high["n_exception"] == 1
    assert iccm_high["success_rate"] == pytest.approx(0.25)
    assert iccm_high["conv_total_dv_median_ms"] == pytest.approx(4000.0)
    assert iccm_high["conv_total_tof_median_h"] == pytest.approx(8.0)
    assert iccm_high["conv_num_steps_median"] == pytest.approx(16.0)

    all_failed = rows[2]
    assert all_failed["n_total"] == 3
    assert all_failed["n_converged"] == 0
    assert all_failed["n_max_steps"] == 1
    assert all_failed["n_nonfinite"] == 1
    assert all_failed["n_exception"] == 1
    assert all_failed["success_rate"] == pytest.approx(0.0)
    for column in (
        "conv_total_dv_median_ms",
        "conv_total_dv_mean_ms",
        "conv_total_dv_q25_ms",
        "conv_total_dv_q75_ms",
        "conv_total_tof_median_h",
        "conv_total_tof_mean_h",
        "conv_total_tof_q25_h",
        "conv_total_tof_q75_h",
        "conv_num_steps_median",
        "conv_num_steps_mean",
        "conv_num_steps_q25",
        "conv_num_steps_q75",
    ):
        assert math.isnan(all_failed[column]), column

    summary_csv = gs.write_summary_csv(rows, tmp_path / "summary.csv")
    parsed = list(
        csv.DictReader(summary_csv.read_text(encoding="utf-8").splitlines())
    )
    assert list(parsed[0].keys()) == gs.SUMMARY_COLUMNS
    assert len(parsed) == 3
    assert parsed[0]["law"] == "iccm"
    assert float(parsed[0]["gamma"]) == pytest.approx(5.0)
    assert float(parsed[0]["n_total"]) == 4.0
    assert float(parsed[0]["success_rate"]) == pytest.approx(0.5)
    assert float(parsed[0]["conv_total_dv_median_ms"]) == pytest.approx(1500.0)
    assert float(parsed[0]["max_steps"]) == 200.0
    assert float(parsed[2]["success_rate"]) == pytest.approx(0.0)
    assert math.isnan(float(parsed[2]["conv_total_dv_median_ms"]))

    text = gs.format_summary_text(
        rows, max_steps=200, conv_tol=1e-6
    )
    assert "max_steps=200" in text
    assert "max_steps=50" in text
    assert "[iccm] gamma=5" in text
    assert "[impilgen]" in text
    assert "n/a" in text
    assert "slide" not in text.lower()

    empty = gs.load_gamma_runs([])
    assert empty.n == 0
    assert empty.columns == mc.WIDE_CSV_COLUMNS
    assert gs.aggregate_gamma_rows(empty) == []
    empty_summary = gs.write_summary_csv([], tmp_path / "empty.csv")
    assert empty_summary.read_text(encoding="utf-8").splitlines() == [
        ",".join(gs.SUMMARY_COLUMNS)
    ]
    empty_text = gs.format_summary_text([], max_steps=200, conv_tol=1e-6)
    assert "No gamma sweep rows found" in empty_text


def test_eta_ratios_per_case_median_fallback_and_zero(tmp_path):
    rows = [
        # IQLaw case 1: median dv=200, median ToF=2 h.
        _row(1, "iqlaw", 5.0, total_dv=100.0, total_tof=3600.0),
        _row(1, "iqlaw", 100.0, total_dv=200.0, total_tof=7200.0),
        _row(1, "iqlaw", 2000.0, total_dv=400.0, total_tof=14400.0),
        # IQLaw case 2: gamma 100 did not converge and is excluded.
        _row(2, "iqlaw", 5.0, total_dv=300.0, total_tof=3600.0),
        _row(
            2,
            "iqlaw",
            100.0,
            status="max_steps",
            total_dv=500.0,
            total_tof=7200.0,
            final_clf=1e-3,
        ),
        _row(2, "iqlaw", 2000.0, total_dv=600.0, total_tof=10800.0),
        # IQLaw case 3: no converged rows; default gamma fallback reference.
        _row(
            3,
            "iqlaw",
            100.0,
            status="max_steps",
            total_dv=1000.0,
            total_tof=7200.0,
            final_clf=1e-2,
        ),
        # IQLaw case 4: zero delta-v -> dv reference/ratios unavailable.
        _row(4, "iqlaw", 5.0, total_dv=0.0, total_tof=3600.0),
        _row(4, "iqlaw", 100.0, total_dv=0.0, total_tof=7200.0),
        _row(4, "iqlaw", 2000.0, total_dv=0.0, total_tof=14400.0),
        # ICCM case 1 is independent of IQLaw case 1.
        _row(1, "iccm", 5.0, total_dv=1000.0, total_tof=7200.0),
        _row(1, "iccm", 100.0, total_dv=500.0, total_tof=3600.0),
        _row(1, "iccm", 2000.0, total_dv=250.0, total_tof=1800.0),
    ]
    path = _write_wide(tmp_path / "gamma_mixed.csv", rows)
    table = gs.load_gamma_runs([path])
    ratios = gs.compute_eta_ratios(table)

    by_key = {}
    for index in range(table.n):
        key = (
            str(table.law[index]),
            round(float(table.numeric("case_id")[index])),
            float(table.numeric("gamma")[index]),
        )
        by_key[key] = index

    # Case 1 IQLaw: median reference and ratios.
    for gamma, expected in ((5.0, 0.5), (100.0, 1.0), (2000.0, 2.0)):
        idx = by_key[("iqlaw", 1, gamma)]
        assert ratios.dv_reference[idx] == pytest.approx(200.0)
        assert ratios.tof_reference[idx] == pytest.approx(2.0)
        assert ratios.dv_ratio[idx] == pytest.approx(expected)
        assert ratios.tof_ratio[idx] == pytest.approx(expected)

    # Case 2 IQLaw: median across converged gammas only.
    idx_low = by_key[("iqlaw", 2, 5.0)]
    idx_mid = by_key[("iqlaw", 2, 100.0)]
    idx_high = by_key[("iqlaw", 2, 2000.0)]
    assert ratios.dv_reference[idx_mid] == pytest.approx(450.0)
    assert ratios.tof_reference[idx_mid] == pytest.approx(2.0)
    assert math.isnan(ratios.dv_ratio[idx_mid])
    assert math.isnan(ratios.tof_ratio[idx_mid])
    assert ratios.dv_ratio[idx_low] == pytest.approx(2.0 / 3.0)
    assert ratios.tof_ratio[idx_low] == pytest.approx(0.5)
    assert ratios.dv_ratio[idx_high] == pytest.approx(4.0 / 3.0)
    assert ratios.tof_ratio[idx_high] == pytest.approx(1.5)

    # Case 3 IQLaw: no converged rows; fallback to default gamma 100.
    idx_fallback = by_key[("iqlaw", 3, 100.0)]
    assert ratios.dv_reference[idx_fallback] == pytest.approx(1000.0)
    assert ratios.tof_reference[idx_fallback] == pytest.approx(2.0)
    assert math.isnan(ratios.dv_ratio[idx_fallback])
    assert math.isnan(ratios.tof_ratio[idx_fallback])

    # Case 4 IQLaw: zero delta-v invalidates dv ratios only.
    for gamma, expected in ((5.0, 0.5), (100.0, 1.0), (2000.0, 2.0)):
        idx = by_key[("iqlaw", 4, gamma)]
        assert ratios.tof_ratio[idx] == pytest.approx(expected)
        assert math.isnan(ratios.dv_reference[idx])
        assert math.isnan(ratios.dv_ratio[idx])

    # ICCM case 1 references are computed per law, not shared with IQLaw.
    for gamma, expected in ((5.0, 2.0), (100.0, 1.0), (2000.0, 0.5)):
        idx = by_key[("iccm", 1, gamma)]
        assert ratios.dv_reference[idx] == pytest.approx(500.0)
        assert ratios.tof_reference[idx] == pytest.approx(1.0)
        assert ratios.dv_ratio[idx] == pytest.approx(expected)
        assert ratios.tof_ratio[idx] == pytest.approx(expected)

    no_fallback = gs.compute_eta_ratios(
        table, fallback_default_gamma=False
    )
    assert math.isnan(no_fallback.dv_reference[idx_fallback])
    assert math.isnan(no_fallback.tof_reference[idx_fallback])
    assert math.isnan(no_fallback.tof_ratio[idx_fallback])

    empty = gs.compute_eta_ratios(gs.load_gamma_runs([]))
    assert empty.tof_ratio.shape == (0,)
    assert empty.dv_ratio.shape == (0,)
    assert empty.tof_reference.shape == (0,)
    assert empty.dv_reference.shape == (0,)


def _plot_synthetic_output_dir(tmp_path: Path) -> Path:
    output_dir = tmp_path / "gamma_out"
    output_dir.mkdir(parents=True, exist_ok=True)
    iccm_rows: list[list[Any]] = []
    for gamma_index, gamma in enumerate((5.0, 50.0, 200.0, 2000.0)):
        for case_id in range(1, 9):
            code = (case_id + gamma_index) % 7
            if code == 0:
                iccm_rows.append(
                    _row(
                        case_id,
                        "iccm",
                        gamma,
                        status="max_steps",
                        total_dv=2000.0 + 50.0 * case_id + gamma_index,
                        total_tof=3600.0 * (8.0 + case_id),
                        num_steps=200,
                        final_clf=1e-3,
                    )
                )
            elif code == 4:
                iccm_rows.append(
                    _row(case_id, "iccm", gamma, status="exception")
                )
            else:
                iccm_rows.append(
                    _row(
                        case_id,
                        "iccm",
                        gamma,
                        total_dv=1200.0 + 80.0 * case_id - 10.0 * gamma_index,
                        total_tof=3600.0 * (2.0 + 0.4 * case_id + 0.05 * gamma_index),
                        num_steps=4 + case_id + gamma_index,
                    )
                )
    iqlaw_rows: list[list[Any]] = []
    for gamma_index, gamma in enumerate((5.0, 100.0, 2000.0)):
        for case_id in range(1, 7):
            if (case_id + gamma_index) % 5 == 0:
                iqlaw_rows.append(
                    _row(case_id, "iqlaw", gamma, status="nonfinite")
                )
            else:
                iqlaw_rows.append(
                    _row(
                        case_id,
                        "iqlaw",
                        gamma,
                        total_dv=1000.0 + 60.0 * case_id + 20.0 * gamma_index,
                        total_tof=3600.0 * (1.5 + 0.3 * case_id + 0.1 * gamma_index),
                        num_steps=3 + case_id + gamma_index,
                    )
                )
    impilgen_rows: list[list[Any]] = []
    for gamma in (5.0, 50.0):
        for case_id in (1, 2):
            impilgen_rows.append(
                _row(
                    case_id,
                    "impilgen",
                    gamma,
                    status="exception" if case_id == 1 else "nonfinite",
                )
            )
    _write_wide(output_dir / "gamma_iccm.csv", iccm_rows)
    _write_wide(output_dir / "gamma_iqlaw.csv", iqlaw_rows)
    _write_wide(output_dir / "gamma_impilgen.csv", impilgen_rows)
    metadata = gs.build_sweep_metadata(
        laws=["iccm", "iqlaw", "impilgen"],
        gammas=[5.0, 50.0, 100.0, 200.0, 2000.0],
        cases_source="synthetic.csv",
        n_cases_requested=8,
        n_cases_selected=8,
        case_ids=list(range(1, 9)),
        max_steps=200,
        conv_tol=1e-6,
    )
    gs.write_sweep_metadata(gs.metadata_path_for(output_dir), metadata)
    return output_dir


def test_postprocess_gamma_sweep_summary_and_headless_pdfs(tmp_path):
    output_dir = _plot_synthetic_output_dir(tmp_path)
    result = gs.postprocess_gamma_sweep(output_dir)

    assert result.table.n == 32 + 18 + 4
    assert len(result.summary_rows) == 4 + 3 + 2
    assert result.metadata is not None
    assert result.metadata["max_steps"] == 200

    assert result.summary_csv_path.exists()
    assert result.summary_txt_path.exists()
    summary_text = result.summary_txt_path.read_text(encoding="utf-8")
    assert "max_steps=200" in summary_text
    assert "max_steps=50" in summary_text
    assert "[impilgen]" in summary_text
    assert "No gamma sweep rows found" not in summary_text
    parsed = list(
        csv.DictReader(
            result.summary_csv_path.read_text(encoding="utf-8").splitlines()
        )
    )
    assert list(parsed[0].keys()) == gs.SUMMARY_COLUMNS
    assert len(parsed) == 9
    impilgen_rows = [row for row in parsed if row["law"] == "impilgen"]
    assert len(impilgen_rows) == 2
    assert all(float(row["n_converged"]) == 0.0 for row in impilgen_rows)
    assert all(
        math.isnan(float(row["conv_total_dv_median_ms"]))
        for row in impilgen_rows
    )

    assert result.ratios.tof_ratio.shape == (result.table.n,)
    iccm_converged = (
        (result.table.law == "iccm")
        & (result.table.status == "converged")
    )
    assert np.all(np.isfinite(result.ratios.tof_ratio[iccm_converged]))
    assert np.all(np.isfinite(result.ratios.dv_ratio[iccm_converged]))
    impilgen_mask = result.table.law == "impilgen"
    assert np.all(np.isnan(result.ratios.tof_ratio[impilgen_mask]))

    expected_suffixes = (
        "eta_tof",
        "eta_dv",
        "eta_ratios",
        "dv_tof_scatter",
        "success",
        "eta",
    )
    for law_key in ("iccm", "iqlaw", "impilgen"):
        for suffix in expected_suffixes:
            path = output_dir / f"gamma_{law_key}_{suffix}.pdf"
            assert path.exists(), path
            payload = path.read_bytes()
            assert payload.startswith(b"%PDF-"), path
            assert len(payload) > 1000, path
    assert len(result.plot_paths) == 3 * len(expected_suffixes)

    # Empty output directory postprocesses without crashing.
    empty_result = gs.postprocess_gamma_sweep(
        tmp_path / "empty_out", max_steps=200, conv_tol=1e-6
    )
    assert empty_result.table.n == 0
    assert empty_result.summary_rows == []
    assert empty_result.plot_paths == []
    assert empty_result.summary_csv_path.exists()
    assert (
        "No gamma sweep rows found"
        in empty_result.summary_txt_path.read_text(encoding="utf-8")
    )

    # Degenerate single-point plot generation stays valid.
    single_dir = tmp_path / "single_out"
    _write_wide(
        single_dir / "gamma_iccm.csv",
        [_row(1, "iccm", 5.0)],
    )
    single_result = gs.postprocess_gamma_sweep(
        single_dir, max_steps=200, conv_tol=1e-6
    )
    assert len(single_result.plot_paths) == len(expected_suffixes)
    for path in single_result.plot_paths:
        payload = path.read_bytes()
        assert payload.startswith(b"%PDF-"), path
        assert len(payload) > 1000, path


def test_gamma_metric_stats_and_plot_builders():
    gammas = np.array([5.0, 5.0, 5.0, 2000.0, 2000.0])
    values = np.array([1.0, 2.0, 6.0, 10.0, 14.0])
    xs, stats = gs.gamma_metric_stats(gammas, values)
    np.testing.assert_array_equal(xs, [5.0, 2000.0])
    np.testing.assert_allclose(stats["median"], [2.0, 12.0])
    np.testing.assert_allclose(stats["q25"], [1.5, 11.0])
    np.testing.assert_allclose(stats["q75"], [4.0, 13.0])
    np.testing.assert_allclose(stats["count"], [3.0, 2.0])
    with pytest.raises(ValueError, match="same shape"):
        gs.gamma_metric_stats(np.array([1.0]), np.array([1.0, 2.0]))

    empty_x, empty_stats = gs.gamma_metric_stats(
        np.array([np.nan, 0.0]), np.array([1.0, 2.0])
    )
    assert empty_x.size == 0
    assert empty_stats["median"].size == 0

    fig = gs.build_metric_hist_figure(
        "iccm", gammas, values, ylabel="Metric"
    )
    assert fig.axes
    import matplotlib.pyplot as plt

    plt.close(fig)

    fig_ratio = gs.build_ratio_hist_figure(
        "iccm", gammas, values / 2.0, values / 4.0
    )
    assert len(fig_ratio.axes) >= 2
    plt.close(fig_ratio)

    fig_scatter = gs.build_dv_scatter_figure("iccm", gammas, values, values)
    assert fig_scatter.axes
    plt.close(fig_scatter)

    fig_success = gs.build_success_figure(
        "iccm",
        [
            {
                "gamma": 5.0,
                "success_rate": 0.5,
                "n_converged": 1,
                "n_total": 2,
            },
            {
                "gamma": 2000.0,
                "success_rate": 1.0,
                "n_converged": 2,
                "n_total": 2,
            },
        ],
    )
    assert fig_success.axes
    plt.close(fig_success)

    fig_empty = gs.build_success_figure("iccm", [])
    assert fig_empty.axes
    plt.close(fig_empty)


def test_gamma_plot_builders_robust_bounds_clipping_and_log():
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(0)
    gammas = np.geomspace(5.0, 2000.0, 1000)
    values = 10.0 + rng.normal(0.0, 1.0, 1000).clip(-2.0, 2.0)
    values[-1] = 1e6
    fig = gs.build_metric_hist_figure(
        "iccm", gammas, values, ylabel="Metric", log_y=False
    )
    ax = fig.axes[0]
    assert ax.get_ylim()[1] < 1e5
    notes = [text.get_text() for text in ax.texts]
    assert any(
        "p0.5-p99.5" in note and "clipped" in note for note in notes
    )
    plt.close(fig)

    fig_custom = gs.build_metric_hist_figure(
        "iccm",
        gammas,
        values,
        ylabel="Metric",
        log_y=False,
        percentiles=(1.0, 99.0),
    )
    notes_custom = [text.get_text() for text in fig_custom.axes[0].texts]
    assert any("p1-p99" in note for note in notes_custom)
    plt.close(fig_custom)

    positive = np.geomspace(1.0, 1000.0, 1000)
    positive[-1] = 1e9
    fig_log = gs.build_metric_hist_figure(
        "iccm", gammas, positive, ylabel="Metric", log_y=True
    )
    ax_log = fig_log.axes[0]
    assert ax_log.get_yscale() == "log"
    assert ax_log.get_ylim()[0] > 0.0
    assert ax_log.get_ylim()[1] < 1e7
    plt.close(fig_log)


def test_safe_final_rp_matches_impulse_states_and_empty_fallback():
    radius = 7100e3
    r0 = np.array([radius, 0.0, 0.0])
    v0 = np.array([0.0, np.sqrt(MU_EARTH / radius), 0.0])
    times = np.array([600.0, 1500.0, 2600.0])
    vals = np.array(
        [[0.5, 0.0, 0.0], [0.0, 0.4, 0.0], [0.2, 0.1, 0.0]]
    )
    sequence = ImpulseSequence(
        r0=jnp.asarray(r0),
        v0=jnp.asarray(v0),
        impulse_times=jnp.asarray(times),
        impulse_vals=jnp.asarray(vals),
        mu=MU_EARTH,
    )
    positions, velocities = sequence.pos_vel_at_impulses
    final_cart = jnp.concatenate([positions[-1], velocities[-1]])
    final_kep = np.asarray(
        cartesian_to_keplerian(final_cart, MU_EARTH), dtype=float
    )
    expected_rp = float(final_kep[0] * (1.0 - final_kep[1]))
    assert mc._safe_final_rp(sequence, CH_BASE) == pytest.approx(
        expected_rp, rel=1e-12, abs=1e-6
    )

    empty = ImpulseSequence(
        r0=jnp.asarray(r0),
        v0=jnp.asarray(v0),
        impulse_times=jnp.zeros(0),
        impulse_vals=jnp.zeros((0, 3)),
        mu=MU_EARTH,
    )
    expected_empty = CH_BASE[0] * (1.0 - CH_BASE[1])
    assert mc._safe_final_rp(empty, CH_BASE) == pytest.approx(
        expected_empty
    )


def test_cli_parsing_help_and_source_checks(gamma_script, capsys, tmp_path):
    defaults = gamma_script.parse_args([])
    assert defaults.law == "all"
    assert defaults.cases == Path("results/cases_wide_10000.csv")
    assert defaults.n_cases == 500
    assert defaults.gammas == gs.default_gamma_grid().tolist()
    assert defaults.max_steps == 200
    assert defaults.conv_tol == pytest.approx(1e-6)
    assert defaults.output_dir == Path("results/mc_gamma")
    assert defaults.resume is False
    assert defaults.postprocess_only is False
    assert defaults.plot_percentiles == (0.5, 99.5)
    assert defaults.max_steps_provided is False
    assert defaults.conv_tol_provided is False

    custom_pct = gamma_script.parse_args(
        ["--plot-percentiles", "1,99"]
    )
    assert custom_pct.plot_percentiles == (1.0, 99.0)
    for bad_pct in ("99,1", "abc", "1"):
        with pytest.raises(SystemExit):
            gamma_script.parse_args(["--plot-percentiles", bad_pct])

    parsed = gamma_script.parse_args(
        [
            "--law",
            "IQLaw",
            "--n-cases",
            "3",
            "--gammas",
            "5,2000",
            "--max-steps",
            "50",
            "--conv-tol",
            "1e-5",
            "--output-dir",
            str(tmp_path / "out"),
            "--resume",
            "--postprocess-only",
        ]
    )
    assert parsed.law == "iqlaw"
    assert parsed.n_cases == 3
    assert parsed.gammas == [5.0, 2000.0]
    assert parsed.max_steps == 50
    assert parsed.conv_tol == pytest.approx(1e-5)
    assert parsed.output_dir == tmp_path / "out"
    assert parsed.resume is True
    assert parsed.postprocess_only is True
    assert parsed.max_steps_provided is True
    assert parsed.conv_tol_provided is True

    explicit_eq = gamma_script.parse_args(
        ["--max-steps=50", "--conv-tol=1e-5"]
    )
    assert explicit_eq.max_steps_provided is True
    assert explicit_eq.conv_tol_provided is True

    for bad_args in (
        ["--law", "magic"],
        ["--n-cases", "0"],
        ["--max-steps", "0"],
        ["--conv-tol", "0"],
        ["--conv-tol", "nan"],
        ["--gammas", "0"],
        ["--gammas", ""],
        ["--gammas", "abc"],
    ):
        with pytest.raises(SystemExit):
            gamma_script.parse_args(bad_args)

    with pytest.raises(SystemExit) as exc_info:
        gamma_script.parse_args(["--help"])
    assert exc_info.value.code == 0
    help_text = capsys.readouterr().out
    assert "--gammas" in help_text
    assert "--postprocess-only" in help_text
    assert "--n-cases" in help_text
    assert "--plot-percentiles" in help_text

    # Postprocess-only CLI path does not require the cases CSV to exist.
    post_dir = tmp_path / "post_only"
    _write_wide(post_dir / "gamma_iccm.csv", [_row(1, "iccm", 5.0)])
    result = gamma_script.main(
        [
            "--postprocess-only",
            "--law",
            "iccm",
            "--output-dir",
            str(post_dir),
        ]
    )
    assert result.summary_csv_path.exists()
    assert result.table.n == 1

    with pytest.raises(SystemExit) as missing_exit:
        gamma_script.main(
            [
                "--cases",
                str(tmp_path / "missing_cases.csv"),
                "--output-dir",
                str(tmp_path / "missing_out"),
            ]
        )
    assert missing_exit.value.code == 2

    module_source = MODULE_PATH.read_text(encoding="utf-8")
    script_source = SCRIPT_PATH.read_text(encoding="utf-8")
    combined = f"{module_source}\n{script_source}"
    assert 'matplotlib.use("Agg")' in module_source
    assert 'matplotlib.use("Agg")' in script_source
    assert "plt.show" not in combined
    assert "slide" not in combined.lower()
    assert "ASC2026" not in combined
    assert "subplots(3, 3" not in module_source
    assert "dpi=300" in module_source
    assert 'bbox_inches="tight"' in module_source
    assert "FIG_SMALL" in module_source and "FIG_LARGE" in module_source


def test_postprocess_only_cli_explicit_settings_override_metadata(
    gamma_script, tmp_path
):
    post_dir = tmp_path / "post_settings"
    _write_wide(post_dir / "gamma_iccm.csv", [_row(1, "iccm", 5.0)])
    metadata = gs.build_sweep_metadata(
        laws=["iccm"],
        gammas=[5.0],
        cases_source="cases.csv",
        n_cases_requested=1,
        n_cases_selected=1,
        case_ids=[1],
        max_steps=200,
        conv_tol=1e-6,
    )
    gs.write_sweep_metadata(gs.metadata_path_for(post_dir), metadata)

    fallback = gamma_script.main(
        [
            "--postprocess-only",
            "--law",
            "iccm",
            "--output-dir",
            str(post_dir),
        ]
    )
    assert fallback.summary_rows[0]["max_steps"] == 200
    assert fallback.summary_rows[0]["conv_tol"] == pytest.approx(1e-6)

    explicit = gamma_script.main(
        [
            "--postprocess-only",
            "--law",
            "iccm",
            "--max-steps",
            "37",
            "--conv-tol",
            "1e-4",
            "--output-dir",
            str(post_dir),
        ]
    )
    assert explicit.summary_rows[0]["max_steps"] == 37
    assert explicit.summary_rows[0]["conv_tol"] == pytest.approx(1e-4)

    # Supplying only one setting forwards it while the other falls back.
    partial = gamma_script.main(
        [
            "--postprocess-only",
            "--law",
            "iccm",
            "--max-steps",
            "55",
            "--output-dir",
            str(post_dir),
        ]
    )
    assert partial.summary_rows[0]["max_steps"] == 55
    assert partial.summary_rows[0]["conv_tol"] == pytest.approx(1e-6)


def test_cli_small_real_smoke_and_resume(tmp_path):
    cases_path = tmp_path / "cases.csv"
    write_cases(cases_path, 2, seed=20261231)
    output_dir = tmp_path / "smoke"
    env = {**os.environ, "MPLBACKEND": "Agg"}
    command = [
        sys.executable,
        str(SCRIPT_PATH),
        "--cases",
        str(cases_path),
        "--n-cases",
        "2",
        "--gammas",
        "200,2000",
        "--law",
        "iccm",
        "--max-steps",
        "20",
        "--conv-tol",
        "1e-6",
        "--output-dir",
        str(output_dir),
        "--resume",
    ]
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "Gamma sweep run summary" in result.stdout
    assert "Wrote" in result.stdout
    assert "slide" not in result.stdout.lower()

    csv_path = output_dir / "gamma_iccm.csv"
    assert csv_path.exists()
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == ",".join(mc.WIDE_CSV_COLUMNS)
    assert len(lines) == 5
    rows = list(csv.DictReader(lines))
    keys = [
        (int(row["case_id"]), row["law"], float(row["gamma"]))
        for row in rows
    ]
    assert len(keys) == len(set(keys)) == 4
    assert {key[2] for key in keys} == {200.0, 2000.0}
    assert {key[0] for key in keys} == {1, 2}
    assert all(row["law"] == "iccm" for row in rows)
    assert all(row["status"] in mc.STATUSES for row in rows)

    for filename in (
        "metadata.json",
        "summary.csv",
        "summary.txt",
        "gamma_iccm.log",
        "gamma_iccm_eta_tof.pdf",
        "gamma_iccm_eta_dv.pdf",
        "gamma_iccm_eta_ratios.pdf",
        "gamma_iccm_dv_tof_scatter.pdf",
        "gamma_iccm_success.pdf",
        "gamma_iccm_eta.pdf",
    ):
        assert (output_dir / filename).exists(), filename
    for pdf in output_dir.glob("*.pdf"):
        payload = pdf.read_bytes()
        assert payload.startswith(b"%PDF-"), pdf
        assert len(payload) > 1000, pdf

    metadata = json.loads(
        (output_dir / "metadata.json").read_text(encoding="utf-8")
    )
    assert metadata["n_cases_selected"] == 2
    assert metadata["max_steps"] == 20
    assert metadata["gammas"] == [200.0, 2000.0]

    # Resume rerun skips all completed keys and writes no duplicates.
    resumed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
        check=False,
    )
    assert resumed.returncode == 0, resumed.stderr
    assert "written=0" in resumed.stdout
    assert "skipped=2" in resumed.stdout
    lines_after = csv_path.read_text(encoding="utf-8").splitlines()
    assert lines_after == lines
