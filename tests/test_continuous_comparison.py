"""Tests for the continuous-vs-impulsive comparison script."""

import csv
import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ilf.sequence import ImpulseSequence

SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "continuous_comparison.py"
)


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "continuous_comparison_script", SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def comparison_module():
    return _load_script()


def test_cli_parsing_and_law_selection(comparison_module):
    module = comparison_module
    args = module.parse_args([])
    assert args.output_dir == Path("outputs")
    assert args.max_accel == pytest.approx(3.0 / 700.0)
    assert args.conv_tol == pytest.approx(1e-6)
    assert args.max_time is None
    assert args.j2 is False
    assert args.no_discrete is False
    assert args.quick is False
    assert args.laws is None

    assert module.parse_laws(None) == ["ccm", "ilgen", "qlaw"]
    assert module.parse_laws("all") == ["ccm", "ilgen", "qlaw"]
    assert module.parse_laws("QLaw, iccm, ilgen") == [
        "qlaw",
        "ccm",
        "ilgen",
    ]
    assert module.parse_cases(None) == ["paper", "leo_raise", "gto_eccentric"]
    assert module.parse_cases("paper") == ["paper"]
    with pytest.raises(ValueError, match="Unknown law"):
        module.parse_laws("magic")
    with pytest.raises(ValueError, match="Unknown case"):
        module.parse_cases("mars")
    with pytest.raises(SystemExit):
        module.parse_args(["--conv-tol", "0"])
    with pytest.raises(SystemExit):
        module.parse_args(["--max-accel", "-1"])


def test_summary_helpers_and_ratio_rules(comparison_module):
    module = comparison_module
    continuous = {
        "converged": True,
        "status": "converged",
        "tof_s": 7200.0,
        "tof_h": 2.0,
        "total_dv_ms": 300.0,
        "thrust_duration_s": 7000.0,
        "thrust_duration_h": 7000.0 / 3600.0,
        "n_steps": 42,
        "n_accepted_steps": 30,
        "n_rejected_steps": 12,
        "final_clf": 5e-7,
        "initial_clf": 1e-2,
    }
    discrete = {
        "converged": True,
        "status": "converged",
        "tof_s": 3600.0,
        "tof_h": 1.0,
        "total_dv_ms": 150.0,
        "n_impulses": 4,
        "final_clf": 4e-7,
        "initial_clf": 1e-2,
        "propagation_status": "ok",
    }
    assert module.compute_dv_ratio(continuous, discrete) == pytest.approx(2.0)
    assert (
        module.compute_dv_ratio(
            continuous, {**discrete, "converged": False}
        )
        is None
    )
    assert (
        module.compute_dv_ratio(
            {**continuous, "converged": False}, discrete
        )
        is None
    )
    assert module.compute_dv_ratio(continuous, None) is None
    assert (
        module.compute_dv_ratio(
            continuous, {**discrete, "total_dv_ms": 0.0}
        )
        is None
    )

    row = module.build_comparison_row(
        "paper",
        "qlaw",
        continuous,
        discrete,
        j2=False,
        max_accel=3.0 / 700.0,
        conv_tol=1e-6,
        max_time_s=900000.0,
        continuous_wall_s=1.5,
        discrete_wall_s=0.5,
    )
    assert row["law_pair"] == "QLaw/IQLaw"
    assert row["continuous_converged"] is True
    assert row["discrete_n_impulses"] == 4
    assert row["dv_ratio_continuous_to_discrete"] == pytest.approx(2.0)
    summary = module.format_summary([row])
    assert "[paper] QLaw/IQLaw" in summary
    assert "dv ratio=2.000" in summary
    assert "impulses=4" in summary
    assert "steps=42" in summary

    nonconverged = module.build_comparison_row(
        "paper",
        "ilgen",
        {**continuous, "converged": False, "status": "max_time"},
        discrete,
        j2=True,
        max_accel=0.1,
        conv_tol=1e-6,
        max_time_s=10.0,
    )
    assert nonconverged["dv_ratio_continuous_to_discrete"] is None
    no_discrete = module.build_comparison_row(
        "paper",
        "ccm",
        continuous,
        None,
        j2=False,
        max_accel=0.1,
        conv_tol=1e-6,
        max_time_s=10.0,
    )
    assert no_discrete["discrete_status"] is None
    assert "discrete skipped" in module.format_summary([no_discrete])

    # Actual ImpulseSequence / CLF summary helper.
    sequence = ImpulseSequence(
        r0=np.array([7.0e6, 0.0, 0.0]),
        v0=np.array([0.0, 7.5e3, 0.0]),
        impulse_times=np.array([100.0, 200.0]),
        impulse_vals=np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 0.0]]),
        mu=3.986004418e14,
    )
    summary_metrics = module.discrete_summary(
        sequence,
        np.array([1e-2, 1e-5, 5e-7]),
        conv_tol=1e-6,
    )
    assert summary_metrics["converged"] is True
    assert summary_metrics["status"] == "converged"
    assert summary_metrics["n_impulses"] == 2
    assert summary_metrics["total_dv_ms"] == pytest.approx(5.0)
    assert summary_metrics["tof_s"] == pytest.approx(200.0)

    failed_summary = module.discrete_summary(
        sequence,
        np.array([1e-2, 5e-7]),
        conv_tol=1e-6,
        propagation_status="max_steps",
    )
    assert failed_summary["converged"] is False
    assert failed_summary["status"] == "max_steps"

    fake_result = SimpleNamespace(
        total_tof=3600.0,
        thrust_duration=3000.0,
        total_dv=12.5,
        n_steps=7,
        n_accepted_steps=5,
        n_rejected_steps=2,
        final_clf=4e-7,
        initial_clf=2e-2,
        converged=True,
        status="converged",
    )
    continuous_metrics = module.continuous_summary(fake_result)
    assert continuous_metrics["tof_h"] == pytest.approx(1.0)
    assert continuous_metrics["thrust_duration_s"] == pytest.approx(3000.0)
    assert continuous_metrics["n_steps"] == 7


def test_j2_diagnostic_trajectories_from_impulse_states(comparison_module):
    module = comparison_module
    diag = SimpleNamespace(
        impulse_times=np.array([3600.0, 7200.0]),
        chaser_mee_initial=np.array([1.1, 0.0, 0.0, 0.1, 0.2, 0.3]),
        chaser_mee_pre_impulse=np.array(
            [
                [1.101, 0.0, 0.0, 0.1, 0.2, 0.4],
                [1.102, 0.0, 0.0, 0.1, 0.2, 0.5],
            ]
        ),
        chaser_mee_post_impulse=np.array(
            [
                [1.1005, 0.0, 0.0, 0.1, 0.2, 0.4],
                [1.1015, 0.0, 0.0, 0.1, 0.2, 0.5],
            ]
        ),
        target_mee_initial=np.array([1.0, 0.0, 0.0, 0.1, 0.2, 0.3]),
        target_mee_at_impulse=np.array(
            [
                [1.001, 0.0, 0.0, 0.1, 0.2, 0.4],
                [1.002, 0.0, 0.0, 0.1, 0.2, 0.5],
            ]
        ),
        j2_enabled=True,
    )
    trajectory, target = module.j2_diagnostic_trajectories(diag, "paper")
    assert trajectory.state_type == "mee"
    assert target.state_type == "mee"
    assert trajectory.metadata["trajectory_source"] == (
        "j2_diagnostics_impulse_states"
    )
    assert np.allclose(
        trajectory.times, [0.0, 3600.0, 3600.0, 7200.0, 7200.0]
    )
    assert trajectory.states.shape == (5, 6)
    assert np.allclose(
        target.times, [0.0, 3600.0, 7200.0]
    )
    assert target.states.shape == (3, 6)
    assert trajectory.states[0, 0] > 1.0e6
    assert target.states[0, 0] > 1.0e6


def test_write_csv_blank_ratio_and_columns(comparison_module, tmp_path):
    module = comparison_module
    continuous = {
        "converged": False,
        "status": "max_time",
        "tof_s": 3600.0,
        "tof_h": 1.0,
        "total_dv_ms": 15.0,
        "thrust_duration_s": 3600.0,
        "thrust_duration_h": 1.0,
        "n_steps": 6,
        "n_accepted_steps": 6,
        "n_rejected_steps": 0,
        "final_clf": 0.3,
        "initial_clf": 0.31,
    }
    discrete = {
        "converged": True,
        "status": "converged",
        "tof_s": 33000.0,
        "tof_h": 33000.0 / 3600.0,
        "total_dv_ms": 1830.0,
        "n_impulses": 11,
        "final_clf": 4e-8,
        "initial_clf": 0.31,
        "propagation_status": "ok",
    }
    row = module.build_comparison_row(
        "paper",
        "ccm",
        continuous,
        discrete,
        j2=False,
        max_accel=0.004,
        conv_tol=1e-6,
        max_time_s=3600.0,
    )
    path = tmp_path / "metrics.csv"
    module.write_metrics_csv([row], path)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == module.CSV_COLUMNS
        rows = list(reader)
    assert len(rows) == 1
    assert rows[0]["case"] == "paper"
    assert rows[0]["law_pair"] == "CCM/ICCM"
    assert rows[0]["discrete_converged"] == "true"
    assert rows[0]["continuous_status"] == "max_time"
    assert rows[0]["dv_ratio_continuous_to_discrete"] == ""
    assert float(rows[0]["continuous_tof_h"]) == pytest.approx(1.0)


def test_quick_script_smoke_writes_csv_and_pdfs(tmp_path):
    output_dir = tmp_path / "quick"
    env = {**os.environ, "MPLBACKEND": "Agg"}
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--quick",
            "--output-dir",
            str(output_dir),
        ],
        capture_output=True,
        check=False,
        text=True,
        env=env,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert "Wrote" in result.stdout

    csv_path = output_dir / "comparison_metrics.csv"
    assert csv_path.exists()
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames is not None
        rows = list(reader)
    assert len(rows) == 1
    row = rows[0]
    assert row["case"] == "paper"
    assert row["law_key"] == "ccm"
    assert row["law_pair"] == "CCM/ICCM"
    assert row["continuous_status"] in {"converged", "max_time", "max_steps"}
    assert row["discrete_status"] in {"converged", "max_steps"}
    assert row["discrete_converged"] in {"true", "false"}

    expected_pdfs = [
        "trajectory_paper_ccm.pdf",
        "elements_paper_ccm.pdf",
        "clf_paper_ccm.pdf",
        "control_paper_ccm.pdf",
        "impulses_paper_ccm.pdf",
    ]
    for name in expected_pdfs:
        pdf_path = output_dir / name
        assert pdf_path.exists(), name
        assert pdf_path.stat().st_size > 0
        with pdf_path.open("rb") as handle:
            assert handle.read(5) == b"%PDF-", name


def test_script_has_no_blocking_show_or_slide_references():
    source = SCRIPT_PATH.read_text(encoding="utf-8")
    assert "plt.show" not in source
    assert "slide" not in source.lower()
