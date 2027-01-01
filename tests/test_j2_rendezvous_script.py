"""Tests for the J2 rendezvous study script."""

import csv
import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from ilf.converters import cartesian_to_mee
from ilf.j2 import J2_EARTH
from ilf.nondim import LU, MU_EARTH, TU
from ilf.sequence import ImpulseSequence
from ilf.trajectory import DiscreteResult, Trajectory

SCRIPT_PATH = (
    Path(__file__).resolve().parents[1] / "scripts" / "j2_rendezvous.py"
)


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "j2_rendezvous_script", SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def script_module():
    return _load_script()


def _circular_cart_si(radius_lu: float = 1.1, phase: float = 0.0) -> np.ndarray:
    speed = np.sqrt(1.0 / radius_lu)
    r = radius_lu * np.array([np.cos(phase), np.sin(phase), 0.0])
    v = speed * np.array([-np.sin(phase), np.cos(phase), 0.0])
    return np.concatenate([r * float(LU), v * float(LU) / float(TU)])


def _synthetic_stage() -> DiscreteResult:
    """Build a lightweight stage result for terminal/helper tests."""
    chaser = _circular_cart_si(phase=0.0)
    target = _circular_cart_si(phase=np.deg2rad(30.0))
    t_last = 100.0
    sequence = ImpulseSequence(
        r0=jnp.asarray(chaser[:3]),
        v0=jnp.asarray(chaser[3:]),
        impulse_times=jnp.asarray([t_last]),
        impulse_vals=jnp.asarray([[1.0, 0.0, 0.0]]),
        mu=MU_EARTH,
    )
    trajectory = Trajectory(
        times=np.array([0.0, t_last]),
        states=np.vstack([chaser, chaser]),
        state_type="cartesian",
    )
    target_mee = np.asarray(
        cartesian_to_mee(jnp.asarray(target), MU_EARTH), dtype=float
    )
    extras = {
        "chaser_cart_post_impulse": chaser[None, :].copy(),
        "target_cart_at_impulse": target[None, :].copy(),
        "target_mee_at_impulse": target_mee[None, :].copy(),
        "final_clf": 0.05,
        "termination_reason": "converged",
        "converged": True,
        "propagation_status": "ok",
    }
    return DiscreteResult(
        sequence=sequence,
        trajectory=trajectory,
        target_trajectory=trajectory,
        clf_values=np.array([0.1, 0.05]),
        extras=extras,
        metadata={"state_type": "mee", "mu": MU_EARTH, "phasing_k": 0.0},
    )


def test_cli_parsing_defaults_quick_and_validation(script_module):
    module = script_module
    default = module.parse_args([])
    assert default.cases == ["paper", "strong50", "high70"]
    assert default.modes == ["traditional", "hybrid", "direct"]
    assert default.n_rev == 3
    assert default.max_steps == 50
    assert default.conv_tol == pytest.approx(1e-6)
    assert default.gamma == pytest.approx(100.0)
    assert default.phasing_k == pytest.approx(0.005)
    assert default.direct_k == pytest.approx(0.05)
    assert default.phase_tol == pytest.approx(0.01)
    assert default.j2_rtol == pytest.approx(1e-8)
    assert default.j2_atol == pytest.approx(1e-8)
    assert default.j2_max_steps == 4096
    assert default.j2_solver == "Tsit5"
    assert default.output_dir == Path("outputs")
    assert default.quick is False

    assert module.parse_cases(None) == ["paper", "strong50", "high70"]
    assert module.parse_cases("all") == ["paper", "strong50", "high70"]
    assert module.parse_cases("high70, paper") == ["high70", "paper"]
    assert module.parse_modes("direct hybrid") == ["direct", "hybrid"]
    with pytest.raises(ValueError, match="Unknown case"):
        module.parse_cases("mars")
    with pytest.raises(ValueError, match="Unknown mode"):
        module.parse_modes("magic")
    with pytest.raises(SystemExit):
        module.parse_args(["--cases", "mars"])
    with pytest.raises(SystemExit):
        module.parse_args(["--modes", "magic"])
    with pytest.raises(SystemExit):
        module.parse_args(["--n-rev", "0"])
    with pytest.raises(SystemExit):
        module.parse_args(["--max-steps", "0"])
    with pytest.raises(SystemExit):
        module.parse_args(["--conv-tol", "0"])
    with pytest.raises(SystemExit):
        module.parse_args(["--phase-tol", "0"])
    with pytest.raises(SystemExit):
        module.parse_args(["--j2-rtol", "0"])
    with pytest.raises(SystemExit):
        module.parse_args(["--j2-max-steps", "0"])
    with pytest.raises(SystemExit):
        module.parse_args(["--trajectory-samples", "1"])
    with pytest.raises(SystemExit):
        module.parse_args(["--direct-k", "-1"])

    quick = module.parse_args(["--quick"])
    assert quick.cases == ["paper"]
    assert quick.modes == ["traditional", "hybrid", "direct"]
    assert quick.max_steps == 6
    assert quick.n_rev == 1
    assert quick.trajectory_samples == 41
    assert quick.j2_rtol == pytest.approx(1e-7)
    assert quick.j2_atol == pytest.approx(1e-7)
    assert quick.j2_max_steps == 1024

    override = module.parse_args(
        ["--quick", "--cases", "strong50", "--max-steps", "9"]
    )
    assert override.cases == ["strong50"]
    assert override.max_steps == 9

    alias = module.parse_args(["--direct-phasing-k", "0.07"])
    assert alias.direct_k == pytest.approx(0.07)

    # Cases use radians directly and remain safely above rp_min.
    for spec in module.CASES.values():
        for state in (spec["chaser"], spec["target"]):
            rp = state[0] * (1.0 - state[1])
            assert rp >= 6878e3


def test_plan_terminal_baseline_vs_aim_j2_zero_and_j2_on(script_module):
    module = script_module
    stage = _synthetic_stage()

    baseline0 = module.plan_terminal(stage, "baseline", n_rev=2, j2=0.0)
    aim0 = module.plan_terminal(stage, "aim", n_rev=2, j2=0.0)
    baseline_j2 = module.plan_terminal(
        stage, "baseline", n_rev=2, j2=J2_EARTH
    )
    aim_j2 = module.plan_terminal(stage, "aim", n_rev=2, j2=J2_EARTH)

    # Aim equals baseline when J2 is disabled.
    assert aim0.revs == baseline0.revs
    assert aim0.is_low_path == baseline0.is_low_path
    assert aim0.tof == pytest.approx(baseline0.tof, rel=1e-9)
    assert np.allclose(aim0.dv1, baseline0.dv1, rtol=1e-5, atol=1e-12)
    assert np.allclose(aim0.dv2, baseline0.dv2, rtol=1e-5, atol=1e-12)
    assert np.allclose(
        aim0.r_target_final, baseline0.r_target_final, rtol=1e-5, atol=1e-8
    )

    # Baseline does not depend on J2; aim differs when J2 is enabled.
    assert np.allclose(baseline_j2.dv1, baseline0.dv1, rtol=1e-12, atol=1e-15)
    assert not np.allclose(aim_j2.dv1, baseline_j2.dv1, rtol=1e-4, atol=1e-10)
    assert not np.allclose(aim_j2.dv2, baseline_j2.dv2, rtol=1e-4, atol=1e-10)
    assert np.linalg.norm(
        aim_j2.r_target_final - baseline_j2.r_target_final
    ) > 1e-5

    with pytest.raises(ValueError, match="strategy"):
        module.plan_terminal(stage, "other", n_rev=2)


def test_evaluate_terminal_rows_and_failure_handling(script_module, monkeypatch):
    module = script_module
    stage = _synthetic_stage()
    args = module.parse_args(["--n-rev", "2", "--j2-max-steps", "2048"])

    baseline = module.evaluate_terminal_strategy(
        stage, "baseline", args, "paper", "hybrid", j2=0.0
    )
    aim = module.evaluate_terminal_strategy(
        stage, "aim", args, "paper", "hybrid", j2=0.0
    )
    for row in (baseline, aim):
        assert row["status"] == "ok"
        assert row["error"] == ""
        assert row["case"] == "paper"
        assert row["mode"] == "hybrid"
        assert row["iqlaw_impulses"] == 1
        assert row["stage_dv_ms"] == pytest.approx(1.0)
        assert row["total_impulses"] == 2
        assert row["total_dv_ms"] > 0.0
        assert row["total_tof_s"] > 100.0
        assert row["lambert_revs"] == 2
        assert row["lambert_is_low_path"] is True
        assert row["lambert_position_residual"] < 1e-6
        assert row["lambert_velocity_residual"] < 1e-6
        assert row["terminal_separation_km"] < 1.0
        assert row["final_velocity_error_ms"] < 1.0
        assert row["direct_clf_converged"] is None
    assert aim["terminal_separation_km"] == pytest.approx(
        baseline["terminal_separation_km"], rel=1e-4
    )

    # Lambert failure is recorded per row and never aborts the matrix.
    def _fail(*_args, **_kwargs):
        raise ValueError("no valid Lambert candidate")

    monkeypatch.setattr(module, "plan_lambert_rendezvous", _fail)
    monkeypatch.setattr(module, "plan_lambert_rendezvous_secular_j2", _fail)
    failed_baseline = module.evaluate_terminal_strategy(
        stage, "baseline", args, "paper", "hybrid", j2=0.0
    )
    failed_aim = module.evaluate_terminal_strategy(
        stage, "aim", args, "paper", "hybrid", j2=0.0
    )
    for row in (failed_baseline, failed_aim):
        assert row["status"] == "lambert_failed"
        assert "no valid Lambert candidate" in row["error"]
        assert row["total_dv_ms"] is None
        assert row["terminal_separation_km"] is None

    # Evaluation failure row (including propagation status) is also explicit.
    monkeypatch.undo()

    def _eval_fail(*_args, **_kwargs):
        return SimpleNamespace(
            success=False,
            status="max_steps",
            chaser_propagation_status="max_steps",
            target_propagation_status="ok",
        )

    monkeypatch.setattr(
        module, "evaluate_j2_terminal_rendezvous", _eval_fail
    )
    eval_failed = module.evaluate_terminal_strategy(
        stage, "baseline", args, "paper", "hybrid", j2=J2_EARTH
    )
    assert eval_failed["status"] == "terminal_eval_failed"
    assert "max_steps" in eval_failed["error"]
    assert eval_failed["terminal_separation_km"] is None


def test_run_direct_passes_direct_gain_and_phase_tol(script_module, monkeypatch):
    module = script_module
    captured: dict[str, object] = {}

    def _fake_propagate(guidance, initial_state, target_state, **kwargs):
        captured["guidance"] = guidance
        captured["initial_state"] = np.asarray(initial_state)
        captured["target_state"] = np.asarray(target_state)
        captured.update(kwargs)
        return SimpleNamespace(marker="direct-result")

    monkeypatch.setattr(
        module, "propagate_discrete_guidance_rendezvous_j2", _fake_propagate
    )
    args = module.parse_args(["--direct-k", "0.07", "--phase-tol", "0.02"])
    result = module.run_direct("paper", args)
    assert result.marker == "direct-result"
    assert captured["phasing_k"] == pytest.approx(0.07)
    assert captured["phase_tol"] == pytest.approx(0.02)
    assert captured["j2_enabled"] is True
    assert captured["conv_tol"] == pytest.approx(args.conv_tol)
    assert captured["max_steps"] == args.max_steps
    assert captured["initial_state"].shape == (6,)
    assert captured["target_state"].shape == (6,)


def test_stage_reused_once_for_baseline_and_aim(script_module, monkeypatch):
    module = script_module
    stage = _synthetic_stage()
    args = module.parse_args(["--n-rev", "2"])
    calls = []

    def _fake_run_stage(case_name, mode, parsed_args):
        calls.append((case_name, mode))
        return stage

    monkeypatch.setattr(module, "run_stage", _fake_run_stage)
    rows, primary = module.run_case_mode("paper", "hybrid", args)
    assert primary is stage
    assert calls == [("paper", "hybrid")]
    assert [row["strategy"] for row in rows] == ["baseline", "aim"]
    assert all(row["mode"] == "hybrid" for row in rows)

    # Stage failure is captured as rows instead of aborting the matrix.
    def _fail_stage(case_name, mode, parsed_args):
        raise RuntimeError("stage boom")

    monkeypatch.setattr(module, "run_stage", _fail_stage)
    failed_rows, failed_primary = module.run_case_mode("paper", "hybrid", args)
    assert failed_primary is None
    assert [row["strategy"] for row in failed_rows] == ["baseline", "aim"]
    assert all(row["status"] == "stage_error" for row in failed_rows)
    assert all("stage boom" in row["error"] for row in failed_rows)


def test_csv_and_latex_table_outputs(script_module, tmp_path):
    module = script_module
    rows = [
        {
            "case": "paper",
            "mode": "hybrid",
            "strategy": "baseline",
            "iqlaw_impulses": 5,
            "stage_dv_ms": 1856.0,
            "stage_tof_s": 16000.0,
            "stage_tof_h": 16000.0 / 3600.0,
            "stage_final_clf": 4e-7,
            "stage_status": "converged",
            "stage_converged": True,
            "terminal_dv1_ms": 400.0,
            "terminal_dv2_ms": 350.0,
            "total_dv_ms": 2600.0,
            "total_tof_s": 34000.0,
            "total_tof_h": 34000.0 / 3600.0,
            "total_impulses": 6,
            "terminal_separation_km": 12.5,
            "final_phase_rad": -0.01,
            "final_phase_deg": -0.5729578,
            "final_velocity_error_ms": 13.0,
            "target_prediction_error_km": 4.0,
            "chaser_j2_deviation_km": 50.0,
            "lambert_revs": 2,
            "lambert_is_low_path": False,
            "lambert_position_residual": 1e-9,
            "lambert_velocity_residual": 2e-9,
            "lambert_final_velocity_match_residual": 3e-9,
            "direct_clf_converged": None,
            "direct_phase_converged": None,
            "direct_physical_converged": None,
            "status": "ok",
            "error": "",
        },
        {
            "case": "paper",
            "mode": "direct",
            "strategy": "none",
            "iqlaw_impulses": 26,
            "stage_dv_ms": 2068.8,
            "stage_tof_s": 75000.0,
            "stage_tof_h": 20.83,
            "stage_final_clf": 3.5e-9,
            "stage_status": "converged",
            "stage_converged": True,
            "total_dv_ms": 2068.8,
            "total_tof_s": 75000.0,
            "total_tof_h": 20.83,
            "total_impulses": 26,
            "terminal_separation_km": 55.9,
            "final_phase_rad": 0.008,
            "final_phase_deg": 0.46,
            "final_velocity_error_ms": 60.0,
            "direct_clf_converged": True,
            "direct_phase_converged": True,
            "direct_physical_converged": False,
            "status": "converged",
            "error": None,
        },
    ]
    csv_path = tmp_path / "metrics.csv"
    module.write_csv(rows, csv_path)
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == module.CSV_COLUMNS
        parsed = list(reader)
    assert len(parsed) == 2
    assert parsed[0]["case"] == "paper"
    assert parsed[0]["stage_converged"] == "true"
    assert parsed[0]["direct_clf_converged"] == ""
    assert parsed[1]["direct_clf_converged"] == "true"
    assert parsed[1]["direct_physical_converged"] == "false"
    assert parsed[0]["lambert_is_low_path"] == "false"
    assert float(parsed[0]["terminal_separation_km"]) == pytest.approx(12.5)

    table = module.format_latex_table(rows)
    assert r"\begin{tblr}" in table
    assert r"\end{tblr}" in table
    assert "paper" in table and "hybrid" in table and "baseline" in table
    assert "direct" in table and "none" in table
    assert "Terminal sep. (km)" in table
    assert "Direct phase conv." in table
    assert "slide" not in table.lower()

    summary = module.format_summary(rows)
    assert "[paper/hybrid/baseline]" in summary
    assert "[paper/direct/none]" in summary
    assert "slide" not in summary.lower()
    aim_row = {
        **rows[0],
        "strategy": "aim",
        "terminal_separation_km": 15.0,
        "total_dv_ms": 2610.0,
        "target_prediction_error_km": 5.0,
    }
    summary_with_aim = module.format_summary([rows[0], aim_row, rows[1]])
    assert "Aim-vs-baseline" in summary_with_aim
    assert "aim-baseline" in summary_with_aim

    # Error text is escaped in LaTeX.
    bad = dict(rows[0])
    bad["status"] = "lambert_failed"
    bad["error"] = "ValueError: bad_state with_underscore"
    bad_table = module.format_latex_table([bad])
    assert r"bad\_state with\_underscore" in bad_table
    assert "bad_state" not in bad_table


def test_quick_script_smoke_writes_csv_table_and_pdfs(tmp_path):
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
        text=True,
        env=env,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "Wrote" in result.stdout
    assert "Aim-vs-baseline" in result.stdout or "aim-vs-baseline" in result.stdout
    assert "slide" not in result.stdout.lower()

    csv_path = output_dir / "j2_rendezvous_metrics.csv"
    assert csv_path.exists()
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == _load_script().CSV_COLUMNS
        rows = list(reader)
    assert len(rows) == 5
    keys = {(row["case"], row["mode"], row["strategy"]) for row in rows}
    assert keys == {
        ("paper", "traditional", "baseline"),
        ("paper", "traditional", "aim"),
        ("paper", "hybrid", "baseline"),
        ("paper", "hybrid", "aim"),
        ("paper", "direct", "none"),
    }
    assert all(row["status"] for row in rows)

    table_path = output_dir / "j2_rendezvous_summary.tex"
    assert table_path.exists()
    table = table_path.read_text(encoding="utf-8")
    assert r"\begin{tblr}" in table
    assert r"\end{tblr}" in table
    assert "paper" in table
    assert "direct" in table
    assert "slide" not in table.lower()

    expected_pdfs = []
    for mode in ("traditional", "hybrid", "direct"):
        for suffix in (
            "trajectory.pdf",
            "elements.pdf",
            "phase.pdf",
            "impulses.pdf",
            "comparison.pdf",
        ):
            expected_pdfs.append(output_dir / f"j2_paper_{mode}_{suffix}")
    for path in expected_pdfs:
        assert path.exists(), path
        assert path.stat().st_size > 0
        with path.open("rb") as handle:
            assert handle.read(5) == b"%PDF-", path


def test_script_source_headless_and_no_slide_references():
    source = SCRIPT_PATH.read_text(encoding="utf-8")
    assert "plt.show" not in source
    assert "slide" not in source.lower()
    assert "matplotlib.use(\"Agg\")" in source
    assert "FIG_SMALL" in source
    assert "FIG_LARGE" in source
    assert "plot_elements(" in source
    assert "plot_trajectory_3d(" in source
    assert "plot_impulse_stem(" in source
    assert "subplots(3, 3" not in source
    assert "subplots(3,3" not in source
