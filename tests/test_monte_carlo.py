"""Tests for the generalized Monte Carlo runner and legacy helpers."""

import csv
import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from ilf.converters import (
    keplerian_to_cartesian,
    keplerian_to_mee,
)
from ilf.guidance.qlaw import est_dv_go, oexx_mee_per_accel
from ilf.nondim import LU, MU_EARTH
from ilf.sequence import ImpulseSequence
from ilf.studies import mc
from ilf.studies.cases import generate_cases, write_cases
from ilf.studies.legacy import (
    LEGACY_CSV_COLUMNS,
    LEGACY_EXTENDED_CSV_COLUMNS,
    build_legacy_row,
    generate_random_states,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"

LEGACY_HEADER = ",".join(LEGACY_CSV_COLUMNS)
WIDE_TAIL = [
    "converged",
    "final_clf",
    "case_id",
    "law",
    "gamma",
    "status",
    "failure_reason",
    "max_impulse_dv",
    "final_rp",
]

STATE_CH = np.array([7100000.0, 0.002, 1.2, 0.8, 1.1, 2.2])
STATE_TG = np.array([7050000.0, 0.003, 1.21, 0.82, 1.15, 2.4])


def _load_script(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(
        f"_monte_carlo_test_{name}", SCRIPTS_DIR / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def monte_carlo_script():
    return _load_script("monte_carlo")


def _empty_sequence() -> ImpulseSequence:
    return ImpulseSequence(
        r0=jnp.zeros(3),
        v0=jnp.zeros(3),
        impulse_times=jnp.zeros(0),
        impulse_vals=jnp.zeros((0, 3)),
        mu=MU_EARTH,
    )


def test_est_dv_go_zero_for_identical_states():
    state = jnp.array([1.0, 0.001, -0.002, 0.01, -0.02, 0.5])
    assert float(est_dv_go(state, state)) == pytest.approx(0.0, abs=1e-12)


def test_est_dv_go_matches_portable_formula_and_ignores_longitude():
    xc = jnp.array([1.0, 0.001, -0.002, 0.01, -0.02, 0.3])
    xt = jnp.array([1.05, 0.003, 0.001, 0.03, 0.04, 5.0])
    dx = xc[:5] - xt[:5]
    c_est = jnp.linalg.norm(dx / oexx_mee_per_accel(xc[:5]), ord=2)
    t_est = jnp.linalg.norm(dx / oexx_mee_per_accel(xt[:5]), ord=2)
    expected = 3 / 2 * (c_est + t_est) / 2

    assert float(est_dv_go(xc, xt)) == pytest.approx(float(expected), rel=1e-12)
    assert float(est_dv_go(xt, xc)) == pytest.approx(
        float(est_dv_go(xc, xt)), rel=1e-12
    )
    assert float(
        est_dv_go(xc.at[5].set(1.7), xt.at[5].set(4.2))
    ) == pytest.approx(float(est_dv_go(xc, xt)), rel=1e-12)


def test_est_dv_go_pure_sma_change_matches_closed_form_and_scaling():
    a1, a2 = 1.0, 1.1
    xc = jnp.array([a1, 0.0, 0.0, 0.0, 0.0, 0.0])
    xt = jnp.array([a2, 0.0, 0.0, 0.0, 0.0, 0.0])
    expected = 0.75 * (
        abs(a1 - a2) / (2 * a1**1.5) + abs(a1 - a2) / (2 * a2**1.5)
    )
    assert float(est_dv_go(xc, xt)) == pytest.approx(expected, rel=1e-12)

    scale = 1.25
    assert float(est_dv_go(scale * xc, scale * xt)) == pytest.approx(
        expected * scale**-0.5, rel=1e-12
    )


def test_legacy_generate_random_states_matches_draw_order():
    rng_expected = np.random.default_rng(185217)
    rng_actual = np.random.default_rng(185217)

    for _ in range(3):
        a_ch = rng_expected.uniform(6900e3, 8000e3)
        a_tg = rng_expected.uniform(6900e3, 8000e3)
        e_ch = rng_expected.uniform(0, 0.03)
        e_tg = rng_expected.uniform(0, 0.03)
        i_tg = rng_expected.uniform(0, np.radians(90))
        i_ch = (i_tg + rng_expected.uniform(-np.pi / 180, np.pi / 180)) % (
            np.pi / 2
        )
        raan_tg = rng_expected.uniform(0, 2 * np.pi)
        raan_ch = (raan_tg + rng_expected.uniform(-np.pi / 9, np.pi / 9)) % (
            2 * np.pi
        )
        argp_ch = rng_expected.uniform(0, 2 * np.pi)
        argp_tg = rng_expected.uniform(0, 2 * np.pi)
        nu_ch = rng_expected.uniform(0, 2 * np.pi)
        nu_tg = rng_expected.uniform(0, 2 * np.pi)

        chaser, target = generate_random_states(rng_actual)
        np.testing.assert_allclose(
            chaser,
            [a_ch, e_ch, i_ch, raan_ch, argp_ch, nu_ch],
            rtol=0,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            target,
            [a_tg, e_tg, i_tg, raan_tg, argp_tg, nu_tg],
            rtol=0,
            atol=1e-12,
        )


def test_legacy_build_row_failure_uses_nan_metrics():
    kep_ch = np.arange(6, dtype=float)
    kep_tg = np.arange(6, 12, dtype=float)
    row = build_legacy_row(kep_ch, kep_tg, None)
    assert len(row) == len(LEGACY_EXTENDED_CSV_COLUMNS) == 18
    assert row[:12] == pytest.approx(list(kep_ch) + list(kep_tg))
    assert np.all(np.isnan(row[12:16]))
    assert row[16] == 0
    assert np.isnan(row[17])


def test_wide_schema_preserves_legacy_columns_exactly():
    assert mc.WIDE_CSV_COLUMNS == [*LEGACY_CSV_COLUMNS, *WIDE_TAIL]
    assert mc.WIDE_CSV_COLUMNS[:16] == LEGACY_CSV_COLUMNS
    assert len(mc.WIDE_CSV_COLUMNS) == 25
    assert mc.CSV_COLUMNS == mc.WIDE_CSV_COLUMNS


@pytest.mark.parametrize(
    ("law", "gamma", "state_type"),
    [
        ("iccm", 200.0, "cartesian"),
        ("iqlaw", 100.0, "mee"),
        ("impilgen", 50.0, "mee"),
    ],
)
def test_build_guidance_law_params_gamma_and_state_type(law, gamma, state_type):
    guidance = mc.build_guidance(law)
    assert guidance.state_type == state_type
    assert guidance._is_dimensional is False
    assert guidance.gamma == pytest.approx(gamma)
    assert float(guidance.params["rp_min"]) == pytest.approx(6878e3 / LU)
    assert guidance.params["kp"] == pytest.approx(100)
    assert guidance.params["wp"] == pytest.approx(1)

    if law == "iccm":
        assert guidance.params["k"] == pytest.approx(10)
    elif law == "iqlaw":
        np.testing.assert_allclose(guidance.params["woe"], np.ones(5))
        np.testing.assert_allclose(guidance.params["deadband"], np.zeros(5))
    else:
        np.testing.assert_allclose(guidance.params["W"], np.eye(5))

    override = mc.build_guidance(law, gamma=37.5)
    assert override.gamma == pytest.approx(37.5)
    assert mc.resolve_gamma(law) == pytest.approx(gamma)
    for bad_gamma in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="positive and finite"):
            mc.resolve_gamma(law, bad_gamma)
    with pytest.raises(ValueError, match="Unknown law"):
        mc.build_guidance("magic")


def test_keplerian_conversion_per_law_state_type():
    cart = mc.keplerian_to_law_state(STATE_CH, "cartesian")
    np.testing.assert_allclose(
        np.asarray(cart, dtype=float),
        np.asarray(keplerian_to_cartesian(STATE_CH, MU_EARTH), dtype=float),
        rtol=1e-12,
        atol=1e-6,
    )
    mee = mc.keplerian_to_law_state(STATE_CH, "mee")
    np.testing.assert_allclose(
        np.asarray(mee, dtype=float),
        np.asarray(keplerian_to_mee(STATE_CH), dtype=float),
        rtol=1e-12,
        atol=1e-12,
    )
    assert float(mee[0]) == pytest.approx(STATE_CH[0])
    kep = mc.keplerian_to_law_state(STATE_CH, "kep")
    np.testing.assert_allclose(np.asarray(kep), STATE_CH)
    with pytest.raises(ValueError, match="state_type"):
        mc.keplerian_to_law_state(STATE_CH, "bogus")
    with pytest.raises(ValueError, match="shape"):
        mc.keplerian_to_law_state(STATE_CH[:5], "mee")


def test_run_case_converts_states_for_each_law(monkeypatch):
    captured: dict[str, Any] = {}

    def fake_pdgs(**kwargs):
        captured.update(kwargs)
        return _empty_sequence(), jnp.array([1.0, 1e-8])

    monkeypatch.setattr(mc, "propagate_discrete_guidance", fake_pdgs)

    for law, expected_type in mc.LAW_STATE_TYPES.items():
        captured.clear()
        guidance = mc.build_guidance(law)
        result = mc.run_case(guidance, STATE_CH, STATE_TG, max_steps=3)
        assert result.status == "converged"
        assert result.converged is True
        assert result.total_dv == 0.0
        assert result.total_tof == 0.0
        assert result.num_steps == 0
        assert result.max_impulse_dv == 0.0
        assert result.final_rp == pytest.approx(STATE_CH[0] * (1.0 - STATE_CH[1]))
        assert captured["conv_tol"] == pytest.approx(1e-6)
        assert captured["max_steps"] == 3
        assert captured["guidance"] is guidance
        initial = np.asarray(captured["initial_state"], dtype=float)
        target = np.asarray(captured["target_state"], dtype=float)
        if expected_type == "cartesian":
            np.testing.assert_allclose(
                initial,
                np.asarray(
                    keplerian_to_cartesian(STATE_CH, MU_EARTH), dtype=float
                ),
                rtol=1e-12,
                atol=1e-6,
            )
        else:
            np.testing.assert_allclose(
                initial,
                np.asarray(keplerian_to_mee(STATE_CH), dtype=float),
                rtol=1e-12,
                atol=1e-12,
            )
            assert float(initial[0]) == pytest.approx(STATE_CH[0])
        assert target.shape == (6,)


def test_run_case_status_classification_for_max_steps_and_nonfinite(monkeypatch):
    full_sequence = ImpulseSequence(
        r0=jnp.zeros(3),
        v0=jnp.zeros(3),
        impulse_times=jnp.array([10.0, 20.0]),
        impulse_vals=jnp.array([[1.0, 0.0, 0.0], [0.5, 0.0, 0.0]]),
        mu=MU_EARTH,
    )
    monkeypatch.setattr(
        mc,
        "propagate_discrete_guidance",
        lambda **_: (full_sequence, jnp.array([1.0, 0.5, 0.25])),
    )
    result = mc.run_case(
        mc.build_guidance("iccm"), STATE_CH, STATE_TG, max_steps=2
    )
    assert result.status == "max_steps"
    assert result.converged is False
    assert "final_clf" in result.failure_reason
    assert result.final_clf == pytest.approx(0.25)
    assert result.num_steps == 2

    # Non-converged with fewer executed steps than max_steps means the
    # simulator excluded a non-finite step and stopped early.
    monkeypatch.setattr(
        mc,
        "propagate_discrete_guidance",
        lambda **_: (_empty_sequence(), jnp.array([1.0])),
    )
    result = mc.run_case(mc.build_guidance("iccm"), STATE_CH, STATE_TG)
    assert result.status == "nonfinite"
    assert result.converged is False
    assert "non-finite step at index 0" in result.failure_reason
    assert math.isnan(result.total_dv)

    bad_sequence = ImpulseSequence(
        r0=jnp.zeros(3),
        v0=jnp.zeros(3),
        impulse_times=jnp.array([10.0]),
        impulse_vals=jnp.array([[1.0, 0.0, 0.0]]),
        mu=MU_EARTH,
    )
    monkeypatch.setattr(
        mc,
        "propagate_discrete_guidance",
        lambda **_: (bad_sequence, jnp.array([1.0, jnp.nan])),
    )
    result = mc.run_case(mc.build_guidance("iccm"), STATE_CH, STATE_TG)
    assert result.status == "nonfinite"
    assert result.converged is False
    assert "clf_values" in result.failure_reason
    assert math.isnan(result.total_dv)


def test_run_case_exception_is_captured(monkeypatch):
    def boom(**_):
        raise RuntimeError("solver exploded")

    monkeypatch.setattr(mc, "propagate_discrete_guidance", boom)
    result = mc.run_case(mc.build_guidance("iccm"), STATE_CH, STATE_TG)
    assert result.status == "exception"
    assert result.failure_reason == "RuntimeError: solver exploded"
    assert math.isnan(result.total_dv)
    assert result.converged is False


def test_build_row_success_and_failure_layout():
    result = mc.CaseResult(
        total_dv=123.4,
        total_tof=5678.9,
        num_steps=4,
        initial_lyapunov_value=0.75,
        converged=True,
        final_clf=3e-8,
        status="converged",
        failure_reason="",
        max_impulse_dv=50.0,
        final_rp=6800e3,
    )
    row = mc.build_row(
        STATE_CH, STATE_TG, result, case_id=12, law="iqlaw", gamma=100.0
    )
    assert len(row) == len(mc.WIDE_CSV_COLUMNS)
    assert row[:12] == pytest.approx([*STATE_CH, *STATE_TG])
    assert row[12:16] == pytest.approx([123.4, 5678.9, 4, 0.75])
    assert row[16] == 1
    assert row[17] == pytest.approx(3e-8)
    assert row[18] == 12
    assert row[19] == "iqlaw"
    assert row[20] == pytest.approx(100.0)
    assert row[21] == "converged"
    assert row[22] == ""
    assert row[23] == pytest.approx(50.0)
    assert row[24] == pytest.approx(6800e3)

    failed = mc.CaseResult(
        status="exception",
        failure_reason="RuntimeError: x",
        converged=False,
    )
    fail_row = mc.build_row(
        STATE_CH, STATE_TG, failed, case_id=13, law="iccm", gamma=200.0
    )
    assert fail_row[:12] == pytest.approx([*STATE_CH, *STATE_TG])
    for index in (12, 13, 14, 15, 17, 23, 24):
        assert math.isnan(float(fail_row[index]))
    assert fail_row[16] == 0
    assert fail_row[18:22] == [13, "iccm", 200.0, "exception"]
    assert fail_row[22] == "RuntimeError: x"

    none_row = mc.build_row(
        STATE_CH, STATE_TG, None, case_id=14, law="impilgen", gamma=50.0
    )
    assert none_row[21] == "exception"
    assert none_row[22] == "missing result"


class _FakeEngine:
    """Minimal engine double for campaign/resume tests without JAX."""

    def __init__(self, law="iccm", gamma=200.0):
        self.law = law
        self.gamma = float(gamma)
        self.max_steps = 50
        self.conv_tol = 1e-6
        self.calls: list[int] = []

    def run_case(self, kep_ch, kep_tg):
        # Encode the case through the first state element for assertions.
        case_marker = round(float(kep_ch[0])) % 100
        self.calls.append(case_marker)
        if case_marker == 3:
            raise RuntimeError("fake failure")
        return mc.CaseResult(
            total_dv=100.0 + case_marker,
            total_tof=3600.0 * (case_marker + 1),
            num_steps=case_marker + 1,
            initial_lyapunov_value=0.5,
            converged=True,
            final_clf=1e-8,
            status="converged",
            failure_reason="",
            max_impulse_dv=50.0,
            final_rp=6900e3,
        )


def test_run_campaign_schema_resume_filters_and_exception(tmp_path):
    cases = generate_cases(4, seed=99)
    # Deterministic fake-engine markers 1..4 encoded in ch_a/tg_a.
    for index in range(4):
        marker = index + 1
        cases[index, 1] = 7_000_000.0 + marker
        cases[index, 2] = 0.001
        cases[index, 7] = 7_000_000.0 + marker
        cases[index, 8] = 0.001

    output = tmp_path / "nested" / "results.csv"
    engine = _FakeEngine()
    summary = mc.run_campaign(
        cases, output, engine=engine, verbose=False
    )
    assert summary.n_written == 4
    assert summary.n_skipped == 0
    assert summary.status_counts == {"converged": 3, "exception": 1}
    assert output.exists()

    lines = output.read_text(encoding="utf-8").splitlines()
    assert lines[0] == ",".join(mc.WIDE_CSV_COLUMNS)
    assert len(lines) == 5
    rows = list(csv.reader(lines[1:]))
    assert [row[18] for row in rows] == ["1", "2", "3", "4"]
    assert all(row[19] == "iccm" for row in rows)
    assert all(row[20] == "200.0" for row in rows)
    assert rows[2][21] == "exception"
    assert rows[2][22] == "RuntimeError: fake failure"
    assert rows[2][12] == "nan"
    assert float(rows[0][12]) == pytest.approx(101.0)
    assert float(rows[0][13]) == pytest.approx(7200.0)
    # State columns preserve metres/radians from the cases file.
    assert float(rows[0][0]) == pytest.approx(cases[0, 1])
    assert float(rows[0][5]) == pytest.approx(cases[0, 6])
    assert float(rows[0][6]) == pytest.approx(cases[0, 7])

    # Resume adds no duplicate rows and skips all completed keys.
    engine2 = _FakeEngine()
    summary_resume = mc.run_campaign(
        cases, output, engine=engine2, resume=True, verbose=False
    )
    assert summary_resume.n_skipped == 4
    assert summary_resume.n_written == 0
    assert engine2.calls == []
    assert len(output.read_text(encoding="utf-8").splitlines()) == 5

    # Different gamma is a different key: rows are appended, not skipped.
    engine3 = _FakeEngine(gamma=75.0)
    summary_gamma = mc.run_campaign(
        cases, output, engine=engine3, resume=True, verbose=False
    )
    assert summary_gamma.n_written == 4
    assert summary_gamma.n_skipped == 0
    lines_after = output.read_text(encoding="utf-8").splitlines()
    assert len(lines_after) == 9
    rows_after = list(csv.reader(lines_after[1:]))
    assert [row[20] for row in rows_after] == ["200.0"] * 4 + ["75.0"] * 4

    # Selecting case IDs and limiting keeps file order.
    selected_output = tmp_path / "selected.csv"
    engine4 = _FakeEngine()
    summary_sel = mc.run_campaign(
        cases,
        selected_output,
        engine=engine4,
        case_ids=[4, 2],
        limit=1,
        verbose=False,
    )
    assert summary_sel.n_selected == 1
    assert summary_sel.n_written == 1
    selected_rows = list(
        csv.reader(
            selected_output.read_text(encoding="utf-8").splitlines()[1:]
        )
    )
    assert [row[18] for row in selected_rows] == ["2"]

    # Without --resume the output is overwritten cleanly.
    mc.run_campaign(cases, output, engine=_FakeEngine(), verbose=False)
    assert len(output.read_text(encoding="utf-8").splitlines()) == 5


def test_select_cases_and_parse_case_ids():
    cases = generate_cases(3, seed=5)
    assert mc._select_cases(cases, limit=2, case_ids=None).shape[0] == 2
    selected = mc._select_cases(cases, limit=None, case_ids=[3])
    assert selected[0, 0] == 3
    with pytest.raises(ValueError, match="not found"):
        mc._select_cases(cases, limit=None, case_ids=[99])
    with pytest.raises(ValueError, match="limit"):
        mc._select_cases(cases, limit=-1, case_ids=None)

    assert mc.parse_case_ids(None) is None
    assert mc.parse_case_ids("1,3,5") == [1, 3, 5]
    assert mc.parse_case_ids("2 4") == [2, 4]
    with pytest.raises(ValueError, match="empty"):
        mc.parse_case_ids(" ")
    with pytest.raises(ValueError, match="invalid"):
        mc.parse_case_ids("1,a")
    with pytest.raises(ValueError, match="positive"):
        mc.parse_case_ids("0,1")


def test_run_campaign_accepts_cases_path_and_output_dir(tmp_path):
    cases_path = tmp_path / "cases.csv"
    write_cases(cases_path, 2, seed=11)
    output = tmp_path / "out" / "rows.csv"
    summary = mc.run_campaign(
        cases_path, output, engine=_FakeEngine(), verbose=False
    )
    assert summary.n_total_cases == 2
    assert summary.n_written == 2
    assert output.exists()


def test_impilgen_real_smoke_runs_on_mee(tmp_path):
    """ImpIlgen actually executes through the generalized runner (P1 MEE)."""
    cases_path = tmp_path / "cases.csv"
    cases = generate_cases(1, seed=20261231)
    write_cases(cases_path, 1, seed=20261231)
    output = tmp_path / "impilgen.csv"
    summary = mc.run_campaign(
        cases_path,
        output,
        law="impilgen",
        max_steps=3,
        verbose=False,
    )
    assert summary.n_written == 1
    row = list(csv.reader(output.read_text(encoding="utf-8").splitlines()))[1]
    assert row[19] == "impilgen"
    assert float(row[20]) == pytest.approx(50.0)
    assert row[21] in mc.STATUSES
    if row[21] not in ("exception", "nonfinite"):
        assert math.isfinite(float(row[15]))
    assert cases.shape == (1, 13)


def test_monte_carlo_script_parse_args_defaults(monte_carlo_script):
    module = monte_carlo_script
    defaults = module.parse_args([])
    assert defaults.law == "iccm"
    assert defaults.cases == Path("results/cases_wide_10000.csv")
    assert defaults.gamma == pytest.approx(200.0)
    assert defaults.output == Path("results/mc_wide/iccm_gamma200.csv")
    assert defaults.resume is False
    assert defaults.max_steps == 50
    assert defaults.conv_tol == pytest.approx(1e-6)
    assert defaults.limit is None
    assert defaults.case_ids is None

    iqlaw = module.parse_args(["--law", "IQLaw"])
    assert iqlaw.gamma == pytest.approx(100.0)
    assert iqlaw.output.name == "iqlaw_gamma100.csv"

    imp = module.parse_args(
        ["--law", "impilgen", "--gamma", "75.5", "--cases", "c.csv"]
    )
    assert imp.gamma == pytest.approx(75.5)
    assert imp.output == Path("results/mc_wide/impilgen_gamma75.5.csv")
    assert imp.cases == Path("c.csv")

    selected = module.parse_args(["--case-ids", "1,3,5", "--limit", "2"])
    assert selected.case_ids == [1, 3, 5]
    assert selected.limit == 2

    with pytest.raises(SystemExit):
        module.parse_args(["--law", "magic"])
    with pytest.raises(SystemExit):
        module.parse_args(["--max-steps", "0"])
    for bad_conv_tol in ("0", "-1", "nan", "inf"):
        with pytest.raises(SystemExit):
            module.parse_args(["--conv-tol", bad_conv_tol])
    for bad_gamma in ("0", "-5", "nan", "inf"):
        with pytest.raises(SystemExit):
            module.parse_args(["--gamma", bad_gamma])
    with pytest.raises(SystemExit):
        module.parse_args(["--limit", "0"])
    with pytest.raises(SystemExit):
        module.parse_args(["--case-ids", ""])


def test_law_constants_are_stable_and_json_friendly():
    assert mc.LAW_NAMES == ("iccm", "iqlaw", "impilgen")
    assert mc.LAW_DEFAULTS["impilgen"] == 50.0
    assert json.dumps(mc.LAW_DEFAULTS)
