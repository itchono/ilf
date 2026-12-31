import importlib.util
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from ilf.converters import keplerian_to_mee
from ilf.guidance.qlaw import est_dv_go, oexx_mee_per_accel
from ilf.nondim import LU, TU, nondimensionalize_elements

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"

LEGACY_HEADER = (
    "ch_a,ch_e,ch_i,ch_raan,ch_argp,ch_nu,"
    "tg_a,tg_e,tg_i,tg_raan,tg_argp,tg_nu,"
    "total_dv,total_tof,num_steps,initial_lyapunov_value"
)
STATE_CH_CSV = "7164040.5518,0.0019,1.5079,2.8765,0.8909,5.3923"
STATE_TG_CSV = "6989199.3166,0.0030,1.5081,2.6417,2.1655,1.8687"
OTHER_CH_CSV = "7000000,0.001,1.5,0.5,1.0,2.0"
OTHER_TG_CSV = "7000000,0.002,1.5,0.6,1.1,2.1"


def _load_script(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(
        f"_monte_carlo_test_{name}", SCRIPTS_DIR / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def mc_module():
    return _load_script("monte_carlo")


@pytest.fixture(scope="module")
def postprocess_module():
    return _load_script("monte_carlo_postprocess")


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
    # Symmetric in chaser/target, and true longitude is not used.
    assert float(est_dv_go(xt, xc)) == pytest.approx(
        float(est_dv_go(xc, xt)), rel=1e-12
    )
    assert float(est_dv_go(xc.at[5].set(1.7), xt.at[5].set(4.2))) == pytest.approx(
        float(est_dv_go(xc, xt)), rel=1e-12
    )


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


def test_generate_random_states_matches_legacy_draw_order(mc_module):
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

        chaser, target = mc_module.generate_random_states(rng_actual)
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


def test_csv_columns_preserve_legacy_header(mc_module):
    assert ",".join(mc_module.CSV_COLUMNS[:16]) == LEGACY_HEADER
    assert mc_module.CSV_COLUMNS[16:] == ["converged", "final_clf"]


def test_build_row_failure_uses_nan_metrics(mc_module):
    kep_ch = np.arange(6, dtype=float)
    kep_tg = np.arange(6, 12, dtype=float)
    row = mc_module.build_row(kep_ch, kep_tg, None)
    assert len(row) == 18
    assert row[:12] == pytest.approx(list(kep_ch) + list(kep_tg))
    assert np.all(np.isnan(row[12:16]))
    assert row[16] == 0
    assert np.isnan(row[17])


def _write_csv(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_load_and_select_legacy_csv(tmp_path, postprocess_module):
    path = tmp_path / "legacy.csv"
    _write_csv(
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


def test_load_extended_csv_and_estimate_dv(tmp_path, postprocess_module):
    path = tmp_path / "extended.csv"
    extended_header = LEGACY_HEADER + ",converged,final_clf"
    _write_csv(
        path,
        [
            extended_header,
            f"{STATE_CH_CSV},{STATE_TG_CSV},1800.0,33000.0,11,0.3,1,4e-8",
            f"{STATE_CH_CSV},{STATE_TG_CSV},nan,nan,nan,nan,0,nan",
            f"{STATE_CH_CSV},{STATE_TG_CSV},1700.0,31000.0,9,0.25,1,5e-8",
        ],
    )

    columns, data = postprocess_module.load_runs(path)
    assert columns == postprocess_module.EXTENDED_COLUMNS
    assert data.shape == (3, 18)

    valid, mask = postprocess_module.select_valid_runs(columns, data)
    assert mask.tolist() == [True, False, True]

    ch_kep = valid[:, 0:6]
    tg_kep = valid[:, 6:12]
    dv_est = postprocess_module.estimate_dv_ms(ch_kep, tg_kep)
    assert dv_est.shape == (2,)
    assert np.all(np.isfinite(dv_est))
    assert np.all(dv_est > 0)

    # Single-row scalar path agrees with vectorized estimate.
    ch_mee_nd = nondimensionalize_elements(keplerian_to_mee(valid[0, 0:6]))
    tg_mee_nd = nondimensionalize_elements(keplerian_to_mee(valid[0, 6:12]))
    expected = float(est_dv_go(ch_mee_nd, tg_mee_nd)) * LU / float(TU)
    assert float(dv_est[0]) == pytest.approx(expected, rel=1e-10)


def test_parse_input_path_supports_positional_and_flag(postprocess_module):
    assert postprocess_module.parse_input_path(["runs.csv"]) == Path("runs.csv")
    assert postprocess_module.parse_input_path(["--input", "runs.csv"]) == Path(
        "runs.csv"
    )
    with pytest.raises(SystemExit):
        postprocess_module.parse_input_path([])
    with pytest.raises(SystemExit):
        postprocess_module.parse_input_path(["a.csv", "--input", "b.csv"])


def test_postprocess_writes_pdfs_next_to_legacy_csv(tmp_path, postprocess_module):
    path = tmp_path / "runs.csv"
    _write_csv(
        path,
        [
            LEGACY_HEADER,
            f"{STATE_CH_CSV},{STATE_TG_CSV},1800.0,33000.0,11,0.3",
            f"{STATE_CH_CSV},{STATE_TG_CSV},1700.0,31000.0,9,0.25",
        ],
    )

    postprocess_module.main([str(path)])
    assert (tmp_path / "mc_results.pdf").exists()
    assert (tmp_path / "mc_est.pdf").exists()
    assert (tmp_path / "mc_results.pdf").stat().st_size > 0
    assert (tmp_path / "mc_est.pdf").stat().st_size > 0
