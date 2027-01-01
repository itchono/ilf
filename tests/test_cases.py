"""Tests for the wide Monte Carlo case generator (spec D15)."""

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from ilf.studies.cases import (
    A_MAX,
    A_MIN,
    ANGLE_MAX,
    CASE_COLUMNS,
    CASE_SEED_DEFAULT,
    E_MAX,
    MAX_DELTA_ARGP,
    MAX_DELTA_I,
    MAX_DELTA_RAAN,
    RP_MIN,
    build_metadata,
    circular_offset,
    generate_cases,
    load_cases,
    load_cases_metadata,
    metadata_path_for,
    reflect_inclination,
    spawn_inclination,
    validate_cases,
    wrap_to_pi,
    write_cases,
)

ROOT = Path(__file__).resolve().parents[1]
GENERATE_SCRIPT = ROOT / "scripts" / "generate_cases.py"


def _load_generate_script():
    spec = importlib.util.spec_from_file_location(
        "_generate_cases_test_script", GENERATE_SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_generate_cases_is_deterministic_and_shape():
    first = generate_cases(6, seed=CASE_SEED_DEFAULT)
    second = generate_cases(6, seed=CASE_SEED_DEFAULT)
    other = generate_cases(6, seed=CASE_SEED_DEFAULT + 1)

    assert first.shape == (6, len(CASE_COLUMNS))
    np.testing.assert_array_equal(first, second)
    assert not np.allclose(first, other)
    np.testing.assert_array_equal(first[:, 0], np.arange(1, 7))


def test_generate_cases_matches_specified_draw_order():
    seed = 20261231
    expected = generate_cases(2, seed=seed)
    rng = np.random.default_rng(seed)

    for i in range(2):
        e_tg = rng.uniform(0.0, 0.05)
        a_tg = rng.uniform(max(A_MIN, RP_MIN / (1.0 - e_tg)), A_MAX)
        i_tg = rng.uniform(0.0, np.pi)
        raan_tg = rng.uniform(0.0, 2.0 * np.pi)
        argp_tg = rng.uniform(0.0, 2.0 * np.pi)
        nu_tg = rng.uniform(0.0, 2.0 * np.pi)

        e_ch = rng.uniform(0.0, 0.05)
        a_ch = rng.uniform(max(A_MIN, RP_MIN / (1.0 - e_ch)), A_MAX)
        delta_i = rng.uniform(-np.pi / 12.0, np.pi / 12.0)
        raw_i = i_tg + delta_i
        i_ch = -raw_i if raw_i < 0.0 else raw_i
        if i_ch > np.pi:
            i_ch = 2.0 * np.pi - i_ch
        raan_ch = (raan_tg + rng.uniform(-np.pi / 4.0, np.pi / 4.0)) % (
            2.0 * np.pi
        )
        argp_ch = (argp_tg + rng.uniform(-np.pi / 4.0, np.pi / 4.0)) % (
            2.0 * np.pi
        )
        nu_ch = rng.uniform(0.0, 2.0 * np.pi)

        np.testing.assert_allclose(
            expected[i],
            [
                i + 1,
                a_ch,
                e_ch,
                i_ch,
                raan_ch,
                argp_ch,
                nu_ch,
                a_tg,
                e_tg,
                i_tg,
                raan_tg,
                argp_tg,
                nu_tg,
            ],
            rtol=0.0,
            atol=1e-12,
        )


@pytest.mark.parametrize("seed", [0, 1, 20261231, 2**32 - 1, 987654321])
def test_generated_cases_satisfy_all_invariants(seed):
    data = generate_cases(200, seed=seed)
    validate_cases(data, require_sequential_ids=True)

    ch_a, ch_e = data[:, 1], data[:, 2]
    ch_i = data[:, 3]
    tg_a, tg_e = data[:, 7], data[:, 8]
    tg_i = data[:, 9]
    assert np.all((ch_a >= A_MIN) & (ch_a <= A_MAX))
    assert np.all((tg_a >= A_MIN) & (tg_a <= A_MAX))
    assert np.all((ch_e >= 0.0) & (ch_e <= E_MAX))
    assert np.all((tg_e >= 0.0) & (tg_e <= E_MAX))
    assert np.all(ch_a * (1.0 - ch_e) >= RP_MIN - 1e-6)
    assert np.all(tg_a * (1.0 - tg_e) >= RP_MIN - 1e-6)
    assert np.all((ch_i >= 0.0) & (ch_i <= np.pi))
    assert np.all((tg_i >= 0.0) & (tg_i <= np.pi))
    assert np.all(np.abs(ch_i - tg_i) <= MAX_DELTA_I + 1e-12)
    assert np.all(
        np.abs(wrap_to_pi(data[:, 4] - data[:, 10]))
        <= MAX_DELTA_RAAN + 1e-12
    )
    assert np.all(
        np.abs(wrap_to_pi(data[:, 5] - data[:, 11]))
        <= MAX_DELTA_ARGP + 1e-12
    )
    for col in (3, 4, 5, 6, 9, 10, 11, 12):
        assert np.all((data[:, col] >= 0.0) & (data[:, col] < ANGLE_MAX))


def test_reflection_and_wrap_edge_cases():
    assert wrap_to_pi(np.pi) == pytest.approx(-np.pi)
    assert wrap_to_pi(-np.pi) == pytest.approx(-np.pi)
    assert wrap_to_pi(3.0 * np.pi / 2.0) == pytest.approx(-np.pi / 2.0)
    assert wrap_to_pi(np.pi / 2.0) == pytest.approx(np.pi / 2.0)
    np.testing.assert_allclose(
        wrap_to_pi(np.array([0.0, 2.0 * np.pi, 2.5 * np.pi])),
        [0.0, 0.0, np.pi / 2.0],
        atol=1e-12,
    )

    assert reflect_inclination(-0.2) == pytest.approx(0.2)
    assert reflect_inclination(np.pi + 0.2) == pytest.approx(np.pi - 0.2)
    assert reflect_inclination(0.0) == pytest.approx(0.0)
    assert reflect_inclination(np.pi) == pytest.approx(np.pi)
    np.testing.assert_allclose(
        reflect_inclination(np.array([-0.1, 0.5, np.pi + 0.1])),
        [0.1, 0.5, np.pi - 0.1],
        atol=1e-12,
    )

    # Reflection preserves the bounded offset from anchors near the poles.
    assert spawn_inclination(0.0, -MAX_DELTA_I) == pytest.approx(MAX_DELTA_I)
    assert spawn_inclination(np.pi, MAX_DELTA_I) == pytest.approx(
        np.pi - MAX_DELTA_I
    )
    assert spawn_inclination(0.01, -0.02) == pytest.approx(0.01)
    assert spawn_inclination(np.pi - 0.01, 0.02) == pytest.approx(np.pi - 0.01)
    for anchor, delta in [
        (0.0, -MAX_DELTA_I),
        (0.05, MAX_DELTA_I),
        (np.pi, -MAX_DELTA_I),
        (np.pi - 0.05, -MAX_DELTA_I),
    ]:
        value = spawn_inclination(anchor, delta)
        assert 0.0 <= value <= np.pi
        assert abs(value - anchor) <= MAX_DELTA_I + 1e-12

    for anchor, offset in [
        (0.05, -MAX_DELTA_RAAN),
        (2.0 * np.pi - 0.05, MAX_DELTA_RAAN),
        (0.0, MAX_DELTA_RAAN),
        (1.234, 0.5),
    ]:
        value = circular_offset(anchor, offset)
        assert 0.0 <= value < 2.0 * np.pi
        assert wrap_to_pi(value - anchor) == pytest.approx(offset, abs=1e-12)

    # Floating-point modulo can produce exactly 2*pi for tiny negative sums;
    # circular_offset clamps it to 0.0 to preserve [0, 2*pi).
    assert circular_offset(0.0, -1e-17) == 0.0
    assert circular_offset(-1e-16, 0.0) == 0.0
    edge_values = circular_offset(
        np.array([0.0, -1e-16, 2.0 * np.pi]), np.array([-1e-17, 0.0, 0.0])
    )
    assert np.all(edge_values >= 0.0)
    assert np.all(edge_values < 2.0 * np.pi)


def test_validate_cases_rejects_invariant_violations():
    data = generate_cases(5, seed=7)

    bad_rp = data.copy()
    bad_rp[0, 1] = 7100e3
    bad_rp[0, 2] = 0.05
    with pytest.raises(ValueError, match="periapsis"):
        validate_cases(bad_rp)

    bad_inclination = data.copy()
    bad_inclination[1, 3] = np.pi + 0.1
    with pytest.raises(ValueError, match="inclination"):
        validate_cases(bad_inclination)

    bad_delta_i = data.copy()
    bad_delta_i[2, 9] = 0.0
    bad_delta_i[2, 3] = np.pi / 8.0
    with pytest.raises(ValueError, match="delta i"):
        validate_cases(bad_delta_i)

    bad_raan = data.copy()
    bad_raan[3, 10] = 0.0
    bad_raan[3, 4] = np.pi / 4.0 + 0.01
    with pytest.raises(ValueError, match="raan"):
        validate_cases(bad_raan)

    bad_argp = data.copy()
    bad_argp[4, 11] = 0.0
    bad_argp[4, 5] = -(np.pi / 4.0 + 0.01) % (2.0 * np.pi)
    with pytest.raises(ValueError, match="argp"):
        validate_cases(bad_argp)

    bad_angle = data.copy()
    bad_angle[0, 6] = 2.0 * np.pi
    with pytest.raises(ValueError, match="2\\*pi"):
        validate_cases(bad_angle)

    bad_nan = data.copy()
    bad_nan[0, 4] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        validate_cases(bad_nan)

    bad_ids = data.copy()
    bad_ids[1, 0] = 99.0
    with pytest.raises(ValueError, match="sequential"):
        validate_cases(bad_ids, require_sequential_ids=True)

    with pytest.raises(ValueError, match="shape"):
        validate_cases(data[:, :-1])

    with pytest.raises(ValueError, match="n must be"):
        generate_cases(0)


def test_csv_metadata_roundtrip_and_loader(tmp_path):
    output = tmp_path / "nested" / "cases_test.csv"
    expected = generate_cases(9, seed=4242)
    csv_path, meta_path = write_cases(output, 9, seed=4242)

    assert csv_path == output
    assert meta_path == metadata_path_for(output)
    assert meta_path.name == "cases_test.meta.json"

    lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == ",".join(CASE_COLUMNS)
    assert len(lines) == 10
    rows = list(csv.reader(lines))
    assert len(rows) == 10
    assert all(len(row) == len(CASE_COLUMNS) for row in rows)
    assert rows[1][0] == "1"
    assert [float(value) for value in rows[1][1:]] == pytest.approx(
        expected[0, 1:].tolist(), rel=0.0, abs=1e-12
    )

    loaded = load_cases(csv_path)
    np.testing.assert_allclose(loaded, expected, rtol=0.0, atol=1e-12)

    metadata = load_cases_metadata(csv_path)
    assert metadata == json.loads(meta_path.read_text(encoding="utf-8"))
    assert metadata["seed"] == 4242
    assert metadata["count"] == 9
    assert metadata["version"] == "1.0"
    assert metadata["draw_order"][0] == "tg_e"
    assert metadata["draw_order"][7] == "ch_a"
    assert metadata["ranges"]["a_m"] == [A_MIN, A_MAX]
    assert metadata["ranges"]["e"] == [0.0, E_MAX]
    assert metadata["ranges"]["i_rad"][1] == pytest.approx(np.pi)
    assert metadata["bounds"]["rp_min_m"] == RP_MIN
    assert metadata["bounds"]["delta_i_max_rad"] == pytest.approx(MAX_DELTA_I)
    assert metadata["bounds"]["delta_raan_max_rad"] == pytest.approx(
        MAX_DELTA_RAAN
    )
    assert metadata["bounds"]["delta_argp_max_rad"] == pytest.approx(
        MAX_DELTA_ARGP
    )
    assert build_metadata(9, 4242) == metadata


def test_load_cases_rejects_bad_header(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("case_id,ch_a\n1,7000000\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected cases CSV header"):
        load_cases(path)


def test_generate_cases_cli(tmp_path):
    module = _load_generate_script()
    output = tmp_path / "cli_cases.csv"

    defaults = module.parse_args([])
    assert defaults.n == 10000
    assert defaults.seed == CASE_SEED_DEFAULT
    assert defaults.output == Path("results/cases_wide_10000.csv")

    with pytest.raises(SystemExit):
        module.parse_args(["--n", "0"])

    module.main(["--n", "7", "--seed", "123", "--output", str(output)])
    assert output.exists()
    meta = metadata_path_for(output)
    assert meta.exists()
    np.testing.assert_allclose(
        load_cases(output), generate_cases(7, seed=123), rtol=0.0, atol=1e-12
    )
    meta_data = json.loads(meta.read_text(encoding="utf-8"))
    assert meta_data["count"] == 7
    assert meta_data["seed"] == 123
