"""Tests for the J2 fixed-target strong50 paper assets."""

import csv
import importlib.util
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from matplotlib import pyplot as plt

from ilf.converters import cartesian_to_mee
from ilf.nondim import MU_EARTH
from ilf.rendezvous import J2_RENDEZVOUS_CASES, get_j2_rendezvous_case
from ilf.sequence import ImpulseSequence
from ilf.trajectory import DiscreteResult, Trajectory

SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "paper_j2_fixed_target.py"
)


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "paper_j2_fixed_target_script", SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def module():
    return _load_script()


def _circular_cart_si(
    radius: float = 7000e3, phase: float = 0.0
) -> np.ndarray:
    speed = np.sqrt(MU_EARTH / radius)
    r = radius * np.array([np.cos(phase), np.sin(phase), 0.0])
    v = speed * np.array([-np.sin(phase), np.cos(phase), 0.0])
    return np.concatenate([r, v])


def _metrics_row(module, *, j2_enabled: bool) -> dict:
    row = {column: None for column in module.METRICS_COLUMNS}
    row.update(
        {
            "case": "strong50",
            "j2_enabled": j2_enabled,
            "law": "iqlaw",
            "gamma": 100.0,
            "max_steps": 50,
            "conv_tol": 1e-6,
            "propagate_target": False,
            "n_impulses": 11 if j2_enabled else 7,
            "total_dv_ms": 2043.38 if j2_enabled else 2011.59,
            "total_tof_s": 40007.0 if j2_enabled else 24801.2,
            "total_tof_h": 11.113 if j2_enabled else 6.889,
            "initial_clf": 0.051,
            "final_clf": 4.09e-7 if j2_enabled else 2.51e-7,
            "converged": True,
            "propagation_status": "ok",
            "n_propagations": 11 if j2_enabled else 7,
            "total_solver_steps": 437 if j2_enabled else 268,
            "max_solver_steps": 66 if j2_enabled else 65,
            "total_rejected_steps": 38 if j2_enabled else 25,
            "j2_solver": "Tsit5",
            "j2_rtol": 1e-8,
            "j2_atol": 1e-8,
            "j2_max_steps": 4096,
            "final_rel_sma_error": 2e-4,
            "final_max_abs_mee_error": 6e-4,
            "final_kep_a_km": 7001.5 if j2_enabled else 6995.7,
            "final_kep_e": 0.0105 if j2_enabled else 0.0101,
            "final_kep_i_deg": 50.01,
            "final_kep_raan_deg": 34.35,
            "final_kep_argp_deg": 67.05,
            "wall_s": 0.5,
        }
    )
    return row


def _fake_run(module, *, j2_enabled: bool):
    n = 6
    times_h = np.linspace(0.0, 3.0 if j2_enabled else 2.0, n)
    elements = {
        "a": np.linspace(7200e3, 7000e3, n),
        "e": np.linspace(0.02, 0.01, n),
        "i": np.linspace(np.deg2rad(49.0), np.deg2rad(50.0), n),
        "raan": np.linspace(-0.2, 6.5, n),
        "argp": np.linspace(-0.1, 7.0, n),
    }
    target_elements = {
        "a": 7000e3,
        "e": 0.01,
        "i": np.deg2rad(50.0),
        "raan": 0.6,
        "argp": 1.2,
    }
    return module.J2FixedTargetRun(
        key="on" if j2_enabled else "off",
        label="J2 on" if j2_enabled else "J2 off",
        color="tab:orange" if j2_enabled else "tab:blue",
        j2_enabled=j2_enabled,
        times_h=times_h,
        elements=elements,
        target_elements=target_elements,
        clf_values=np.geomspace(0.05, 4e-7, n),
        clf_times_h=np.linspace(0.0, times_h[-1], n),
        metrics=_metrics_row(module, j2_enabled=j2_enabled),
    )


def test_strong50_preset_and_cli_defaults(module):
    assert np.allclose(
        module.STRONG50_CHASER,
        [7200e3, 0.02, 0.855211333, 0.9, 0.5, 5.0],
        rtol=0.0,
        atol=1e-9,
    )
    assert np.allclose(
        module.STRONG50_TARGET,
        [7000e3, 0.01, 0.872664626, 0.6, 1.2, 1.5],
        rtol=0.0,
        atol=1e-9,
    )
    for kep in (module.STRONG50_CHASER, module.STRONG50_TARGET):
        assert kep[0] * (1.0 - kep[1]) >= 6878e3
    assert np.degrees(module.STRONG50_CHASER[2]) == pytest.approx(
        49.0, abs=1e-5
    )
    assert np.degrees(module.STRONG50_TARGET[2]) == pytest.approx(
        50.0, abs=1e-5
    )

    args = module.parse_args([])
    assert args.case == "strong50"
    assert args.output_dir == Path("results/paper_assets/j2")
    assert args.gamma == pytest.approx(100.0)
    assert args.max_steps == 50
    assert args.conv_tol == pytest.approx(1e-6)
    assert args.j2_rtol == pytest.approx(1e-8)
    assert args.j2_atol == pytest.approx(1e-8)
    assert args.j2_max_steps == 4096
    assert args.j2_solver == "Tsit5"
    assert args.trajectory_samples == 500

    for bad in (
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


def test_j2_case_presets_are_copied_and_shared(module):
    assert tuple(J2_RENDEZVOUS_CASES) == (
        "paper",
        "strong50",
        "high70",
    )
    strong50_chaser, strong50_target = get_j2_rendezvous_case("strong50")
    paper_chaser, paper_target = get_j2_rendezvous_case("paper")
    assert np.allclose(strong50_chaser, module.STRONG50_CHASER)
    assert np.allclose(strong50_target, module.STRONG50_TARGET)
    assert paper_chaser.shape == (6,)
    assert paper_target.shape == (6,)
    strong50_chaser[0] = 1.0
    refreshed, _ = get_j2_rendezvous_case("strong50")
    assert refreshed[0] == pytest.approx(7200e3)
    with pytest.raises(ValueError, match="Unknown J2 rendezvous case"):
        get_j2_rendezvous_case("mars")


def test_build_fixed_target_figure_layout_colors_legend(module, tmp_path):
    off = _fake_run(module, j2_enabled=False)
    on = _fake_run(module, j2_enabled=True)
    fig = module.build_j2_fixed_target_figure(
        off, on, conv_tol=1e-6
    )
    assert len(fig.axes) == 6
    assert all(ax.get_title() == "" for ax in fig.axes)
    assert [ax.get_ylabel() for ax in fig.axes[:5]] == [
        "a (km)",
        "e",
        "i (deg)",
        r"$\Omega$ (deg)",
        r"$\omega$ (deg)",
    ]
    assert fig.axes[5].get_ylabel() == "CLF"
    assert fig.axes[5].get_yscale() == "log"
    assert [ax.get_xlabel() for ax in fig.axes[3:]] == [
        "Time (h)",
        "Time (h)",
        "Time (h)",
    ]

    for ax in fig.axes[:5]:
        colors = {line.get_color() for line in ax.lines}
        assert {"tab:blue", "tab:orange"} <= colors
        target_lines = [
            line
            for line in ax.lines
            if line.get_color() == "black"
            and line.get_linestyle() == "--"
        ]
        assert len(target_lines) == 1
    for ax in (fig.axes[3], fig.axes[4]):
        for line in ax.lines:
            data = np.asarray(line.get_ydata(), dtype=float)
            assert np.all((data >= 0.0) & (data <= 360.0))

    clf_colors = {line.get_color() for line in fig.axes[5].lines}
    assert {"tab:blue", "tab:orange"} <= clf_colors
    assert any(
        line.get_linestyle() == ":"
        and line.get_color() == "0.5"
        for line in fig.axes[5].lines
    )

    assert len(fig.legends) == 1
    labels = [text.get_text() for text in fig.legends[0].get_texts()]
    assert labels == ["J2 off", "J2 on", "Target", "Tolerance"]
    plt.close(fig)

    pdf_path = tmp_path / "j2_fixed_target.pdf"
    out = module.build_j2_fixed_target_figure(
        off, on, conv_tol=1e-6, save_path=pdf_path
    )
    plt.close(out)
    payload = pdf_path.read_bytes()
    assert payload.startswith(b"%PDF-")
    assert len(payload) > 1000


def test_run_fixed_target_case_forwards_settings_and_builds_metrics(
    module, monkeypatch
):
    chaser0 = _circular_cart_si(radius=7200e3, phase=0.0)
    chaser1 = _circular_cart_si(radius=7100e3, phase=0.1)
    chaser2 = _circular_cart_si(radius=7000e3, phase=0.2)
    target = _circular_cart_si(radius=7000e3, phase=0.2)
    times = np.array([0.0, 100.0, 200.0])
    trajectory = Trajectory(
        times=times,
        states=np.vstack([chaser0, chaser1, chaser2]),
        state_type="cartesian",
    )
    target_trajectory = Trajectory(
        times=times,
        states=np.tile(target, (3, 1)),
        state_type="cartesian",
    )
    sequence = ImpulseSequence(
        r0=jnp.asarray(chaser0[:3]),
        v0=jnp.asarray(chaser0[3:]),
        impulse_times=jnp.asarray([100.0, 200.0]),
        impulse_vals=jnp.asarray([[10.0, 0.0, 0.0], [5.0, 0.0, 0.0]]),
        mu=MU_EARTH,
    )
    extras = {
        "chaser_mee_initial": np.asarray(
            cartesian_to_mee(jnp.asarray(chaser0), MU_EARTH), dtype=float
        ),
        "target_mee_initial": np.asarray(
            cartesian_to_mee(jnp.asarray(target), MU_EARTH), dtype=float
        ),
        "chaser_mee_final": np.asarray(
            cartesian_to_mee(jnp.asarray(chaser2), MU_EARTH), dtype=float
        ),
        "target_mee_final": np.asarray(
            cartesian_to_mee(jnp.asarray(target), MU_EARTH), dtype=float
        ),
        "final_clf": 4.0e-7,
        "converged": True,
        "propagation_status": "ok",
        "n_propagations": 2,
        "total_solver_steps": 20,
        "max_solver_steps": 12,
        "total_rejected_steps": 3,
        "j2_solver": "Tsit5",
        "j2_rtol": 1e-8,
        "j2_atol": 1e-8,
        "j2_max_steps": 4096,
    }
    fake_result = DiscreteResult(
        sequence=sequence,
        trajectory=trajectory,
        target_trajectory=target_trajectory,
        clf_values=np.array([0.1, 0.01, 4.0e-7]),
        extras=extras,
        metadata={},
    )
    captured = {}

    def _fake_propagate(guidance, initial_state, target_state, **kwargs):
        captured["guidance"] = guidance
        captured["initial_state"] = np.asarray(initial_state)
        captured["target_state"] = np.asarray(target_state)
        captured.update(kwargs)
        return fake_result

    monkeypatch.setattr(
        module, "propagate_discrete_guidance_j2", _fake_propagate
    )
    args = module.parse_args(
        [
            "--gamma",
            "55",
            "--max-steps",
            "9",
            "--conv-tol",
            "1e-5",
            "--j2-rtol",
            "1e-7",
            "--j2-atol",
            "1e-7",
            "--j2-max-steps",
            "1024",
            "--trajectory-samples",
            "33",
        ]
    )
    run = module.run_fixed_target_case("strong50", True, args)
    assert captured["j2_enabled"] is True
    assert captured["propagate_target"] is False
    assert captured["conv_tol"] == pytest.approx(1e-5)
    assert captured["max_steps"] == 9
    assert captured["j2_rtol"] == pytest.approx(1e-7)
    assert captured["j2_atol"] == pytest.approx(1e-7)
    assert captured["j2_max_steps"] == 1024
    assert captured["trajectory_samples"] == 33
    assert captured["initial_state"].shape == (6,)
    assert captured["target_state"].shape == (6,)

    assert run.key == "on"
    assert run.label == "J2 on"
    assert run.color == "tab:orange"
    assert run.times_h.shape == (3,)
    assert set(run.elements) == {"a", "e", "i", "raan", "argp"}
    assert run.metrics["case"] == "strong50"
    assert run.metrics["j2_enabled"] is True
    assert run.metrics["n_impulses"] == 2
    assert run.metrics["total_dv_ms"] == pytest.approx(15.0)
    assert run.metrics["total_tof_h"] == pytest.approx(200.0 / 3600.0)
    assert run.metrics["final_clf"] == pytest.approx(4.0e-7)
    assert run.metrics["converged"] is True
    assert run.metrics["propagation_status"] == "ok"
    assert run.metrics["propagate_target"] is False
    assert run.metrics["wall_s"] >= 0.0


def test_main_writes_figure_and_metrics_with_fake_runs(
    module, monkeypatch, tmp_path
):
    off = _fake_run(module, j2_enabled=False)
    on = _fake_run(module, j2_enabled=True)

    def _fake_run_case(case_name, j2_enabled, args):
        assert case_name == "strong50"
        return on if j2_enabled else off

    monkeypatch.setattr(module, "run_fixed_target_case", _fake_run_case)
    out_dir = tmp_path / "j2"
    result = module.main(["--output-dir", str(out_dir)])
    assert result["figure_pdf"] == out_dir / "j2_fixed_target.pdf"
    assert result["metrics_csv"] == out_dir / "j2_fixed_target_metrics.csv"
    assert result["figure_pdf"].read_bytes().startswith(b"%PDF-")
    with result["metrics_csv"].open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == module.METRICS_COLUMNS
        rows = list(reader)
    assert len(rows) == 2
    assert [row["j2_enabled"] for row in rows] == ["false", "true"]
    assert [row["case"] for row in rows] == ["strong50", "strong50"]
    assert rows[0]["propagate_target"] == "false"
    assert float(rows[0]["total_dv_ms"]) == pytest.approx(2011.59)
    assert float(rows[1]["total_dv_ms"]) == pytest.approx(2043.38)


def test_script_source_headless_and_explicit_colors():
    source = SCRIPT_PATH.read_text(encoding="utf-8")
    assert 'matplotlib.use("Agg")' in source
    assert "plt.show" not in source
    assert "set_title" not in source
    assert "suptitle" not in source
    assert "FIG_LARGE" in source
    assert "tab:blue" in source
    assert "tab:orange" in source
    assert "black" in source
    assert "propagate_target" in source
    assert "propagate_discrete_guidance_j2" in source
