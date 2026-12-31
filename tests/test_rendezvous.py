import subprocess
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from ilf.converters import keplerian_to_mee, mee_to_cartesian
from ilf.guidance import IQLaw
from ilf.guidance.phasing import (
    augment_target_naasz,
    delta_angle,
    naasz_target_sma,
    wrap_to_pi,
)
from ilf.lambert import solve_lambert
from ilf.maneuvers import apply_lambert_terminal, plan_lambert_rendezvous
from ilf.nondim import MU_EARTH
from ilf.orbit import propagate_lagrange_dim
from ilf.rendezvous import (
    RendezvousConfig,
    RendezvousResult,
    assemble_stage,
    plan_terminal_stage,
    run_rendezvous,
)
from ilf.sequence import ImpulseSequence
from ilf.sim.rendezvous_sim import propagate_discrete_guidance_rendezvous
from ilf.trajectory import DiscreteResult, Trajectory

KEP0_CHASER = np.array([7164040.5518, 0.0019, 1.5079, 2.8765, 0.8909, 5.3923])
KEP0_TARGET = np.array([6989199.3166, 0.0030, 1.5081, 2.6417, 2.1655, 1.8687])


def _circular_states(
    radius: float = 7000e3, phase: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Return position and velocity on a circular equatorial orbit."""
    speed = np.sqrt(MU_EARTH / radius)
    r = radius * np.array([np.cos(phase), np.sin(phase), 0.0])
    v = speed * np.array([-np.sin(phase), np.cos(phase), 0.0])
    return r, v


def test_wrap_to_pi_and_delta_angle():
    assert np.isclose(float(wrap_to_pi(3 * np.pi / 2)), -np.pi / 2)
    assert np.isclose(float(wrap_to_pi(-3 * np.pi / 2)), np.pi / 2)

    angles = jnp.array([0.0, 3 * np.pi / 2, -3 * np.pi / 2, 5 * np.pi])
    wrapped = np.asarray(wrap_to_pi(angles))
    assert np.all(wrapped >= -np.pi)
    assert np.all(wrapped < np.pi)

    expected = 2.9 - (-2.9) - 2 * np.pi
    assert np.isclose(float(delta_angle(2.9, -2.9)), expected)


def test_naasz_target_sma_formula_and_guard():
    a_t = 1.1
    k = 0.005
    d_l = 0.3
    expected = (a_t ** (-1.5) - k * d_l) ** (-2 / 3)
    got = float(naasz_target_sma(a_t, d_l, k))
    assert np.isclose(got, expected, rtol=1e-12)
    assert np.isclose(float(naasz_target_sma(a_t, 0.0, k)), a_t, rtol=1e-12)

    # Chaser ahead (dL > 0) gets a larger target SMA to slow down.
    assert float(naasz_target_sma(a_t, 0.3, k)) > a_t
    assert float(naasz_target_sma(a_t, -0.3, k)) < a_t

    # Non-positive base is floored so the augmented SMA stays positive.
    guarded = float(naasz_target_sma(1.0, 1000.0, 1.0))
    assert np.isfinite(guarded)
    assert np.isclose(guarded, (0.5) ** (-2 / 3), rtol=1e-12)


def test_augment_target_naasz_preserves_target_elements():
    chaser_mee = jnp.array([1.1, 0.01, 0.02, 0.03, 0.04, 1.0])
    target_mee = jnp.array([1.0, 0.11, 0.12, 0.13, 0.14, -2.7])
    out = np.asarray(augment_target_naasz(chaser_mee, target_mee, 0.005))

    d_l = (1.0 - (-2.7) + np.pi) % (2 * np.pi) - np.pi
    expected_a = (1.0 ** (-1.5) - 0.005 * d_l) ** (-2 / 3)
    assert np.isclose(out[0], expected_a, rtol=1e-12)
    assert np.allclose(out[1:5], np.asarray(target_mee)[1:5])
    assert np.isclose(out[5], 1.0)


def test_lambert_zero_rev_roundtrip():
    r1, _ = _circular_states(phase=0.0)
    r2, _ = _circular_states(phase=np.deg2rad(30.0))
    tof = 1800.0

    v1, v2 = solve_lambert(r1, r2, tof, MU_EARTH, revs=0)
    v1 = np.asarray(v1)
    v2 = np.asarray(v2)
    r_arr, v_arr = propagate_lagrange_dim(tof, r1, v1, MU_EARTH)
    r_arr = np.asarray(r_arr)
    v_arr = np.asarray(v_arr)

    assert np.linalg.norm(r_arr - r2) / np.linalg.norm(r2) < 1e-6
    assert np.linalg.norm(v_arr - v2) / np.linalg.norm(v2) < 1e-6


@pytest.mark.parametrize("is_low_path", [True, False])
def test_lambert_multirev_roundtrip(is_low_path: bool):
    radius = 7000e3
    r1, _ = _circular_states(radius, phase=0.0)
    r2, _ = _circular_states(radius, phase=np.deg2rad(30.0))
    period = 2 * np.pi * np.sqrt(radius**3 / MU_EARTH)
    tof = 3.0 * period

    v1, v2 = solve_lambert(
        r1, r2, tof, MU_EARTH, revs=2, is_low_path=is_low_path
    )
    v1 = np.asarray(v1)
    v2 = np.asarray(v2)
    assert np.all(np.isfinite(v1))
    assert np.all(np.isfinite(v2))

    r_arr, v_arr = propagate_lagrange_dim(tof, r1, v1, MU_EARTH)
    r_arr = np.asarray(r_arr)
    v_arr = np.asarray(v_arr)
    assert np.linalg.norm(r_arr - r2) / np.linalg.norm(r2) < 1e-6
    assert np.linalg.norm(v_arr - v2) / np.linalg.norm(v2) < 1e-6


def test_plan_lambert_rendezvous_matched_orbit_phase():
    radius = 7000e3
    period = 2 * np.pi * np.sqrt(radius**3 / MU_EARTH)
    r_c, v_c = _circular_states(radius, phase=0.0)
    r_t, v_t = _circular_states(radius, phase=np.deg2rad(30.0))
    tof = 2.0 * period

    plan = plan_lambert_rendezvous(
        r_c,
        v_c,
        r_t,
        v_t,
        tof,
        mu=MU_EARTH,
        revs_candidates=(1, 2),
        is_low_paths=(True, False),
    )

    r_tf, v_tf = propagate_lagrange_dim(tof, r_t, v_t, MU_EARTH)
    r_tf = np.asarray(r_tf)
    v_tf = np.asarray(v_tf)
    assert np.allclose(plan.r_target_final, r_tf, rtol=1e-10)
    assert np.allclose(plan.v_target_final, v_tf, rtol=1e-10)
    assert plan.revs == 2
    assert len(plan.candidates) == 4

    # Apply the first impulse, propagate the transfer, then match velocity.
    r_arr, v_arr = propagate_lagrange_dim(tof, r_c, v_c + plan.dv1, MU_EARTH)
    r_arr = np.asarray(r_arr)
    v_arr = np.asarray(v_arr)
    assert np.linalg.norm(r_arr - plan.r_target_final) / np.linalg.norm(
        plan.r_target_final
    ) < 1e-6
    assert np.linalg.norm((v_arr + plan.dv2) - plan.v_target_final) / (
        np.linalg.norm(plan.v_target_final)
    ) < 1e-6
    assert np.isclose(
        plan.total_dv,
        np.linalg.norm(plan.dv1) + np.linalg.norm(plan.dv2),
        rtol=1e-12,
    )
    assert plan.position_residual < 1e-6
    assert plan.velocity_residual < 1e-6
    assert plan.final_velocity_match_residual < 1e-6

    with pytest.raises(ValueError):
        plan_lambert_rendezvous(
            r_c,
            v_c,
            r_t,
            v_t,
            0.0,
            mu=MU_EARTH,
            revs_candidates=(0,),
        )


def test_apply_lambert_terminal_merges_and_appends():
    r0 = np.array([7000e3, 0.0, 0.0])
    v0 = np.array([0.0, 7.5e3, 0.0])
    sequence = ImpulseSequence(
        r0=r0,
        v0=v0,
        impulse_times=jnp.array([10.0, 20.0]),
        impulse_vals=jnp.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
        mu=MU_EARTH,
    )
    clf_values = np.array([1.0, 0.5, 0.1])
    dv1 = np.array([0.5, 0.0, 0.0])
    dv2 = np.array([0.0, 0.2, 0.0])

    merged, merged_clf = apply_lambert_terminal(
        sequence, clf_values, dv1, dv2, 100.0
    )
    assert np.allclose(np.asarray(merged.impulse_times), [10.0, 20.0, 120.0])
    assert np.allclose(
        np.asarray(merged.impulse_vals),
        [[1.0, 0.0, 0.0], [2.5, 0.0, 0.0], [0.0, 0.2, 0.0]],
    )
    assert merged_clf.shape == (4,)
    assert merged_clf[-1] == 0.0

    empty = ImpulseSequence(
        r0=r0,
        v0=v0,
        impulse_times=jnp.zeros((0,)),
        impulse_vals=jnp.zeros((0, 3)),
        mu=MU_EARTH,
    )
    merged_empty, clf_empty = apply_lambert_terminal(
        empty, np.array([0.2]), dv1, dv2, 50.0
    )
    assert np.allclose(np.asarray(merged_empty.impulse_times), [0.0, 50.0])
    assert np.asarray(merged_empty.impulse_vals).shape == (2, 3)
    assert clf_empty.shape == (3,)


def test_rendezvous_sim_phasing_smoke():
    mee0 = keplerian_to_mee(KEP0_CHASER)
    meet = keplerian_to_mee(KEP0_TARGET)
    guidance = IQLaw(
        params={
            "woe": np.ones(5),
            "kp": 100.0,
            "wp": 1.0,
            "rp_min": 6878e3,
            "deadband": np.zeros(5),
        },
        gamma=100.0,
    )

    result = propagate_discrete_guidance_rendezvous(
        guidance,
        initial_state=mee0,
        target_state=meet,
        conv_tol=1e-12,
        max_steps=2,
        phasing_k=0.005,
    )
    assert isinstance(result, DiscreteResult)
    sequence = result.sequence
    assert len(sequence) == 2
    assert np.asarray(result.clf_values).shape == (3,)
    assert np.all(np.isfinite(np.asarray(sequence.impulse_vals)))
    assert np.all(np.diff(np.asarray(sequence.impulse_times)) > 0.0)

    assert result.trajectory.state_type == "cartesian"
    assert result.target_trajectory is not None
    assert result.target_trajectory.state_type == "cartesian"
    assert np.allclose(result.trajectory.times, result.target_trajectory.times)
    assert result.trajectory.times[0] == 0.0
    assert result.trajectory.times[-1] == pytest.approx(
        float(sequence.impulse_times[-1])
    )
    pos_imp, vel_imp = sequence.pos_vel_at_impulses
    expected_final = np.concatenate(
        [np.asarray(pos_imp[-1]), np.asarray(vel_imp[-1])]
    )
    assert np.allclose(result.trajectory.states[-1], expected_final, atol=1e-6)
    target_cart0 = np.asarray(mee_to_cartesian(meet, MU_EARTH), dtype=float)
    assert np.allclose(
        result.target_trajectory.states[0], target_cart0, atol=1e-6
    )

    extras = result.extras
    assert extras["steps_executed"] == 2
    assert np.asarray(extras["phase_diff_before"]).shape == (2,)
    assert np.all(np.abs(np.asarray(extras["phase_diff_before"])) <= np.pi)
    # Diagnostics are exposed in SI/radian units, not canonical LU.
    aug_sma = np.asarray(extras["augmented_target_sma"])
    actual_sma = np.asarray(extras["actual_target_sma"])
    assert aug_sma.shape == (2,)
    assert 6.0e6 < aug_sma[0] < 9.0e6
    assert aug_sma[0] > actual_sma[0]
    chaser_mee = np.asarray(extras["chaser_mee_at_impulse"])
    assert chaser_mee.shape == (2, 6)
    assert chaser_mee[0, 0] > 1.0e6
    assert np.asarray(extras["separation_at_impulse"]).shape == (2,)
    assert np.allclose(extras["clf_after"], np.asarray(result.clf_values)[1:])
    assert extras["final_clf"] == result.metadata["final_clf"]
    assert extras["converged"] == result.metadata["converged"]
    assert result.metrics.n_impulses == 2

    result_no = propagate_discrete_guidance_rendezvous(
        guidance,
        initial_state=mee0,
        target_state=meet,
        conv_tol=1e-12,
        max_steps=2,
        phasing_k=0.0,
    )
    assert len(result_no.sequence) == 2
    assert isinstance(result_no, DiscreteResult)
    assert np.allclose(
        result_no.extras["augmented_target_sma"],
        result_no.extras["actual_target_sma"],
    )


def test_rendezvous_config_modes_and_validation():
    hybrid = RendezvousConfig.from_mode("hybrid")
    assert hybrid.phasing_during_iqlaw is True
    assert hybrid.lambert_terminal is True
    assert hybrid.mode == "hybrid"
    assert hybrid.effective_phasing_k == pytest.approx(0.005)

    traditional = RendezvousConfig.from_mode("traditional", phasing_k=0.01)
    assert traditional.phasing_during_iqlaw is False
    assert traditional.lambert_terminal is True
    assert traditional.mode == "traditional"
    assert traditional.effective_phasing_k == 0.0

    direct = RendezvousConfig.from_mode("direct")
    assert direct.phasing_during_iqlaw is True
    assert direct.lambert_terminal is False
    assert direct.mode == "direct"
    assert direct.effective_phasing_k == pytest.approx(0.005)

    with pytest.raises(ValueError):
        RendezvousConfig.from_mode("unknown")
    with pytest.raises(ValueError):
        RendezvousConfig(phasing_during_iqlaw=False, lambert_terminal=False)
    with pytest.raises(ValueError):
        RendezvousConfig.from_mode("hybrid", n_revs=0)
    with pytest.raises(ValueError):
        RendezvousConfig(max_steps=0)
    with pytest.raises(ValueError):
        RendezvousConfig(trajectory_samples=1)


def test_circular_coplanar_plan_and_assemble_stage():
    radius = 7000e3
    period = 2 * np.pi * np.sqrt(radius**3 / MU_EARTH)
    chaser0 = np.concatenate(_circular_states(radius, 0.0))
    target0 = np.concatenate(_circular_states(radius, np.deg2rad(30.0)))
    t_last = 100.0
    sequence = ImpulseSequence(
        r0=jnp.asarray(chaser0[:3]),
        v0=jnp.asarray(chaser0[3:]),
        impulse_times=jnp.asarray([t_last]),
        impulse_vals=jnp.zeros((1, 3)),
        mu=MU_EARTH,
    )
    times = np.linspace(0.0, t_last, 21)
    chaser_traj = sequence.to_trajectory(times=times)
    target_states = []
    for t_eval in times:
        r, v = propagate_lagrange_dim(
            float(t_eval), target0[:3], target0[3:], MU_EARTH
        )
        target_states.append(
            np.concatenate([np.asarray(r), np.asarray(v)])
        )
    target_traj = Trajectory(
        times=times,
        states=np.asarray(target_states),
        state_type="cartesian",
    )
    iqlaw_result = DiscreteResult(
        sequence=sequence,
        trajectory=chaser_traj,
        target_trajectory=target_traj,
        clf_values=np.array([1.0, 0.5]),
        extras={"converged": True, "steps_executed": 1, "final_clf": 0.5},
        metadata={
            "conv_tol": 1e-6,
            "phasing_k": 0.0,
            "converged": True,
            "mu": MU_EARTH,
        },
    )

    plan = plan_terminal_stage(iqlaw_result, n_revs=1, mu=MU_EARTH)
    assert plan.revs == 1
    assert plan.is_low_path is True
    assert plan.tof == pytest.approx(period, rel=1e-9)
    assert plan.position_residual < 1e-6
    assert plan.velocity_residual < 1e-6
    assert plan.final_velocity_match_residual < 1e-6

    result = assemble_stage(
        iqlaw_result, plan, mu=MU_EARTH, trajectory_samples=41
    )
    assert isinstance(result, RendezvousResult)
    assert result.lambert_plan is plan
    assert result.iqlaw_result is iqlaw_result
    assert result.metrics.n_impulses == 2
    assert result.metrics.total_dv == pytest.approx(plan.total_dv, rel=1e-12)
    assert result.metrics.total_tof == pytest.approx(
        t_last + plan.tof, rel=1e-12
    )
    assert result.clf_values.shape == (3,)
    assert result.clf_values[-1] == 0.0
    assert result.final_separation_m < 1e-3
    assert abs(result.final_phase_diff_rad) < 1e-6
    assert result.final_velocity_error < 1e-4

    direct = assemble_stage(
        iqlaw_result, None, mu=MU_EARTH, trajectory_samples=41
    )
    assert direct.lambert_plan is None
    assert direct.metrics.n_impulses == 1
    assert direct.metrics.total_tof == pytest.approx(t_last, rel=1e-12)


def test_run_rendezvous_mode_semantics():
    kwargs = {
        "max_steps": 2,
        "n_revs": 1,
        "conv_tol": 1e-12,
        "trajectory_samples": 21,
    }
    hybrid = run_rendezvous(RendezvousConfig.from_mode("hybrid", **kwargs))
    traditional = run_rendezvous(
        RendezvousConfig.from_mode("traditional", **kwargs)
    )
    direct = run_rendezvous(RendezvousConfig.from_mode("direct", **kwargs))

    for result, mode in (
        (hybrid, "hybrid"),
        (traditional, "traditional"),
        (direct, "direct"),
    ):
        assert isinstance(result, RendezvousResult)
        assert result.config is not None
        assert result.config.mode == mode
        assert result.mode == mode
        assert result.iqlaw_result is not None
        assert isinstance(result.iqlaw_result, DiscreteResult)
        assert len(result.iqlaw_result.sequence) == 2
        assert result.target_trajectory is not None
        assert result.metadata["n_iqlaw"] == 2

    assert direct.lambert_plan is None
    assert len(direct.sequence) == len(direct.iqlaw_result.sequence)
    assert hybrid.lambert_plan is not None
    assert traditional.lambert_plan is not None
    assert len(hybrid.sequence) == len(hybrid.iqlaw_result.sequence) + 1
    assert len(traditional.sequence) == len(traditional.iqlaw_result.sequence) + 1

    # Hybrid and direct share the phasing-enabled IQLaw stage.
    assert np.allclose(
        np.asarray(hybrid.iqlaw_result.sequence.impulse_times),
        np.asarray(direct.iqlaw_result.sequence.impulse_times),
    )
    assert np.allclose(
        np.asarray(hybrid.iqlaw_result.sequence.impulse_vals),
        np.asarray(direct.iqlaw_result.sequence.impulse_vals),
    )
    # Traditional disables phasing during the IQLaw stage.
    assert hybrid.iqlaw_result.metadata["phasing_k"] == pytest.approx(0.005)
    assert traditional.iqlaw_result.metadata["phasing_k"] == 0.0
    assert np.allclose(
        traditional.iqlaw_result.extras["augmented_target_sma"],
        traditional.iqlaw_result.extras["actual_target_sma"],
    )


def test_iqlaw_rendezvous_script_smoke(tmp_path: Path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "iqlaw_rendezvous.py"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--mode",
            "direct",
            "--max-steps",
            "1",
            "--output-dir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "Total delta-v" in result.stdout
    for suffix in (
        "table.tex",
        "trajectory.pdf",
        "elements.pdf",
        "phase.pdf",
        "impulses.pdf",
    ):
        path = tmp_path / f"rendezvous_direct_{suffix}"
        assert path.exists()
        assert path.stat().st_size > 0
        if suffix.endswith(".pdf"):
            assert path.read_bytes().startswith(b"%PDF-")
