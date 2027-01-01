"""Tests for the J2-enabled moving-target rendezvous simulator."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ilf.converters import (
    keplerian_to_cartesian,
    keplerian_to_mee,
)
from ilf.guidance import ICCM, IQLaw
from ilf.guidance.framework import DiscreteGuidance
from ilf.guidance.laws import register_guidance_law
from ilf.guidance.phasing import wrap_to_pi
from ilf.j2 import J2_EARTH, propagate_j2
from ilf.nondim import LU, MU_EARTH, TU
from ilf.orbit import propagate_lagrange_cart
from ilf.sim import (
    propagate_discrete_guidance_rendezvous,
    propagate_discrete_guidance_rendezvous_j2,
)

KEP0_CHASER = np.array([7164040.5518, 0.0019, 1.5079, 2.8765, 0.8909, 5.3923])
KEP0_TARGET = np.array([6989199.3166, 0.0030, 1.5081, 2.6417, 2.1655, 1.8687])
STRONG50_CHASER = np.array(
    [7200e3, 0.02, 0.855211333, 0.9, 0.5, 5.0]
)
STRONG50_TARGET = np.array(
    [7000e3, 0.01, 0.872664626, 0.6, 1.2, 1.5]
)
HIGH70_CHASER = np.array(
    [7800e3, 0.03, 1.221730476, 2.0, 0.4, 3.0]
)
HIGH70_TARGET = np.array(
    [7600e3, 0.04, 1.195550538, 2.3, 1.1, 0.8]
)

CASES = {
    "paper": (KEP0_CHASER, KEP0_TARGET),
    "strong50": (STRONG50_CHASER, STRONG50_TARGET),
    "high70": (HIGH70_CHASER, HIGH70_TARGET),
}

# Shared static settings keep the JIT cache warm across tests.
STAGE_MAX_STEPS = 20
STAGE_CONV_TOL = 1e-6
DIRECT_MAX_STEPS = 50
DIRECT_K = 0.05


def _paper_iqlaw() -> IQLaw:
    return IQLaw(
        params={
            "woe": np.ones(5),
            "kp": 100.0,
            "wp": 1.0,
            "rp_min": 6878e3,
            "deadband": np.zeros(5),
        },
        gamma=100.0,
    )


def _mee_pair(kep_chaser, kep_target):
    return (
        keplerian_to_mee(np.asarray(kep_chaser, dtype=float)),
        keplerian_to_mee(np.asarray(kep_target, dtype=float)),
    )


def _cart_nd_to_si(cart_nd: np.ndarray) -> np.ndarray:
    return np.concatenate(
        [
            np.asarray(cart_nd[:3]) * float(LU),
            np.asarray(cart_nd[3:]) * float(LU) / float(TU),
        ]
    )


def test_j2_rendezvous_off_no_phasing_matches_two_body_sim():
    mee0, meet = _mee_pair(KEP0_CHASER, KEP0_TARGET)
    guidance = _paper_iqlaw()
    reference = propagate_discrete_guidance_rendezvous(
        guidance,
        initial_state=mee0,
        target_state=meet,
        conv_tol=STAGE_CONV_TOL,
        max_steps=STAGE_MAX_STEPS,
        phasing_k=0.0,
        trajectory_samples=21,
    )
    result = propagate_discrete_guidance_rendezvous_j2(
        guidance,
        initial_state=mee0,
        target_state=meet,
        conv_tol=STAGE_CONV_TOL,
        max_steps=STAGE_MAX_STEPS,
        phasing_k=0.0,
        j2_enabled=False,
        trajectory_samples=21,
    )

    assert len(result.sequence) == len(reference.sequence) == 5
    assert np.allclose(
        np.asarray(result.sequence.impulse_times),
        np.asarray(reference.sequence.impulse_times),
        rtol=1e-5,
        atol=1e-3,
    )
    assert np.allclose(
        np.asarray(result.sequence.impulse_vals),
        np.asarray(reference.sequence.impulse_vals),
        rtol=1e-5,
        atol=1e-3,
    )
    assert np.allclose(
        np.asarray(result.clf_values),
        np.asarray(reference.clf_values),
        rtol=1e-5,
        atol=1e-8,
    )
    assert result.metrics.n_impulses == reference.metrics.n_impulses
    assert result.metrics.total_dv == pytest.approx(
        reference.metrics.total_dv, rel=1e-5
    )
    assert result.metrics.total_tof == pytest.approx(
        reference.metrics.total_tof, rel=1e-5
    )
    assert result.extras["j2_enabled"] is False
    assert result.extras["propagation_status"] == "ok"
    # The zero-J2 path still uses J2-aware sampling metadata (j2 coefficient 0).
    assert result.metadata["trajectory_source"] == "j2_propagated_cartesian"
    assert result.target_trajectory.metadata["j2_active"] is False


def test_j2_rendezvous_target_moves_under_j2_and_extras_units():
    mee0, meet = _mee_pair(KEP0_CHASER, KEP0_TARGET)
    guidance = _paper_iqlaw()
    result = propagate_discrete_guidance_rendezvous_j2(
        guidance,
        initial_state=mee0,
        target_state=meet,
        conv_tol=STAGE_CONV_TOL,
        max_steps=STAGE_MAX_STEPS,
        phasing_k=0.0,
        j2_enabled=True,
        trajectory_samples=101,
    )
    extras = result.extras
    metadata = result.metadata
    n = len(result.sequence)
    assert n == extras["steps_executed"] == 6
    assert n > 0
    assert extras["propagation_status"] == "ok"
    assert extras["n_propagations"] == 2 * n
    assert extras["total_solver_steps"] > 0
    assert 0 < extras["max_solver_steps"] <= extras["total_solver_steps"]
    assert extras["total_rejected_steps"] >= 0
    assert extras["j2_enabled"] is True
    assert extras["propagate_target"] is True
    assert result.target_trajectory.metadata["j2_active"] is True
    assert result.target_trajectory.metadata["trajectory_source"] == (
        "j2_propagated_cartesian"
    )
    assert result.trajectory.metadata["trajectory_source"] == (
        "j2_propagated_cartesian"
    )

    # Shapes and SI/radian units for per-impulse diagnostics.
    assert np.asarray(extras["impulse_times"]).shape == (n,)
    assert extras["chaser_mee_pre_impulse"].shape == (n, 6)
    assert extras["chaser_mee_post_impulse"].shape == (n, 6)
    assert extras["target_mee_at_impulse"].shape == (n, 6)
    assert extras["impulse_target_mee"].shape == (n, 6)
    assert extras["step_target_mee_before"].shape == (n, 6)
    assert extras["target_mee_step_start"].shape == (n, 6)
    assert extras["augmented_target_mee_before"].shape == (n, 6)
    assert extras["impulse_target_cart"].shape == (n, 6)
    assert extras["chaser_cart_pre_impulse"].shape == (n, 6)
    assert extras["chaser_cart_post_impulse"].shape == (n, 6)
    assert extras["target_cart_at_impulse"].shape == (n, 6)
    assert extras["phase_diff_before"].shape == (n,)
    assert extras["phase_diff_at_impulse"].shape == (n,)
    assert extras["separation_before"].shape == (n,)
    assert extras["separation_at_impulse"].shape == (n,)
    assert extras["clf_before"].shape == (n,)
    assert extras["clf_after"].shape == (n,)
    assert result.clf_values.shape == (n + 1,)
    # SI scaling: SMA in metres, positions in metres, velocities in m/s.
    assert np.all(extras["chaser_mee_pre_impulse"][:, 0] > 6.0e6)
    assert np.all(extras["target_mee_at_impulse"][:, 0] > 6.0e6)
    assert np.linalg.norm(extras["chaser_cart_pre_impulse"][0, :3]) > 6.0e6
    assert np.linalg.norm(extras["chaser_cart_pre_impulse"][0, 3:]) > 1.0e3
    assert np.all(np.abs(extras["phase_diff_at_impulse"]) <= np.pi)
    assert np.all(extras["separation_at_impulse"] > 0.0)

    # Target moves under J2 (elements drift, not the fixed-step target).
    drift = np.max(
        np.abs(
            extras["target_mee_at_impulse"][-1, :5]
            - extras["target_mee_initial"][:5]
        )
        / np.array([extras["target_mee_initial"][0], 1, 1, 1, 1])
    )
    assert drift > 1e-6
    assert not np.allclose(
        result.target_trajectory.states[0],
        result.target_trajectory.states[-1],
    )

    # Independent J2 propagation check at impulse epochs.
    tg0_si = extras["target_cart_initial"]
    tg0_nd = np.concatenate(
        [tg0_si[:3] / float(LU), tg0_si[3:] * float(TU) / float(LU)]
    )
    for idx in (0, n - 1):
        t_s = float(extras["impulse_times"][idx])
        predicted = propagate_j2(
            t_s / float(TU),
            jnp.asarray(tg0_nd),
            j2=J2_EARTH,
            rtol=1e-8,
            atol=1e-8,
            max_steps=4096,
        )
        assert predicted.status == "ok"
        predicted_si = _cart_nd_to_si(np.asarray(predicted.state))
        err = np.linalg.norm(
            predicted_si - extras["target_cart_at_impulse"][idx]
        ) / np.linalg.norm(predicted_si)
        assert err < 1e-5

    # Dense target trajectory is J2-propagated, not two-body sampling.
    t_last = float(extras["impulse_times"][-1])
    assert result.target_trajectory.times[-1] == pytest.approx(t_last)
    assert result.target_trajectory.metadata["j2_enabled"] is True
    assert np.linalg.norm(
        result.target_trajectory.states[-1] - extras["target_cart_final"]
    ) / np.linalg.norm(extras["target_cart_final"]) < 1e-5
    two_body_target = np.asarray(
        propagate_lagrange_cart(t_last / float(TU), jnp.asarray(tg0_nd))
    )
    two_body_si = _cart_nd_to_si(two_body_target)
    assert (
        np.linalg.norm(result.target_trajectory.states[-1] - two_body_si)
        / np.linalg.norm(two_body_si)
        > 1e-3
    )
    assert np.linalg.norm(
        result.trajectory.states[-1] - extras["chaser_cart_final"]
    ) / np.linalg.norm(extras["chaser_cart_final"]) < 1e-5
    pos_tb, vel_tb = result.sequence.sample_trajectory(t_last)
    two_body_chaser = np.concatenate([pos_tb, vel_tb])
    assert (
        np.linalg.norm(result.trajectory.states[-1] - two_body_chaser)
        / np.linalg.norm(two_body_chaser)
        > 1e-3
    )

    # Final convergence/physical metrics are consistent with the final states.
    final_sep = np.linalg.norm(
        extras["chaser_cart_final"][:3] - extras["target_cart_final"][:3]
    )
    assert extras["final_separation_m"] == pytest.approx(final_sep)
    final_phase = float(
        wrap_to_pi(
            extras["chaser_mee_final"][5] - extras["target_mee_final"][5]
        )
    )
    assert extras["final_phase_diff_rad"] == pytest.approx(final_phase)
    final_vel_err = np.linalg.norm(
        extras["chaser_cart_final"][3:] - extras["target_cart_final"][3:]
    )
    assert extras["final_velocity_error_ms"] == pytest.approx(final_vel_err)
    assert extras["final_relative_velocity_error"] == pytest.approx(
        final_vel_err / np.linalg.norm(extras["target_cart_final"][3:])
    )
    assert extras["clf_converged"] is True
    # phase_tol=None selects the IQLaw stage contract: no phase gate is
    # enforced (direct mode requires passing a finite positive phase_tol).
    assert extras["phase_required"] is False
    assert extras["phase_tol"] is None
    assert extras["phase_tol_effective"] == pytest.approx(0.01)
    assert extras["converged"] is True
    assert extras["termination_reason"] == "converged"
    assert metadata["converged"] is True
    assert metadata["termination_reason"] == "converged"
    assert metadata["steps_executed"] == n
    assert metadata["final_clf"] == extras["final_clf"]
    # CLF converged against the target elements while the orbit is still
    # phase-separated, so the physical rendezvous flag is honestly false.
    assert extras["physical_converged"] is False
    assert extras["final_relative_separation"] > 0.1

    # With phasing_k=0 the step-start target is the actual target.
    assert np.allclose(
        extras["step_target_mee_before"], extras["target_mee_step_start"]
    )
    assert np.allclose(
        extras["augmented_target_sma"], extras["actual_target_sma"]
    )
    assert np.allclose(
        extras["phase_diff_before"], extras["phase_diff_at_impulse"]
    ) is False  # target moves during the wait


@pytest.mark.parametrize("case_name", ("paper", "strong50", "high70"))
@pytest.mark.parametrize("phasing_k", (0.0, 0.005))
def test_j2_rendezvous_all_cases_converge_with_j2(case_name, phasing_k):
    kep_chaser, kep_target = CASES[case_name]
    mee0, meet = _mee_pair(kep_chaser, kep_target)
    result = propagate_discrete_guidance_rendezvous_j2(
        _paper_iqlaw(),
        initial_state=mee0,
        target_state=meet,
        conv_tol=STAGE_CONV_TOL,
        max_steps=STAGE_MAX_STEPS,
        phasing_k=phasing_k,
        j2_enabled=True,
        trajectory_samples=21,
    )
    extras = result.extras
    assert extras["propagation_status"] == "ok"
    assert extras["converged"] is True
    assert extras["termination_reason"] == "converged"
    assert extras["clf_converged"] is True
    assert float(result.clf_values[-1]) <= STAGE_CONV_TOL
    assert len(result.sequence) < STAGE_MAX_STEPS
    assert extras["steps_executed"] == len(result.sequence)
    assert np.all(np.isfinite(extras["chaser_mee_pre_impulse"]))
    assert np.all(np.isfinite(np.asarray(result.sequence.impulse_vals)))
    if phasing_k > 0.0:
        assert extras["steps_executed"] >= 1
        # Augmented target is used at the impulse epoch when phasing is active.
        assert not np.allclose(
            extras["augmented_target_sma_at_impulse"],
            extras["actual_target_sma_at_impulse"],
        )
    else:
        assert np.allclose(
            extras["augmented_target_sma_at_impulse"],
            extras["actual_target_sma_at_impulse"],
        )


def test_j2_rendezvous_direct_phase_aware_stop_and_phase_tol_effect():
    mee0, meet = _mee_pair(KEP0_CHASER, KEP0_TARGET)
    guidance = _paper_iqlaw()
    kwargs = {
        "conv_tol": 1e-6,
        "max_steps": DIRECT_MAX_STEPS,
        "phasing_k": DIRECT_K,
        "j2_enabled": True,
        "trajectory_samples": 11,
    }

    loose = propagate_discrete_guidance_rendezvous_j2(
        guidance, mee0, meet, phase_tol=100.0, **kwargs
    )
    assert loose.extras["converged"] is True
    assert loose.extras["phase_required"] is True
    assert loose.extras["phase_tol"] == pytest.approx(100.0)
    assert loose.extras["clf_converged"] is True
    assert loose.extras["phase_converged"] is True
    assert loose.extras["termination_reason"] == "converged"
    assert loose.extras["steps_executed"] < DIRECT_MAX_STEPS
    assert abs(loose.extras["final_phase_diff_rad"]) > 0.01
    assert loose.extras["physical_converged"] is False

    medium = propagate_discrete_guidance_rendezvous_j2(
        guidance, mee0, meet, phase_tol=0.01, **kwargs
    )
    assert medium.extras["converged"] is True
    assert medium.extras["clf_converged"] is True
    assert medium.extras["phase_converged"] is True
    assert medium.extras["termination_reason"] == "converged"
    assert abs(medium.extras["final_phase_diff_rad"]) <= 0.01
    assert medium.extras["steps_executed"] > loose.extras["steps_executed"]
    assert medium.extras["steps_executed"] < DIRECT_MAX_STEPS

    tight = propagate_discrete_guidance_rendezvous_j2(
        guidance, mee0, meet, phase_tol=0.0005, **kwargs
    )
    assert tight.extras["converged"] is True
    assert tight.extras["physical_converged"] is True
    assert tight.extras["steps_executed"] > medium.extras["steps_executed"]

    # A phase tolerance that cannot be met within max_steps never claims
    # convergence even though the augmented-target CLF converges.
    unmet = propagate_discrete_guidance_rendezvous_j2(
        guidance, mee0, meet, phase_tol=1e-5, **kwargs
    )
    assert unmet.extras["steps_executed"] == DIRECT_MAX_STEPS
    assert unmet.extras["clf_converged"] is True
    assert unmet.extras["phase_converged"] is False
    assert unmet.extras["phase_required"] is True
    assert unmet.extras["converged"] is False
    assert unmet.extras["termination_reason"] == "phase_unmet"
    assert unmet.metadata["converged"] is False
    assert abs(unmet.extras["final_phase_diff_rad"]) > 1e-5
    assert unmet.extras["physical_converged"] is False
    # Stops only when both conditions are met: every converged direct run
    # satisfies both flags.
    for result in (loose, medium, tight):
        assert (
            result.extras["clf_converged"]
            and result.extras["phase_converged"]
        )


@register_guidance_law
class _KepTestLaw(DiscreteGuidance):
    """Minimal Keplerian-state guidance law for state-type coverage."""

    params: dict
    gamma: float = 100.0

    @property
    def state_type(self) -> str:
        return "kep"

    def nondimensionalize_params(self) -> None:
        pass

    def clf(self, state: jax.Array, target: jax.Array) -> float:
        diff = state[:5] - target[:5]
        return 0.5 * jnp.sum(diff * diff)


def test_j2_rendezvous_supports_cartesian_kep_mee_state_types():
    # MEE (IQLaw) is covered above; here verify Cartesian and Keplerian paths.
    ccm = ICCM(
        params={"k": 10.0, "kp": 100.0, "wp": 1.0, "rp_min": 6878e3},
        gamma=200.0,
    )
    cart_chaser = np.asarray(keplerian_to_cartesian(KEP0_CHASER, MU_EARTH))
    cart_target = np.asarray(keplerian_to_cartesian(KEP0_TARGET, MU_EARTH))
    cart_result = propagate_discrete_guidance_rendezvous_j2(
        ccm,
        initial_state=cart_chaser,
        target_state=cart_target,
        conv_tol=STAGE_CONV_TOL,
        max_steps=STAGE_MAX_STEPS,
        phasing_k=0.0,
        j2_enabled=True,
        trajectory_samples=11,
    )
    assert cart_result.metadata["state_type"] == "cartesian"
    assert cart_result.extras["propagation_status"] == "ok"
    assert len(cart_result.sequence) >= 1
    assert cart_result.extras["chaser_cart_pre_impulse"].shape[1] == 6
    assert np.asarray(cart_result.sequence.impulse_vals).shape == (
        len(cart_result.sequence),
        3,
    )

    kep_law = _KepTestLaw(params={}, gamma=100.0)
    kep_target = KEP0_CHASER + np.array(
        [5000.0, 0.001, 0.001, 0.001, -0.001, 0.0005]
    )
    kep_result = propagate_discrete_guidance_rendezvous_j2(
        kep_law,
        initial_state=jnp.asarray(KEP0_CHASER),
        target_state=jnp.asarray(kep_target),
        conv_tol=STAGE_CONV_TOL,
        max_steps=2,
        phasing_k=0.0,
        j2_enabled=True,
        trajectory_samples=11,
    )
    assert kep_result.metadata["state_type"] == "kep"
    assert kep_result.extras["propagation_status"] == "ok"
    assert len(kep_result.sequence) == 2
    assert kep_result.extras["chaser_mee_pre_impulse"][:, 0].min() > 6.0e6
    assert kep_result.extras["target_cart_at_impulse"].shape == (2, 6)


def test_j2_rendezvous_initial_convergence_no_impulses():
    mee0, _ = _mee_pair(KEP0_CHASER, KEP0_TARGET)
    result = propagate_discrete_guidance_rendezvous_j2(
        _paper_iqlaw(),
        initial_state=mee0,
        target_state=mee0,
        conv_tol=STAGE_CONV_TOL,
        max_steps=STAGE_MAX_STEPS,
        phasing_k=0.0,
        j2_enabled=True,
        trajectory_samples=11,
    )
    extras = result.extras
    assert len(result.sequence) == 0
    assert extras["steps_executed"] == 0
    assert extras["converged"] is True
    assert extras["termination_reason"] == "converged"
    assert extras["propagation_status"] == "ok"
    assert extras["n_propagations"] == 0
    assert result.clf_values.shape == (1,)
    assert np.asarray(result.sequence.impulse_vals).shape == (0, 3)
    assert extras["chaser_mee_pre_impulse"].shape == (0, 6)
    assert extras["target_mee_at_impulse"].shape == (0, 6)
    assert result.trajectory.times.shape == (1,)
    assert result.target_trajectory.times.shape == (1,)
    assert extras["final_separation_m"] == pytest.approx(0.0, abs=1e-6)
    assert abs(extras["final_phase_diff_rad"]) < 1e-9
    assert extras["physical_converged"] is True


def test_j2_rendezvous_propagation_failure_is_explicit_and_not_converged():
    mee0, meet = _mee_pair(KEP0_CHASER, KEP0_TARGET)
    result = propagate_discrete_guidance_rendezvous_j2(
        _paper_iqlaw(),
        initial_state=mee0,
        target_state=meet,
        conv_tol=1e-6,
        max_steps=1,
        phasing_k=0.0,
        j2_enabled=True,
        phase_tol=0.01,
        j2_max_steps=1,
        trajectory_samples=11,
    )
    extras = result.extras
    assert extras["propagation_status"] == "max_steps"
    assert extras["converged"] is False
    assert extras["termination_reason"] == "propagation_failed"
    assert extras["termination_status"] == "propagation_failed"
    assert extras["steps_executed"] == 0
    assert len(result.sequence) == 0
    assert extras["n_propagations"] == 2
    assert extras["total_solver_steps"] >= 1
    assert (
        extras["max_solver_steps"] <= extras["total_solver_steps"]
    )
    assert result.clf_values.shape == (1,)
    assert np.isfinite(result.clf_values).all()
    assert extras["chaser_mee_pre_impulse"].shape == (0, 6)
    assert extras["chaser_cart_pre_impulse"].shape == (0, 6)
    assert result.trajectory.times.shape == (1,)
    assert np.allclose(
        result.trajectory.states[0], extras["chaser_cart_initial"]
    )
    assert np.allclose(
        result.target_trajectory.states[0], extras["target_cart_initial"]
    )
    assert extras["final_separation_m"] == pytest.approx(
        np.linalg.norm(
            extras["chaser_cart_initial"][:3]
            - extras["target_cart_initial"][:3]
        )
    )
    assert extras["phase_converged"] is False


def test_j2_rendezvous_validates_parameters():
    mee0, meet = _mee_pair(KEP0_CHASER, KEP0_TARGET)
    guidance = _paper_iqlaw()
    base = {"conv_tol": 1e-6, "max_steps": 1}
    with pytest.raises(ValueError, match="max_steps"):
        propagate_discrete_guidance_rendezvous_j2(
            guidance, mee0, meet, **{**base, "max_steps": 0}
        )
    with pytest.raises(ValueError, match="j2_max_steps"):
        propagate_discrete_guidance_rendezvous_j2(
            guidance, mee0, meet, j2_max_steps=0, **base
        )
    with pytest.raises(ValueError, match="j2_rtol and j2_atol"):
        propagate_discrete_guidance_rendezvous_j2(
            guidance, mee0, meet, j2_rtol=0.0, **base
        )
    with pytest.raises(ValueError, match="j2_rtol and j2_atol"):
        propagate_discrete_guidance_rendezvous_j2(
            guidance, mee0, meet, j2_atol=-1.0, **base
        )
    with pytest.raises(ValueError, match="phase_tol"):
        propagate_discrete_guidance_rendezvous_j2(
            guidance, mee0, meet, phase_tol=0.0, **base
        )
    with pytest.raises(ValueError, match="phase_tol"):
        propagate_discrete_guidance_rendezvous_j2(
            guidance, mee0, meet, phase_tol=np.nan, **base
        )
    with pytest.raises(ValueError, match="trajectory_samples"):
        propagate_discrete_guidance_rendezvous_j2(
            guidance, mee0, meet, trajectory_samples=1, **base
        )
    with pytest.raises(ValueError, match="conv_tol"):
        propagate_discrete_guidance_rendezvous_j2(
            guidance, mee0, meet, conv_tol=-1.0, max_steps=1
        )
    with pytest.raises(ValueError, match="phasing_k"):
        propagate_discrete_guidance_rendezvous_j2(
            guidance, mee0, meet, phasing_k=np.nan, **base
        )
