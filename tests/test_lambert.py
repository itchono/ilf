import numpy as np
import pytest

from ilf.j2 import J2_EARTH, predict_target_state_secular_j2
from ilf.lambert import solve_lambert
from ilf.maneuvers import (
    plan_lambert_rendezvous,
    plan_lambert_rendezvous_secular_j2,
)
from ilf.nondim import MU_EARTH
from ilf.orbit import propagate_lagrange_cart


def _canonical_circular_states(
    radius: float = 1.1, phase: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Return canonical position and velocity on a circular equatorial orbit."""
    speed = np.sqrt(1.0 / radius)
    r = radius * np.array([np.cos(phase), np.sin(phase), 0.0])
    v = speed * np.array([-np.sin(phase), np.cos(phase), 0.0])
    return r, v


def test_curtis_example_5_2():
    r1 = np.array([5000, 10000, 2100]) * 1e3
    r2 = np.array([-14600, 2500, 7000]) * 1e3
    tof = 3600

    v1_expect = np.array([-5.9925, 1.9254, 3.2456]) * 1e3
    v2_expect = np.array([-3.3125, -4.1966, -0.38529]) * 1e3

    v1, v2 = solve_lambert(r1, r2, tof, MU_EARTH)

    assert np.allclose(v1, v1_expect, rtol=1e-4)
    assert np.allclose(v2, v2_expect, rtol=1e-4)


def _canonical_phase_transfer() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, float
]:
    radius = 1.1
    period = 2.0 * np.pi * np.sqrt(radius**3)
    r_c, v_c = _canonical_circular_states(radius, 0.0)
    r_t, v_t = _canonical_circular_states(radius, np.deg2rad(30.0))
    return r_c, v_c, r_t, v_t, 2.0 * period


def test_plan_lambert_rendezvous_target_final_state_override():
    r_c, v_c, r_t, v_t, tof = _canonical_phase_transfer()
    kwargs = {
        "mu": 1.0,
        "revs_candidates": (1, 2),
        "is_low_paths": (True, False),
    }
    baseline = plan_lambert_rendezvous(r_c, v_c, r_t, v_t, tof, **kwargs)
    target_final = np.asarray(
        propagate_lagrange_cart(tof, np.concatenate([r_t, v_t])),
        dtype=float,
    )
    r_tf = target_final[:3]
    v_tf = target_final[3:]

    override = plan_lambert_rendezvous(
        r_c,
        v_c,
        tof=tof,
        target_final_state=np.concatenate([r_tf, v_tf]),
        **kwargs,
    )
    assert override.position_residual < 1e-5
    assert override.velocity_residual < 1e-5
    assert override.final_velocity_match_residual < 1e-5
    assert override.revs == baseline.revs
    assert override.is_low_path == baseline.is_low_path
    assert np.allclose(override.dv1, baseline.dv1, rtol=1e-9, atol=1e-12)
    assert np.allclose(override.dv2, baseline.dv2, rtol=1e-9, atol=1e-12)
    assert np.allclose(override.r_target_final, baseline.r_target_final)
    assert np.allclose(override.v_target_final, baseline.v_target_final)

    tuple_override = plan_lambert_rendezvous(
        r_c,
        v_c,
        r_t,
        v_t,
        tof,
        target_final_state=(r_tf, v_tf),
        **kwargs,
    )
    assert np.allclose(tuple_override.dv1, baseline.dv1, atol=1e-12)
    assert np.allclose(tuple_override.dv2, baseline.dv2, atol=1e-12)

    with pytest.raises(ValueError, match="target_final_state"):
        plan_lambert_rendezvous(
            r_c,
            v_c,
            tof=tof,
            target_final_state=np.zeros(4),
            **kwargs,
        )
    with pytest.raises(ValueError, match="r_target and v_target"):
        plan_lambert_rendezvous(r_c, v_c, tof=tof, **kwargs)


def test_plan_lambert_rendezvous_no_valid_candidates_raises():
    r_c, v_c, r_t, v_t, _ = _canonical_phase_transfer()
    with pytest.raises(ValueError, match="No valid Lambert"):
        plan_lambert_rendezvous(
            r_c,
            v_c,
            r_t,
            v_t,
            0.1,
            mu=1.0,
            revs_candidates=(5,),
            is_low_paths=(True,),
        )


def test_plan_lambert_rendezvous_secular_j2_aim():
    r_c, v_c, r_t, v_t, tof = _canonical_phase_transfer()
    kwargs = {
        "mu": 1.0,
        "revs_candidates": (1, 2),
        "is_low_paths": (True, False),
    }
    baseline = plan_lambert_rendezvous(r_c, v_c, r_t, v_t, tof, **kwargs)
    aim_j2_zero = plan_lambert_rendezvous_secular_j2(
        r_c, v_c, r_t, v_t, tof, j2=0.0, **kwargs
    )
    assert aim_j2_zero.revs == baseline.revs
    assert aim_j2_zero.is_low_path == baseline.is_low_path
    assert np.allclose(aim_j2_zero.dv1, baseline.dv1, rtol=1e-8, atol=1e-12)
    assert np.allclose(aim_j2_zero.dv2, baseline.dv2, rtol=1e-8, atol=1e-12)
    assert np.allclose(
        aim_j2_zero.r_target_final, baseline.r_target_final, rtol=1e-8
    )

    aim_sec = plan_lambert_rendezvous_secular_j2(
        r_c, v_c, r_t, v_t, tof, j2=J2_EARTH, **kwargs
    )
    expected_pred = predict_target_state_secular_j2(
        np.concatenate([r_t, v_t]), tof, j2=J2_EARTH
    )
    assert np.allclose(aim_sec.r_target_final, expected_pred[:3], rtol=1e-12)
    assert np.allclose(aim_sec.v_target_final, expected_pred[3:], rtol=1e-12)
    assert aim_sec.position_residual < 1e-5
    assert not np.allclose(aim_sec.r_target_final, baseline.r_target_final)
    assert not np.allclose(aim_sec.dv1, baseline.dv1, rtol=0.0, atol=1e-6)
    assert not np.allclose(aim_sec.dv2, baseline.dv2, rtol=0.0, atol=1e-6)

    aim_sec_dm = plan_lambert_rendezvous_secular_j2(
        r_c,
        v_c,
        r_t,
        v_t,
        tof,
        j2=J2_EARTH,
        include_mean_motion_j2=True,
        **kwargs,
    )
    assert not np.allclose(
        aim_sec_dm.r_target_final, aim_sec.r_target_final, atol=1e-6
    )
