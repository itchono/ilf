"""Tests for the E9 optimal orbit-matching study and comparison script."""

import csv
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from matplotlib import pyplot as plt

from ilf.converters import (
    cartesian_to_mee,
    keplerian_to_cartesian,
    keplerian_to_mee,
)
from ilf.guidance import IQLaw
from ilf.nondim import LU, MU_EARTH, TU
from ilf.sequence import ImpulseSequence
from ilf.sim import propagate_discrete_guidance
from ilf.studies import optimal

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "optimal_comparison.py"
MODULE_PATH = ROOT / "src" / "ilf" / "studies" / "optimal.py"

KEP0 = np.array([7164040.5518, 0.0019, 1.5079, 2.8765, 0.8909, 5.3923])
KEPT = np.array([6989199.3166, 0.0030, 1.5081, 2.6417, 2.1655, 1.8687])
RP_MIN = 6878e3
MAX_DV_MS = 1200.0
CONV_TOL = 1e-6


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "optimal_comparison_script", SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def script_module():
    return _load_script()


@pytest.fixture(scope="module")
def paper_case():
    """Run the IQ-law baseline once and build the canonical problem."""
    guidance = IQLaw(
        params={
            "woe": np.ones(5),
            "kp": 100.0,
            "wp": 1.0,
            "rp_min": RP_MIN,
            "deadband": np.zeros(5),
        },
        gamma=100.0,
    )
    initial_mee = keplerian_to_mee(jnp.asarray(KEP0))
    target_mee_dim = keplerian_to_mee(jnp.asarray(KEPT))
    sequence, clf = propagate_discrete_guidance(
        guidance,
        initial_mee,
        target_mee_dim,
        conv_tol=CONV_TOL,
        max_steps=50,
    )
    times_s = np.asarray(sequence.impulse_times, dtype=float)
    dvs_ms = np.asarray(sequence.impulse_vals, dtype=float)
    times_nd, dvs_nd = optimal.dimensional_to_canonical_impulses(
        times_s, dvs_ms
    )
    kep0_nd = KEP0.copy()
    kep0_nd[0] /= optimal.LENGTH_UNIT
    kept_nd = KEPT.copy()
    kept_nd[0] /= optimal.LENGTH_UNIT
    initial_cart = np.asarray(
        keplerian_to_cartesian(jnp.asarray(kep0_nd), 1.0), dtype=float
    )
    target_mee = np.asarray(
        keplerian_to_mee(jnp.asarray(kept_nd)), dtype=float
    )[:5]
    problem = optimal.OrbitMatchingProblem(
        initial_cart=initial_cart,
        target_mee=target_mee,
        t_max=float(times_nd[-1]),
        n_impulses=int(times_s.size),
        max_dv_per_impulse=MAX_DV_MS / optimal.VELOCITY_UNIT,
    )
    r_final, v_final = sequence.sample_trajectory(float(sequence.total_tof))
    cart_final_nd = np.concatenate(
        [
            np.asarray(r_final, dtype=float) / optimal.LENGTH_UNIT,
            np.asarray(v_final, dtype=float) / optimal.VELOCITY_UNIT,
        ]
    )
    final_mee_iq = np.asarray(
        cartesian_to_mee(jnp.asarray(cart_final_nd), 1.0), dtype=float
    )
    final_l_iq = optimal.wrap_true_longitude(final_mee_iq[5])
    x_seed = optimal.project_iqlaw_seed(
        problem, times_nd, dvs_nd, final_l_iq
    )
    seed_solution = optimal.reconstruct_solution(problem, x_seed)
    return {
        "guidance_sequence": sequence,
        "clf": np.asarray(clf, dtype=float),
        "problem": problem,
        "times_s": times_s,
        "dvs_ms": dvs_ms,
        "times_nd": times_nd,
        "dvs_nd": dvs_nd,
        "initial_mee": initial_mee,
        "target_mee_dim": target_mee_dim,
        "final_mee_iq": final_mee_iq,
        "final_l_iq": final_l_iq,
        "x_seed": x_seed,
        "seed_solution": seed_solution,
    }


def test_unit_conversions_and_wrap_true_longitude():
    assert optimal.LENGTH_UNIT == pytest.approx(float(LU))
    assert optimal.TIME_UNIT == pytest.approx(float(TU))
    assert optimal.VELOCITY_UNIT == pytest.approx(float(LU / TU))
    assert optimal.EARTH_RADIUS_KM == pytest.approx(6378.137)

    times_s = np.array([1000.0, 2500.0, 4000.0])
    dvs_ms = np.array(
        [[790.5, -395.3, 0.0], [0.0, 790.5, 158.1], [-79.1, 0.0, 79.1]]
    )
    times_nd, dvs_nd = optimal.dimensional_to_canonical_impulses(
        times_s, dvs_ms
    )
    np.testing.assert_allclose(
        times_nd * optimal.TIME_UNIT, times_s, rtol=1e-14, atol=1e-12
    )
    np.testing.assert_allclose(
        dvs_nd * optimal.VELOCITY_UNIT, dvs_ms, rtol=1e-14, atol=1e-12
    )
    times_back, dvs_back = optimal.canonical_to_dimensional_impulses(
        times_nd, dvs_nd
    )
    np.testing.assert_allclose(times_back, times_s, rtol=1e-14, atol=1e-12)
    np.testing.assert_allclose(dvs_back, dvs_ms, rtol=1e-14, atol=1e-12)

    assert optimal.DEFAULT_MAX_DV_PER_IMPULSE == pytest.approx(
        optimal.DEFAULT_MAX_DV_PER_IMPULSE_MS / optimal.VELOCITY_UNIT
    )
    assert optimal.wrap_true_longitude(-0.5) == pytest.approx(
        2.0 * np.pi - 0.5
    )
    assert optimal.wrap_true_longitude(2.0 * np.pi) == pytest.approx(0.0)
    assert optimal.wrap_true_longitude(3.0 * np.pi) == pytest.approx(np.pi)
    with pytest.raises(ValueError):
        optimal.wrap_true_longitude(float("nan"))


def test_orbit_matching_problem_validation_and_target_state(paper_case):
    problem = paper_case["problem"]
    assert problem.n_impulses == 5
    assert problem.n_variables == 15

    # Inputs are defensively copied.
    initial = problem.initial_cart.copy()
    target = problem.target_mee.copy()
    copied = optimal.OrbitMatchingProblem(
        initial_cart=initial,
        target_mee=target,
        t_max=problem.t_max,
        n_impulses=problem.n_impulses,
        max_dv_per_impulse=problem.max_dv_per_impulse,
    )
    initial[0] = 99.0
    target[0] = 99.0
    assert copied.initial_cart[0] != 99.0
    assert copied.target_mee[0] != 99.0

    lf = 1.25
    r_target, v_target = problem.target_cartesian(lf)
    assert r_target.shape == (3,)
    assert v_target.shape == (3,)
    cart = np.concatenate([r_target, v_target])
    mee = np.asarray(
        cartesian_to_mee(jnp.asarray(cart), problem.mu), dtype=float
    )
    np.testing.assert_allclose(
        mee[:5], problem.target_mee, rtol=1e-12, atol=1e-12
    )
    assert optimal.wrap_true_longitude(mee[5]) == pytest.approx(
        lf, abs=1e-12
    )

    bad_cases = [
        {"initial_cart": np.zeros(5)},
        {"target_mee": np.zeros(6)},
        {"target_mee": np.array([0.0, 0.0, 0.0, 0.0, 0.0])},
        {"target_mee": np.array([1.0, 1.0, 0.0, 0.0, 0.0])},
        {"n_impulses": 1},
        {"t_max": 0.0},
        {"max_dv_per_impulse": -1.0},
        {"mu": 398600.0},
        {"lambert_residual_tol": 0.0},
        {"penalty": 0.0},
    ]
    base = {
        "initial_cart": problem.initial_cart,
        "target_mee": problem.target_mee,
        "t_max": problem.t_max,
        "n_impulses": problem.n_impulses,
        "max_dv_per_impulse": problem.max_dv_per_impulse,
    }
    for override in bad_cases:
        kwargs = {**base, **override}
        with pytest.raises((ValueError, TypeError)):
            optimal.OrbitMatchingProblem(**kwargs)


def test_unmarshal_marshal_roundtrip_bounds_and_constraint(paper_case):
    problem = paper_case["problem"]
    n = problem.n_impulses
    rng = np.random.default_rng(1234)
    times = np.sort(rng.uniform(0.1, 5.0, size=n))
    times = times - times[0] + 0.2
    free_dvs = rng.uniform(-0.01, 0.01, size=(n - 2, 3))
    lf = 2.4
    x = optimal.marshal_x(times, free_dvs, lf)
    assert x.shape == (problem.n_variables,)
    times_back, dvs_back, lf_back = optimal.unmarshal_x(x, n)
    np.testing.assert_allclose(times_back, times, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(dvs_back, free_dvs, rtol=0, atol=0)
    assert lf_back == pytest.approx(lf)

    # N=2 has no free delta-v variables: x = [dt_1, dt_2, L_f].
    x_n2 = np.array([1.0, 2.5, 0.7])
    times_n2, dvs_n2, lf_n2 = optimal.unmarshal_x(x_n2, 2)
    assert times_n2.shape == (2,)
    assert dvs_n2.shape == (0, 3)
    np.testing.assert_allclose(times_n2, [1.0, 3.5])
    assert lf_n2 == pytest.approx(0.7)

    with pytest.raises(ValueError):
        optimal.unmarshal_x(np.zeros(problem.n_variables + 1), n)
    with pytest.raises(ValueError):
        optimal.unmarshal_x(np.zeros(3), 1)
    with pytest.raises(ValueError):
        optimal.marshal_x(np.array([1.0]), np.zeros((0, 3)), 0.0)
    with pytest.raises(ValueError):
        optimal.marshal_x(
            np.array([1.0, 2.0]), np.zeros((1, 3)), 0.0
        )

    bounds = optimal.optimization_bounds(problem)
    assert bounds.lb.shape == (problem.n_variables,)
    assert bounds.ub.shape == (problem.n_variables,)
    np.testing.assert_allclose(bounds.lb[:n], 0.0)
    np.testing.assert_allclose(bounds.ub[:n], problem.t_max)
    np.testing.assert_allclose(
        bounds.lb[n : n + 3 * (n - 2)], -problem.max_dv_per_impulse
    )
    np.testing.assert_allclose(
        bounds.ub[n : n + 3 * (n - 2)], problem.max_dv_per_impulse
    )
    assert bounds.lb[-1] == pytest.approx(0.0)
    assert bounds.ub[-1] == pytest.approx(2.0 * np.pi)

    constraint = optimal.optimization_constraints(problem)
    assert constraint.A.shape == (1, problem.n_variables)
    np.testing.assert_allclose(constraint.A[0, :n], 1.0)
    np.testing.assert_allclose(constraint.A[0, n:], 0.0)
    assert constraint.ub[0] == pytest.approx(problem.t_max)
    assert np.isneginf(constraint.lb[0])


def test_orbit_matching_plan_matches_exact_target_mee(paper_case):
    problem = paper_case["problem"]
    times, free_dvs, lf = optimal.unmarshal_x(
        paper_case["x_seed"], problem.n_impulses
    )
    plan = optimal.orbit_matching_plan(problem, times, free_dvs, lf)
    assert plan.impulse_times.shape == (5,)
    assert plan.impulse_dvs.shape == (5, 3)
    assert np.isfinite(plan.lambert_residual)
    assert plan.lambert_residual <= problem.lambert_residual_tol
    assert plan.lambert_residual <= 1e-8
    assert plan.final_true_longitude == pytest.approx(lf)

    r_final, v_final = optimal.propagate_impulses(
        problem.initial_cart, plan.impulse_times, plan.impulse_dvs
    )
    final_mee = np.asarray(
        cartesian_to_mee(jnp.asarray(np.concatenate([r_final, v_final])), 1.0),
        dtype=float,
    )
    np.testing.assert_allclose(
        final_mee[:5], problem.target_mee, rtol=1e-9, atol=1e-9
    )
    assert optimal.wrap_true_longitude(final_mee[5]) == pytest.approx(
        lf, abs=1e-9
    )
    assert optimal.scaled_mee_error(final_mee, problem.target_mee) <= 1e-9

    # Target phase is free: a different L_f stays on the target orbit with a
    # different terminal longitude.
    other_lf = 0.6
    other_plan = optimal.orbit_matching_plan(
        problem, times, free_dvs, other_lf
    )
    r_other, v_other = optimal.propagate_impulses(
        problem.initial_cart, other_plan.impulse_times, other_plan.impulse_dvs
    )
    other_mee = np.asarray(
        cartesian_to_mee(jnp.asarray(np.concatenate([r_other, v_other])), 1.0),
        dtype=float,
    )
    np.testing.assert_allclose(
        other_mee[:5], problem.target_mee, rtol=1e-9, atol=1e-9
    )
    assert optimal.wrap_true_longitude(other_mee[5]) == pytest.approx(
        other_lf, abs=1e-9
    )
    assert other_plan.total_dv != pytest.approx(plan.total_dv)

    # Invalid plans are rejected.
    bad_times = times.copy()
    bad_times[-1] = bad_times[-2]
    with pytest.raises(ValueError):
        optimal.orbit_matching_plan(problem, bad_times, free_dvs, lf)
    decreasing = times.copy()
    decreasing[0] = -0.1
    with pytest.raises(ValueError):
        optimal.orbit_matching_plan(problem, decreasing, free_dvs, lf)
    with pytest.raises(ValueError):
        optimal.orbit_matching_plan(
            problem, times, free_dvs, float("nan")
        )


def test_project_seed_metrics_and_bounds(paper_case):
    problem = paper_case["problem"]
    x_seed = paper_case["x_seed"]
    bounds = optimal.optimization_bounds(problem)
    assert x_seed.shape == (problem.n_variables,)
    assert np.all(x_seed >= bounds.lb - 1e-12)
    assert np.all(x_seed <= bounds.ub + 1e-12)

    times, free_dvs, lf = optimal.unmarshal_x(
        x_seed, problem.n_impulses
    )
    assert lf == pytest.approx(paper_case["final_l_iq"])
    assert times[-1] == pytest.approx(problem.t_max)
    np.testing.assert_allclose(times[:3], paper_case["times_nd"][:3])
    np.testing.assert_allclose(
        free_dvs, paper_case["dvs_nd"][:3], rtol=0, atol=1e-14
    )

    solution = paper_case["seed_solution"]
    assert solution.n_impulses == 5
    assert solution.total_dv_ms == pytest.approx(1825.4098, rel=1e-5)
    assert solution.total_dv_ms > 1811.17
    assert solution.total_tof_s == pytest.approx(
        float(paper_case["guidance_sequence"].total_tof), rel=1e-12
    )
    assert solution.max_scaled_mee_error <= 1e-8
    assert solution.lambert_residual <= 1e-6
    assert solution.final_L_rad == pytest.approx(
        lf, abs=1e-8
    )
    assert solution.final_true_longitude == pytest.approx(lf)
    assert solution.n_effective_impulses == 5
    assert solution.min_altitude_km > 0.0
    assert solution.max_component_dv_ms <= MAX_DV_MS + 1e-6
    assert np.all(solution.impulse_times_s > 0.0)
    assert np.all(np.diff(solution.impulse_times_s) > 0.0)
    assert solution.impulse_dvs_ms.shape == (5, 3)

    # Seed projection rejects malformed inputs.
    with pytest.raises(ValueError):
        optimal.project_iqlaw_seed(
            problem, paper_case["times_nd"][:-1], paper_case["dvs_nd"], lf
        )
    with pytest.raises(ValueError):
        optimal.project_iqlaw_seed(
            problem, paper_case["times_nd"], paper_case["dvs_nd"][:-1], lf
        )
    nan_times = paper_case["times_nd"].copy()
    nan_times[0] = np.nan
    with pytest.raises(ValueError):
        optimal.project_iqlaw_seed(
            problem, nan_times, paper_case["dvs_nd"], lf
        )


def test_objective_invalid_inputs_return_penalty(paper_case):
    problem = paper_case["problem"]
    x_seed = paper_case["x_seed"]
    value = optimal.optimization_objective(x_seed, problem)
    assert np.isfinite(value)
    assert value > 0.0
    assert value < problem.penalty
    plan = optimal.orbit_matching_plan(
        problem, *optimal.unmarshal_x(x_seed, problem.n_impulses)
    )
    assert value == pytest.approx(plan.total_dv)

    negative_dt = x_seed.copy()
    negative_dt[0] = -1.0
    assert optimal.optimization_objective(negative_dt, problem) == pytest.approx(
        problem.penalty
    )
    zero_final_segment = x_seed.copy()
    zero_final_segment[problem.n_impulses - 1] = 0.0
    assert optimal.optimization_objective(
        zero_final_segment, problem
    ) == pytest.approx(problem.penalty)
    nan_dv = x_seed.copy()
    nan_dv[problem.n_impulses] = np.nan
    assert optimal.optimization_objective(nan_dv, problem) == pytest.approx(
        problem.penalty
    )
    assert optimal.optimization_objective(
        np.zeros(problem.n_variables + 2), problem
    ) == pytest.approx(problem.penalty)


def test_slsqp_improves_dv_and_terminal_error(paper_case):
    problem = paper_case["problem"]
    x_seed = paper_case["x_seed"]
    bounds = optimal.optimization_bounds(problem)
    constraint = optimal.optimization_constraints(problem)
    seed_dv = optimal.optimization_objective(x_seed, problem)
    result = optimal.optimize_orbit_matching_slsqp(
        problem, x_seed, maxiter=20
    )
    assert result.fun < seed_dv
    x = np.asarray(result.x, dtype=float)
    assert np.all(x >= bounds.lb - 1e-9)
    assert np.all(x <= bounds.ub + 1e-9)
    lower_res, upper_res = constraint.residual(x)
    assert np.all(lower_res >= -1e-8)
    assert np.all(upper_res >= -1e-8)
    solution = optimal.reconstruct_solution(problem, x)
    assert solution.total_dv_ms < paper_case["seed_solution"].total_dv_ms
    assert solution.max_scaled_mee_error <= 1e-8
    assert solution.lambert_residual <= 1e-6
    assert solution.min_altitude_km > 0.0


def test_de_smoke_deterministic_bounds_and_constraint(paper_case):
    problem = paper_case["problem"]
    bounds = optimal.optimization_bounds(problem)
    constraint = optimal.optimization_constraints(problem)
    kwargs = {
        "maxiter": 1,
        "popsize": 3,
        "seed": 7,
        "workers": 1,
        "polish": False,
    }
    first = optimal.optimize_orbit_matching_de(problem, **kwargs)
    second = optimal.optimize_orbit_matching_de(problem, **kwargs)
    assert first.polished is None
    assert second.polished is None
    assert first.best is first.raw
    assert not first.polish_accepted
    np.testing.assert_allclose(first.raw.x, second.raw.x, rtol=0, atol=0)
    assert first.raw.fun == pytest.approx(second.raw.fun)
    assert first.raw.fun < problem.penalty
    x = np.asarray(first.raw.x, dtype=float)
    assert np.all(x >= bounds.lb - 1e-9)
    assert np.all(x <= bounds.ub + 1e-9)
    lower_res, upper_res = constraint.residual(x)
    assert np.all(lower_res >= -1e-8)
    assert np.all(upper_res >= -1e-8)
    assert optimal.optimization_objective(x, problem) == pytest.approx(
        first.raw.fun
    )
    assert first.de_runtime_s > 0.0
    assert first.polish_runtime_s == 0.0
    assert first.total_runtime_s == pytest.approx(first.de_runtime_s)

    polished = optimal.optimize_orbit_matching_de(
        problem,
        maxiter=1,
        popsize=3,
        seed=7,
        workers=1,
        polish=True,
        polish_maxiter=5,
    )
    assert polished.polished is not None
    assert polished.best.fun <= polished.raw.fun
    assert polished.polish_runtime_s > 0.0
    assert polished.total_runtime_s == pytest.approx(
        polished.de_runtime_s + polished.polish_runtime_s
    )

    with pytest.raises(ValueError):
        optimal.optimize_orbit_matching_de(problem, workers=-1)
    with pytest.raises(ValueError):
        optimal.optimize_orbit_matching_de(problem, maxiter=0)


def test_reconstruct_helpers_and_error_conventions(paper_case):
    problem = paper_case["problem"]
    solution = paper_case["seed_solution"]

    target = np.array([1.0, 0.1, 0.2, 0.3, 0.4])
    final_mee = np.array([1.01, 0.08, 0.205, 0.3, 0.4, -2.0])
    assert optimal.scaled_mee_error(final_mee, target) == pytest.approx(
        0.02
    )
    assert optimal.scaled_mee_error(final_mee, np.append(target, 9.0)) == (
        pytest.approx(0.02)
    )
    with pytest.raises(ValueError):
        optimal.scaled_mee_error(final_mee, np.array([0.0, 0, 0, 0, 0]))

    # Canonical final state agrees with the SI ImpulseSequence propagation.
    r_final, v_final = optimal.propagate_impulses(
        problem.initial_cart,
        solution.impulse_times_s / optimal.TIME_UNIT,
        solution.impulse_dvs_ms / optimal.VELOCITY_UNIT,
    )
    cart_si = np.concatenate(
        [
            r_final * optimal.LENGTH_UNIT,
            v_final * optimal.VELOCITY_UNIT,
        ]
    )
    sequence = ImpulseSequence(
        r0=jnp.asarray(problem.initial_cart[:3] * optimal.LENGTH_UNIT),
        v0=jnp.asarray(problem.initial_cart[3:] * optimal.VELOCITY_UNIT),
        impulse_times=jnp.asarray(solution.impulse_times_s),
        impulse_vals=jnp.asarray(solution.impulse_dvs_ms),
        mu=float(MU_EARTH),
    )
    r_seq, v_seq = sequence.sample_trajectory(solution.total_tof_s)
    np.testing.assert_allclose(
        cart_si[:3], np.asarray(r_seq), rtol=1e-10, atol=1e-6
    )
    np.testing.assert_allclose(
        cart_si[3:], np.asarray(v_seq), rtol=1e-10, atol=1e-9
    )
    assert solution.min_radius_km == pytest.approx(
        optimal.minimum_radius_km(
            problem.initial_cart,
            solution.impulse_times_s / optimal.TIME_UNIT,
            solution.impulse_dvs_ms / optimal.VELOCITY_UNIT,
        )
    )
    assert solution.min_altitude_km == pytest.approx(
        solution.min_radius_km - optimal.EARTH_RADIUS_KM
    )

    payload = optimal.solution_to_dict(solution)
    assert payload["n_impulses"] == 5
    assert len(payload["impulse_times_s"]) == 5
    json.dumps(payload)

    # Zero delta-v stays on the initial circular orbit.
    initial = np.array([1.1, 0.0, 0.0, 0.0, 1.0 / np.sqrt(1.1), 0.0])
    radius_km = optimal.minimum_radius_km(
        initial, np.array([0.5]), np.zeros((1, 3))
    )
    assert radius_km == pytest.approx(
        optimal.LENGTH_UNIT * 1.1 / 1000.0, rel=1e-12
    )


def test_cli_defaults_validation_and_quick(script_module):
    module = script_module
    defaults = module.parse_args([])
    assert defaults.output_dir == Path("results/paper_assets/e9")
    assert defaults.gamma == pytest.approx(100.0)
    assert defaults.seed == 0
    assert defaults.de_maxiter == 100
    assert defaults.de_popsize == 64
    assert defaults.workers == 1
    assert defaults.max_dv_per_impulse == pytest.approx(1200.0)
    assert defaults.conv_tol == pytest.approx(1e-6)
    assert defaults.slsqp_maxiter == 300
    assert defaults.quick is False

    quick = module.parse_args(["--quick"])
    assert quick.quick is True
    assert quick.de_maxiter == module.QUICK_DE_MAXITER
    assert quick.de_popsize == module.QUICK_DE_POPSIZE
    assert quick.slsqp_maxiter == module.QUICK_SLSQP_MAXITER
    assert quick.gamma == pytest.approx(100.0)

    custom = module.parse_args(
        [
            "--gamma",
            "50",
            "--seed",
            "3",
            "--de-maxiter",
            "7",
            "--de-popsize",
            "8",
            "--workers",
            "1",
            "--max-dv-per-impulse",
            "800",
            "--conv-tol",
            "1e-5",
            "--slsqp-maxiter",
            "40",
            "--output-dir",
            "/tmp/e9",
        ]
    )
    assert custom.gamma == pytest.approx(50.0)
    assert custom.seed == 3
    assert custom.de_maxiter == 7
    assert custom.de_popsize == 8
    assert custom.workers == 1
    assert custom.max_dv_per_impulse == pytest.approx(800.0)
    assert custom.conv_tol == pytest.approx(1e-5)
    assert custom.slsqp_maxiter == 40
    assert custom.output_dir == Path("/tmp/e9")

    for bad in (
        ["--gamma", "0"],
        ["--gamma", "nan"],
        ["--conv-tol", "0"],
        ["--de-maxiter", "0"],
        ["--de-popsize", "0"],
        ["--workers", "0"],
        ["--workers", "-1"],
        ["--max-dv-per-impulse", "-1"],
        ["--slsqp-maxiter", "0"],
    ):
        with pytest.raises(SystemExit):
            module.parse_args(bad)


def test_build_optimal_comparison_figure_six_axes_and_pdf(
    script_module, paper_case, tmp_path
):
    module = script_module
    problem = paper_case["problem"]
    initial_si = module.initial_cart_si(problem)
    runs = [
        module.build_comparison_run(
            key="iqlaw",
            label="IQ-law",
            color=module.IQ_LAW_COLOR,
            initial_cart_si_state=initial_si,
            impulse_times_s=paper_case["times_s"],
            impulse_dvs_ms=paper_case["dvs_ms"],
        ),
        module.build_comparison_run(
            key="de_optimized",
            label="DE-optimized",
            color=module.DE_COLOR,
            initial_cart_si_state=initial_si,
            impulse_times_s=paper_case["seed_solution"].impulse_times_s,
            impulse_dvs_ms=paper_case["seed_solution"].impulse_dvs_ms,
        ),
        module.build_comparison_run(
            key="iq_seeded_optimal",
            label="IQ-law-seeded optimal",
            color=module.SEEDED_COLOR,
            initial_cart_si_state=initial_si,
            impulse_times_s=paper_case["seed_solution"].impulse_times_s,
            impulse_dvs_ms=paper_case["seed_solution"].impulse_dvs_ms,
        ),
    ]
    pdf_path = tmp_path / "optimal_comparison.pdf"
    fig = module.build_optimal_comparison_figure(
        runs, save_path=pdf_path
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
    assert "Impulse" in fig.axes[5].get_ylabel()
    assert [ax.get_xlabel() for ax in fig.axes[3:]] == [
        "Time (h)",
        "Time (h)",
        "Time (h)",
    ]
    panel0_colors = {line.get_color() for line in fig.axes[0].lines}
    assert {
        "tab:orange",
        "tab:blue",
        "tab:green",
        "black",
    } <= panel0_colors
    for ax in fig.axes[:5]:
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

    assert len(fig.axes[5].collections) == 3
    marker_lines = [
        line for line in fig.axes[5].lines if line.get_marker() == "o"
    ]
    assert len(marker_lines) == 3
    assert {line.get_color() for line in marker_lines} == {
        "tab:orange",
        "tab:blue",
        "tab:green",
    }
    assert len(fig.legends) == 1
    assert [
        text.get_text() for text in fig.legends[0].get_texts()
    ] == ["IQ-law", "DE-optimized", "IQ-law-seeded optimal", "Target"]
    plt.close(fig)

    payload = pdf_path.read_bytes()
    assert payload.startswith(b"%PDF-")
    assert len(payload) > 1000

    source = SCRIPT_PATH.read_text(encoding="utf-8")
    assert 'matplotlib.use("Agg")' in source
    assert "plt.show" not in source
    assert "set_title" not in source
    assert "suptitle" not in source
    assert "tab:blue" in source
    assert "tab:orange" in source
    assert "tab:green" in source

    module_source = MODULE_PATH.read_text(encoding="utf-8")
    assert "import miro" not in module_source
    assert "from miro" not in module_source
    assert "miro/optimization.py" in module_source


def test_quick_script_smoke_headless(tmp_path):
    module = _load_script()
    output_dir = tmp_path / "e9_quick"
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
        timeout=240,
    )
    assert result.returncode == 0, result.stderr
    assert "Wrote" in result.stdout

    csv_path = output_dir / "optimal_comparison_metrics.csv"
    assert csv_path.exists()
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == module.METRICS_COLUMNS
        rows = list(reader)
    assert len(rows) == 5
    assert [row["method"] for row in rows] == [
        "iqlaw_baseline",
        "iq_projected_seed",
        "slsqp_iq_seed",
        "de_raw",
        "de_polish",
    ]
    for row in rows:
        assert row["n_impulses"] == "5"
        assert float(row["total_dv_ms"]) > 0.0
        assert float(row["total_tof_s"]) > 0.0
        assert float(row["max_scaled_mee_error"]) >= 0.0

    for filename in (
        "optimal_solutions.npz",
        "optimal_comparison_results.json",
        "optimal_comparison.pdf",
    ):
        path = output_dir / filename
        assert path.exists(), filename

    pdf_bytes = (output_dir / "optimal_comparison.pdf").read_bytes()
    assert pdf_bytes.startswith(b"%PDF-")
    npz = np.load(output_dir / "optimal_solutions.npz")
    for key in (
        "initial_cart_canonical",
        "target_mee_canonical",
        "iqlaw_times_s",
        "iqlaw_dvs_ms",
        "seed_x",
        "slsqp_x",
        "de_raw_x",
        "de_polish_x",
    ):
        assert key in npz.files
    assert npz["seed_x"].shape == (15,)
    assert npz["slsqp_dvs_ms"].shape == (5, 3)

    payload = json.loads(
        (output_dir / "optimal_comparison_results.json").read_text(
            encoding="utf-8"
        )
    )
    assert payload["settings"]["quick"] is True
    assert payload["settings"]["n_impulses"] == 5
    assert len(payload["rows"]) == 5
    assert "de" in payload["optimizers"]
    assert "slsqp" in payload["optimizers"]
