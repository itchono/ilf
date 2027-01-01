"""J2-enabled impulsive IQLaw rendezvous study.

For each selected case the script runs:

- ``traditional``: a J2 IQLaw orbit-matching stage with ``phasing_k = 0``,
  followed by two terminal strategies evaluated from the same stage result:
  a two-body-target Lambert baseline and a secular-J2 aim-ahead Lambert plan.
- ``hybrid``: the same workflow with Naasz phasing active during the J2 IQLaw
  stage (``--phasing-k``, default 0.005).
- ``direct``: a single J2 IQLaw run with direct phasing gain
  (``--direct-k``, default 0.05) and phase-aware stopping
  (``--phase-tol``, default 0.01 rad), with no Lambert terminal.

All chaser and target trajectories are propagated under two-body + J2 with
:func:`ilf.sim.propagate_discrete_guidance_rendezvous_j2`; terminal actual
flights are checked with :func:`ilf.rendezvous.evaluate_j2_terminal_rendezvous`.
The script writes a CSV, a LaTeX summary table, headless PDF figures, and
prints a concise summary. No blocking interactive display is used.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import numpy as np
from matplotlib import pyplot as plt

from ilf.converters import keplerian_to_mee
from ilf.guidance import IQLaw
from ilf.guidance.phasing import wrap_to_pi
from ilf.j2 import J2_EARTH, R_BODY_ND
from ilf.maneuvers import (
    apply_lambert_terminal,
    plan_lambert_rendezvous,
    plan_lambert_rendezvous_secular_j2,
)
from ilf.nondim import LU, MU_EARTH, TU, nondimensionalize_cartesian
from ilf.plotting import (
    FIG_LARGE,
    FIG_SMALL,
    apply_style,
    finish_figure,
    plot_elements,
    plot_impulse_stem,
    plot_trajectory_3d,
)
from ilf.rendezvous import evaluate_j2_terminal_rendezvous
from ilf.sim import propagate_discrete_guidance_rendezvous_j2
from ilf.trajectory import Trajectory

# Dimensionful Keplerian test cases [a(m), e, i(rad), raan(rad), argp(rad), nu(rad)].
CASES: dict[str, dict[str, np.ndarray]] = {
    "paper": {
        "chaser": np.array(
            [7164040.5518, 0.0019, 1.5079, 2.8765, 0.8909, 5.3923]
        ),
        "target": np.array(
            [6989199.3166, 0.0030, 1.5081, 2.6417, 2.1655, 1.8687]
        ),
    },
    "strong50": {
        "chaser": np.array([7200e3, 0.02, 0.855211333, 0.9, 0.5, 5.0]),
        "target": np.array([7000e3, 0.01, 0.872664626, 0.6, 1.2, 1.5]),
    },
    "high70": {
        "chaser": np.array([7800e3, 0.03, 1.221730476, 2.0, 0.4, 3.0]),
        "target": np.array([7600e3, 0.04, 1.195550538, 2.3, 1.1, 0.8]),
    },
}

MODE_NAMES = ("traditional", "hybrid", "direct")
CASE_NAMES = tuple(CASES)

CSV_COLUMNS = [
    "case",
    "mode",
    "strategy",
    "iqlaw_impulses",
    "stage_dv_ms",
    "stage_tof_s",
    "stage_tof_h",
    "stage_final_clf",
    "stage_status",
    "stage_converged",
    "terminal_dv1_ms",
    "terminal_dv2_ms",
    "total_dv_ms",
    "total_tof_s",
    "total_tof_h",
    "total_impulses",
    "terminal_separation_km",
    "final_phase_rad",
    "final_phase_deg",
    "final_velocity_error_ms",
    "target_prediction_error_km",
    "chaser_j2_deviation_km",
    "lambert_revs",
    "lambert_is_low_path",
    "lambert_position_residual",
    "lambert_velocity_residual",
    "lambert_final_velocity_match_residual",
    "direct_clf_converged",
    "direct_phase_converged",
    "direct_physical_converged",
    "status",
    "error",
]

_TABLE_HEADERS = {
    "case": "Case",
    "mode": "Mode",
    "strategy": "Strategy",
    "iqlaw_impulses": "IQLaw imp.",
    "stage_dv_ms": r"Stage $\Delta v$ (m/s)",
    "stage_tof_s": "Stage ToF (s)",
    "stage_tof_h": "Stage ToF (h)",
    "stage_final_clf": "Stage final CLF",
    "stage_status": "Stage status",
    "stage_converged": "Stage conv.",
    "terminal_dv1_ms": r"Term $\Delta v_1$ (m/s)",
    "terminal_dv2_ms": r"Term $\Delta v_2$ (m/s)",
    "total_dv_ms": r"Total $\Delta v$ (m/s)",
    "total_tof_s": "Total ToF (s)",
    "total_tof_h": "Total ToF (h)",
    "total_impulses": "Total imp.",
    "terminal_separation_km": "Terminal sep. (km)",
    "final_phase_rad": "Phase (rad)",
    "final_phase_deg": "Phase (deg)",
    "final_velocity_error_ms": "Vel. error (m/s)",
    "target_prediction_error_km": "Pred. error (km)",
    "chaser_j2_deviation_km": "Chaser J2 dev. (km)",
    "lambert_revs": "Lambert revs",
    "lambert_is_low_path": "Low path",
    "lambert_position_residual": "Lambert pos. res.",
    "lambert_velocity_residual": "Lambert vel. res.",
    "lambert_final_velocity_match_residual": "Lambert match res.",
    "direct_clf_converged": "Direct CLF conv.",
    "direct_phase_converged": "Direct phase conv.",
    "direct_physical_converged": "Direct phys. conv.",
    "status": "Status",
    "error": "Error",
}


def _parse_selection(value: str | None, allowed: tuple[str, ...], name: str) -> list[str]:
    """Parse a comma/whitespace-separated selection (or ``None`` = all)."""
    if value is None:
        return list(allowed)
    text = str(value).strip()
    if not text or text.lower() == "all":
        return list(allowed)
    tokens = [token for token in re.split(r"[,\s]+", text) if token]
    selected: list[str] = []
    for token in tokens:
        key = token.lower()
        if key == "all":
            for item in allowed:
                if item not in selected:
                    selected.append(item)
            continue
        if key not in allowed:
            raise ValueError(
                f"Unknown {name} {token!r}; expected one or more of {allowed}."
            )
        if key not in selected:
            selected.append(key)
    if not selected:
        raise ValueError(f"No {name} selected.")
    return selected


def parse_cases(value: str | None) -> list[str]:
    """Parse ``--cases`` into a validated list of case names."""
    return _parse_selection(value, CASE_NAMES, "case")


def parse_modes(value: str | None) -> list[str]:
    """Parse ``--modes`` into a validated list of mode names."""
    return _parse_selection(value, MODE_NAMES, "mode")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        description=(
            "Run J2-enabled impulsive IQLaw rendezvous cases and modes, "
            "evaluate baseline and secular-J2 aim-ahead Lambert terminals, "
            "and write CSV, LaTeX table, and headless PDF outputs."
        )
    )
    parser.add_argument(
        "--cases",
        default=None,
        help="Comma-separated cases (paper,strong50,high70) or 'all'. Default: all.",
    )
    parser.add_argument(
        "--modes",
        default=None,
        help="Comma-separated modes (traditional,hybrid,direct) or 'all'. Default: all.",
    )
    parser.add_argument(
        "--n-rev",
        type=int,
        default=3,
        help="Target revolutions spanned by the Lambert terminal. Default: 3.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=50,
        help="Maximum impulses per guidance simulation. Default: 50.",
    )
    parser.add_argument(
        "--conv-tol",
        type=float,
        default=1e-6,
        help="CLF convergence tolerance. Default: 1e-6.",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=100.0,
        help="Discrete IQLaw LM parameter gamma. Default: 100.",
    )
    parser.add_argument(
        "--phasing-k",
        type=float,
        default=0.005,
        help="Naasz phasing gain for hybrid mode. Default: 0.005.",
    )
    parser.add_argument(
        "--direct-k",
        "--direct-phasing-k",
        "--direct-gain",
        dest="direct_k",
        type=float,
        default=0.05,
        help="Naasz phasing gain for direct mode. Default: 0.05.",
    )
    parser.add_argument(
        "--phase-tol",
        type=float,
        default=0.01,
        help="Direct-mode phase stopping tolerance in radians. Default: 0.01.",
    )
    parser.add_argument(
        "--j2-rtol",
        type=float,
        default=1e-8,
        help="Adaptive J2 relative tolerance. Default: 1e-8.",
    )
    parser.add_argument(
        "--j2-atol",
        type=float,
        default=1e-8,
        help="Adaptive J2 absolute tolerance. Default: 1e-8.",
    )
    parser.add_argument(
        "--j2-max-steps",
        type=int,
        default=4096,
        help="Maximum adaptive solver steps per propagation. Default: 4096.",
    )
    parser.add_argument(
        "--j2-solver",
        choices=("Tsit5", "Dopri5", "Dopri8", "Bosh3"),
        default="Tsit5",
        help="Diffrax explicit Runge-Kutta solver. Default: Tsit5.",
    )
    parser.add_argument(
        "--trajectory-samples",
        type=int,
        default=500,
        help="Dense chaser/target J2 trajectory samples per run. Default: 500.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for CSV, LaTeX table, and PDF plots. Default: outputs/.",
    )
    parser.add_argument(
        "--quick",
        "--smoke",
        dest="quick",
        action="store_true",
        help=(
            "Small bounded test configuration: paper case, short stage, "
            "one terminal revolution, coarse sampling. Explicit flags override."
        ),
    )
    args = parser.parse_args(raw_argv)

    def _provided(option: str) -> bool:
        return any(
            token == option or token.startswith(option + "=")
            for token in raw_argv
        )

    if args.quick:
        if not _provided("--cases"):
            args.cases = "paper"
        if not _provided("--modes"):
            args.modes = "traditional,hybrid,direct"
        if not _provided("--max-steps"):
            args.max_steps = 6
        if not _provided("--n-rev"):
            args.n_rev = 1
        if not _provided("--trajectory-samples"):
            args.trajectory_samples = 41
        if not _provided("--j2-rtol"):
            args.j2_rtol = 1e-7
        if not _provided("--j2-atol"):
            args.j2_atol = 1e-7
        if not _provided("--j2-max-steps"):
            args.j2_max_steps = 1024

    try:
        args.cases = parse_cases(args.cases)
        args.modes = parse_modes(args.modes)
    except ValueError as exc:
        parser.error(str(exc))

    if args.n_rev < 1:
        parser.error("--n-rev must be >= 1")
    if args.max_steps < 1:
        parser.error("--max-steps must be >= 1")
    if args.conv_tol <= 0.0:
        parser.error("--conv-tol must be > 0")
    if args.gamma <= 0.0:
        parser.error("--gamma must be > 0")
    if not np.isfinite(args.phasing_k) or args.phasing_k < 0.0:
        parser.error("--phasing-k must be finite and >= 0")
    if not np.isfinite(args.direct_k) or args.direct_k < 0.0:
        parser.error("--direct-k must be finite and >= 0")
    if not np.isfinite(args.phase_tol) or args.phase_tol <= 0.0:
        parser.error("--phase-tol must be finite and > 0")
    if args.j2_rtol <= 0.0 or args.j2_atol <= 0.0:
        parser.error("--j2-rtol and --j2-atol must be > 0")
    if args.j2_max_steps < 1:
        parser.error("--j2-max-steps must be >= 1")
    if args.trajectory_samples < 2:
        parser.error("--trajectory-samples must be >= 2")
    return args


def _build_iqlaw(args: argparse.Namespace) -> IQLaw:
    """Build the IQLaw guidance law used for all cases."""
    return IQLaw(
        params={
            "woe": np.ones(5),
            "kp": 100.0,
            "wp": 1.0,
            "rp_min": 6878e3,
            "deadband": np.zeros(5),
        },
        gamma=float(args.gamma),
    )


def _case_mee(case_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Return dimensional MEE chaser and target states for a case."""
    spec = CASES[case_name]
    return (
        keplerian_to_mee(spec["chaser"]),
        keplerian_to_mee(spec["target"]),
    )


def run_stage(
    case_name: str, mode: str, args: argparse.Namespace
) -> Any:
    """Run one J2 IQLaw stage for a traditional or hybrid row group."""
    if mode not in ("traditional", "hybrid"):
        raise ValueError(f"run_stage requires traditional or hybrid, got {mode!r}")
    phasing_k = 0.0 if mode == "traditional" else float(args.phasing_k)
    mee_chaser, mee_target = _case_mee(case_name)
    return propagate_discrete_guidance_rendezvous_j2(
        _build_iqlaw(args),
        initial_state=mee_chaser,
        target_state=mee_target,
        conv_tol=float(args.conv_tol),
        max_steps=int(args.max_steps),
        phasing_k=phasing_k,
        j2_enabled=True,
        phase_tol=None,
        j2_rtol=float(args.j2_rtol),
        j2_atol=float(args.j2_atol),
        j2_max_steps=int(args.j2_max_steps),
        j2_solver=str(args.j2_solver),
        trajectory_samples=int(args.trajectory_samples),
    )


def run_direct(case_name: str, args: argparse.Namespace) -> Any:
    """Run the J2 direct phase-aware simulation (no Lambert terminal)."""
    mee_chaser, mee_target = _case_mee(case_name)
    return propagate_discrete_guidance_rendezvous_j2(
        _build_iqlaw(args),
        initial_state=mee_chaser,
        target_state=mee_target,
        conv_tol=float(args.conv_tol),
        max_steps=int(args.max_steps),
        phasing_k=float(args.direct_k),
        j2_enabled=True,
        phase_tol=float(args.phase_tol),
        j2_rtol=float(args.j2_rtol),
        j2_atol=float(args.j2_atol),
        j2_max_steps=int(args.j2_max_steps),
        j2_solver=str(args.j2_solver),
        trajectory_samples=int(args.trajectory_samples),
    )


def _stage_fields(stage: Any) -> dict[str, Any]:
    """Extract common row fields from a J2 discrete simulation result."""
    sequence = stage.sequence
    n_impulses = len(sequence)
    times = np.asarray(sequence.impulse_times, dtype=float)
    vals = np.asarray(sequence.impulse_vals, dtype=float)
    if n_impulses > 0:
        total_dv = float(np.sum(np.linalg.norm(vals, axis=1)))
        total_tof = float(times[-1])
    else:
        total_dv = 0.0
        total_tof = 0.0
    clf_values = np.asarray(stage.clf_values, dtype=float)
    extras = stage.extras
    final_clf = float(
        extras.get(
            "final_clf",
            float(clf_values[-1]) if clf_values.size else float("nan"),
        )
    )
    stage_status = str(
        extras.get(
            "termination_reason",
            "converged"
            if extras.get("converged", stage.metrics.converged)
            else "max_steps",
        )
    )
    stage_converged = bool(extras.get("converged", stage.metrics.converged))
    return {
        "iqlaw_impulses": int(n_impulses),
        "stage_dv_ms": total_dv,
        "stage_tof_s": total_tof,
        "stage_tof_h": total_tof / 3600.0,
        "stage_final_clf": final_clf,
        "stage_status": stage_status,
        "stage_converged": stage_converged,
    }


def _blank_row() -> dict[str, Any]:
    """Return a row initialised with blanks for all CSV columns."""
    return {column: None for column in CSV_COLUMNS}


def terminal_state_inputs(stage: Any) -> tuple[np.ndarray, np.ndarray, float]:
    """Return terminal-epoch chaser/target SI states and target-period ToF."""
    sequence = stage.sequence
    if len(sequence) == 0:
        raise RuntimeError(
            "IQLaw stage produced no impulses; cannot plan a terminal rendezvous."
        )
    extras = stage.extras
    chaser_last = np.asarray(
        extras["chaser_cart_post_impulse"], dtype=float
    )[-1]
    target_last = np.asarray(
        extras["target_cart_at_impulse"], dtype=float
    )[-1]
    target_mee_last = np.asarray(
        extras["target_mee_at_impulse"], dtype=float
    )[-1]
    target_sma = float(target_mee_last[0])
    if not np.isfinite(target_sma) or target_sma <= 0.0:
        raise ValueError(f"Invalid terminal target SMA {target_sma!r}.")
    return chaser_last, target_last, target_sma


def plan_terminal(
    stage: Any,
    strategy: str,
    *,
    n_rev: int = 3,
    j2: float = J2_EARTH,
    r_body: float = R_BODY_ND,
    is_low_paths: tuple[bool, ...] = (True, False),
) -> Any:
    """
    Plan a baseline or secular-J2 aim-ahead terminal Lambert transfer.

    Inputs are taken from the J2 stage result at the last IQLaw impulse
    epoch. Planning is performed in canonical units with ``mu = 1``; the
    returned :class:`ilf.maneuvers.LambertTerminalPlan` is canonical. The
    target period is computed from the J2-propagated target SMA at that epoch.
    """
    if strategy not in ("baseline", "aim"):
        raise ValueError(f"Unknown terminal strategy {strategy!r}.")
    if n_rev < 1:
        raise ValueError("n_rev must be >= 1")
    chaser_last, target_last, target_sma = terminal_state_inputs(stage)
    period_s = 2.0 * math.pi * math.sqrt(target_sma**3 / MU_EARTH)
    tof_s = float(n_rev) * period_s
    chaser_nd = np.asarray(nondimensionalize_cartesian(chaser_last), dtype=float)
    target_nd = np.asarray(nondimensionalize_cartesian(target_last), dtype=float)
    tof_nd = tof_s / float(TU)
    revs_candidates = tuple(sorted({max(int(n_rev) - 1, 0), int(n_rev)}))
    if strategy == "baseline":
        return plan_lambert_rendezvous(
            chaser_nd[:3],
            chaser_nd[3:],
            target_nd[:3],
            target_nd[3:],
            tof_nd,
            mu=1.0,
            revs_candidates=revs_candidates,
            is_low_paths=is_low_paths,
        )
    return plan_lambert_rendezvous_secular_j2(
        chaser_nd[:3],
        chaser_nd[3:],
        target_nd[:3],
        target_nd[3:],
        tof_nd,
        mu=1.0,
        j2=float(j2),
        r_body=float(r_body),
        revs_candidates=revs_candidates,
        is_low_paths=is_low_paths,
    )


def evaluate_terminal_strategy(
    stage: Any,
    strategy: str,
    args: argparse.Namespace,
    case_name: str,
    mode: str,
    *,
    j2: float = J2_EARTH,
) -> dict[str, Any]:
    """Plan, combine, and evaluate one terminal strategy; never raises for
    Lambert/evaluation failures (the failure is recorded in the row)."""
    row = _blank_row()
    row.update(case=case_name, mode=mode, strategy=strategy)
    row.update(_stage_fields(stage))
    try:
        plan = plan_terminal(
            stage,
            strategy,
            n_rev=int(args.n_rev),
            j2=float(j2),
        )
    except Exception as exc:  # noqa: BLE001 - keep per-row failure safety
        row["status"] = "lambert_failed"
        row["error"] = f"{type(exc).__name__}: {exc}"
        return row

    dv1_si = np.asarray(plan.dv1, dtype=float) * float(LU) / float(TU)
    dv2_si = np.asarray(plan.dv2, dtype=float) * float(LU) / float(TU)
    tof_s = float(plan.tof) * float(TU)
    row.update(
        terminal_dv1_ms=float(np.linalg.norm(dv1_si)),
        terminal_dv2_ms=float(np.linalg.norm(dv2_si)),
        lambert_revs=int(plan.revs),
        lambert_is_low_path=bool(plan.is_low_path),
        lambert_position_residual=float(plan.position_residual),
        lambert_velocity_residual=float(plan.velocity_residual),
        lambert_final_velocity_match_residual=float(
            plan.final_velocity_match_residual
        ),
    )
    try:
        merged, _merged_clf = apply_lambert_terminal(
            stage.sequence, stage.clf_values, dv1_si, dv2_si, tof_s
        )
        merged_times = np.asarray(merged.impulse_times, dtype=float)
        merged_vals = np.asarray(merged.impulse_vals, dtype=float)
        total_dv = (
            float(np.sum(np.linalg.norm(merged_vals, axis=1)))
            if merged_vals.size
            else 0.0
        )
        total_tof = float(merged_times[-1]) if merged_times.size else 0.0
        row.update(
            total_dv_ms=total_dv,
            total_tof_s=total_tof,
            total_tof_h=total_tof / 3600.0,
            total_impulses=len(merged),
        )
    except Exception as exc:  # noqa: BLE001 - keep per-row failure safety
        row["status"] = "merge_failed"
        row["error"] = f"{type(exc).__name__}: {exc}"
        return row

    chaser_last, target_last, _target_sma = terminal_state_inputs(stage)
    chaser_nd = np.asarray(nondimensionalize_cartesian(chaser_last), dtype=float)
    target_nd = np.asarray(nondimensionalize_cartesian(target_last), dtype=float)
    predicted = None
    if strategy == "aim":
        predicted = np.concatenate(
            [plan.r_target_final, plan.v_target_final]
        )
    try:
        evaluation = evaluate_j2_terminal_rendezvous(
            chaser_nd,
            target_nd,
            plan.dv1,
            plan.dv2,
            plan.tof,
            target_final_predicted=predicted,
            plan=plan,
            j2=float(j2),
            r_body=R_BODY_ND,
            mu=1.0,
            rtol=float(args.j2_rtol),
            atol=float(args.j2_atol),
            max_steps=int(args.j2_max_steps),
            solver=str(args.j2_solver),
            units="canonical",
        )
    except Exception as exc:  # noqa: BLE001 - keep per-row failure safety
        row["status"] = "terminal_eval_failed"
        row["error"] = f"{type(exc).__name__}: {exc}"
        return row

    if not evaluation.success:
        row["status"] = "terminal_eval_failed"
        row["error"] = (
            f"status={evaluation.status} "
            f"chaser={evaluation.chaser_propagation_status} "
            f"target={evaluation.target_propagation_status}"
        )
        return row

    final_phase = float(evaluation.final_phase_diff)
    row.update(
        terminal_separation_km=float(evaluation.final_separation)
        * float(LU)
        / 1e3,
        final_phase_rad=final_phase,
        final_phase_deg=float(np.degrees(final_phase)),
        final_velocity_error_ms=float(evaluation.final_velocity_error)
        * float(LU)
        / float(TU),
        target_prediction_error_km=float(evaluation.target_prediction_error_pos)
        * float(LU)
        / 1e3,
        chaser_j2_deviation_km=float(evaluation.chaser_j2_deviation_pos)
        * float(LU)
        / 1e3,
        status="ok",
        error="",
    )
    return row


def build_direct_row(
    result: Any, case_name: str, args: argparse.Namespace
) -> dict[str, Any]:
    """Build the direct-mode row (no Lambert terminal)."""
    row = _blank_row()
    row.update(case=case_name, mode="direct", strategy="none")
    stage_fields = _stage_fields(result)
    row.update(stage_fields)
    row.update(
        total_dv_ms=stage_fields["stage_dv_ms"],
        total_tof_s=stage_fields["stage_tof_s"],
        total_tof_h=stage_fields["stage_tof_h"],
        total_impulses=stage_fields["iqlaw_impulses"],
    )
    extras = result.extras
    final_phase = float(extras["final_phase_diff_rad"])
    row.update(
        terminal_separation_km=float(extras["final_separation_m"]) / 1e3,
        final_phase_rad=final_phase,
        final_phase_deg=float(np.degrees(final_phase)),
        final_velocity_error_ms=float(extras["final_velocity_error_ms"]),
        direct_clf_converged=bool(extras["clf_converged"]),
        direct_phase_converged=bool(extras["phase_converged"]),
        direct_physical_converged=bool(extras["physical_converged"]),
        status=str(extras["termination_reason"]),
        error="" if extras["propagation_status"] == "ok" else str(
            extras["propagation_status"]
        ),
    )
    return row


def _error_rows(case_name: str, mode: str, exc: Exception) -> list[dict[str, Any]]:
    """Build failure rows for a case/mode without aborting the matrix."""
    strategies = ("none",) if mode == "direct" else ("baseline", "aim")
    rows = []
    for strategy in strategies:
        row = _blank_row()
        row.update(
            case=case_name,
            mode=mode,
            strategy=strategy,
            status="stage_error",
            error=f"{type(exc).__name__}: {exc}",
        )
        rows.append(row)
    return rows


def run_case_mode(
    case_name: str, mode: str, args: argparse.Namespace
) -> tuple[list[dict[str, Any]], Any | None]:
    """
    Run one case/mode and return its rows and primary result.

    For traditional/hybrid the J2 IQLaw stage is run exactly once and reused
    for both terminal strategies. Failures are captured as error rows.
    """
    try:
        if mode == "direct":
            result = run_direct(case_name, args)
            return [build_direct_row(result, case_name, args)], result
        stage = run_stage(case_name, mode, args)
        rows = [
            evaluate_terminal_strategy(stage, strategy, args, case_name, mode)
            for strategy in ("baseline", "aim")
        ]
        return rows, stage
    except Exception as exc:  # noqa: BLE001 - keep per-row failure safety
        return _error_rows(case_name, mode, exc), None


def _csv_value(value: Any) -> str:
    """Format one CSV cell value."""
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        val = float(value)
        if not np.isfinite(val):
            return ""
        return f"{val:.12g}"
    return str(value)


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    """Write summary rows to a CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {column: _csv_value(row.get(column)) for column in CSV_COLUMNS}
            )


def _latex_escape(text: str) -> str:
    """Escape simple LaTeX special characters in text cells."""
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in text)


def _latex_cell(value: Any) -> str:
    """Format one LaTeX table cell."""
    if value is None:
        return "--"
    if isinstance(value, (bool, np.bool_)):
        return "yes" if bool(value) else "no"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        val = float(value)
        if not np.isfinite(val):
            return "--"
        return f"{val:.6g}"
    text = str(value)
    if not text:
        return "--"
    return _latex_escape(text)


def format_latex_table(rows: list[dict[str, Any]]) -> str:
    """Format summary rows as a LaTeX ``tblr`` table."""
    alignment = "lll" + "r" * (len(CSV_COLUMNS) - 3)
    header = " & ".join(
        _TABLE_HEADERS[column] for column in CSV_COLUMNS
    )
    lines = [
        r"\begin{tblr}{"
        + f"colspec={{{alignment}}}, row{{1}}={{font=\\bfseries}}"
        + "}",
        r"\toprule",
        header + r" \\",
        r"\midrule",
    ]
    for row in rows:
        cells = " & ".join(
            _latex_cell(row.get(column)) for column in CSV_COLUMNS
        )
        lines.append(cells + r" \\")
    lines.extend([r"\bottomrule", r"\end{tblr}"])
    return "\n".join(lines) + "\n"


def _fmt(value: Any, spec: str = ".3f") -> str:
    """Format a value for the concise console summary."""
    if value is None:
        return "--"
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(float(value)):
            return "--"
        return format(float(value), spec)
    return str(value)


def format_summary(rows: list[dict[str, Any]]) -> str:
    """Return a concise textual summary of the matrix rows."""
    lines: list[str] = []
    for row in rows:
        mode = row.get("mode")
        prefix = (
            f"[{row.get('case')}/{mode}/{row.get('strategy')}]"
        )
        if mode == "direct":
            lines.append(
                f"{prefix} direct impulses={row.get('total_impulses')} "
                f"dv={_fmt(row.get('total_dv_ms'), '.1f')} m/s "
                f"tof={_fmt(row.get('total_tof_h'), '.2f')} h "
                f"CLF={_fmt(row.get('stage_final_clf'), '.3e')} "
                f"sep={_fmt(row.get('terminal_separation_km'), '.2f')} km "
                f"phase={_fmt(row.get('final_phase_rad'), '.5f')} rad "
                f"vel={_fmt(row.get('final_velocity_error_ms'), '.2f')} m/s "
                f"CLFconv={_fmt(row.get('direct_clf_converged'))} "
                f"phaseconv={_fmt(row.get('direct_phase_converged'))} "
                f"physconv={_fmt(row.get('direct_physical_converged'))} "
                f"status={row.get('status')}"
            )
            continue
        if row.get("status") != "ok":
            lines.append(
                f"{prefix} FAILED status={row.get('status')} "
                f"error={row.get('error')}"
            )
            continue
        lines.append(
            f"{prefix} IQLaw={row.get('iqlaw_impulses')} imp "
            f"stage_dv={_fmt(row.get('stage_dv_ms'), '.1f')} m/s "
            f"stage_tof={_fmt(row.get('stage_tof_h'), '.2f')} h "
            f"stage_clf={_fmt(row.get('stage_final_clf'), '.3e')} "
            f"({row.get('stage_status')}) | "
            f"dv1={_fmt(row.get('terminal_dv1_ms'), '.1f')} "
            f"dv2={_fmt(row.get('terminal_dv2_ms'), '.1f')} m/s | "
            f"total={_fmt(row.get('total_dv_ms'), '.1f')} m/s "
            f"{_fmt(row.get('total_tof_h'), '.2f')} h "
            f"{row.get('total_impulses')} imp | "
            f"sep={_fmt(row.get('terminal_separation_km'), '.2f')} km "
            f"phase={_fmt(row.get('final_phase_rad'), '.5f')} rad "
            f"vel={_fmt(row.get('final_velocity_error_ms'), '.2f')} m/s | "
            f"pred_err={_fmt(row.get('target_prediction_error_km'), '.2f')} km "
            f"j2_dev={_fmt(row.get('chaser_j2_deviation_km'), '.2f')} km | "
            f"Lambert revs={row.get('lambert_revs')} "
            f"low={_fmt(row.get('lambert_is_low_path'))} "
            f"res=({_fmt(row.get('lambert_position_residual'), '.2e')},"
            f"{_fmt(row.get('lambert_velocity_residual'), '.2e')},"
            f"{_fmt(row.get('lambert_final_velocity_match_residual'), '.2e')}) "
            f"status={row.get('status')}"
        )

    # Honest aim-vs-baseline deltas for terminal rows.
    by_key = {
        (row.get("case"), row.get("mode"), row.get("strategy")): row
        for row in rows
    }
    delta_lines: list[str] = []
    for case_name in dict.fromkeys(row.get("case") for row in rows):
        for mode in ("traditional", "hybrid"):
            baseline = by_key.get((case_name, mode, "baseline"))
            aim = by_key.get((case_name, mode, "aim"))
            if baseline is None or aim is None:
                continue
            if baseline.get("status") != "ok" or aim.get("status") != "ok":
                delta_lines.append(
                    f"[{case_name}/{mode}] aim-vs-baseline unavailable "
                    f"(baseline={baseline.get('status')}, aim={aim.get('status')})"
                )
                continue
            delta_lines.append(
                f"[{case_name}/{mode}] aim-baseline: "
                f"miss {_fmt(aim.get('terminal_separation_km'), '.2f')} - "
                f"{_fmt(baseline.get('terminal_separation_km'), '.2f')} = "
                f"{_fmt(float(aim['terminal_separation_km']) - float(baseline['terminal_separation_km']), '+.2f')} km, "
                f"total_dv {_fmt(float(aim['total_dv_ms']) - float(baseline['total_dv_ms']), '+.2f')} m/s, "
                f"pred_err {_fmt(float(aim['target_prediction_error_km']) - float(baseline['target_prediction_error_km']), '+.2f')} km"
            )
    if delta_lines:
        lines.append("Aim-vs-baseline deltas:")
        lines.extend(delta_lines)
    return "\n".join(lines)


def _plot_phase_j2(result: Any, title: str, save_path: Path) -> None:
    """Plot phase difference, separation, and Naasz SMA offset for J2 runs."""
    apply_style()
    target = result.target_trajectory
    if target is None:
        raise ValueError("Result has no target trajectory.")
    chaser = result.trajectory
    ch_cart = chaser.to_cartesian()
    tg_cart = target.to_cartesian()
    ch_mee = chaser.to_mee()
    tg_mee = target.to_mee()
    phase_deg = np.degrees(
        np.asarray(
            wrap_to_pi(ch_mee.states[:, 5] - tg_mee.states[:, 5]),
            dtype=float,
        )
    )
    separation_km = (
        np.linalg.norm(
            ch_cart.states[:, :3] - tg_cart.states[:, :3], axis=1
        )
        / 1e3
    )
    time_h = chaser.times / 3600.0
    extras = result.extras
    t_imp = np.asarray(extras.get("impulse_times", []), dtype=float)
    phasing_k = float(result.metadata.get("phasing_k", 0.0))
    has_aug = (
        phasing_k > 0.0
        and t_imp.size > 0
        and np.asarray(extras.get("augmented_target_sma", [])).size > 0
        and np.asarray(extras.get("actual_target_sma", [])).size > 0
    )
    n_rows = 3 if has_aug else 2
    fig, axes = plt.subplots(n_rows, 1, figsize=FIG_LARGE, sharex=True)
    axes = np.atleast_1d(axes)
    ax_phase, ax_sep = axes[0], axes[1]
    ax_phase.plot(
        time_h, phase_deg, color="black", label="J2 wrapped phase difference"
    )
    ax_phase.set_ylabel(r"$\Delta L$ (deg)")
    ax_phase.axhline(0.0, color="gray", linewidth=0.8, linestyle=":")
    ax_phase.legend(fontsize=8)
    ax_sep.semilogy(
        time_h,
        np.maximum(separation_km, 1e-12),
        color="black",
        label="J2 separation",
    )
    ax_sep.set_ylabel("Separation (km)")
    ax_sep.set_xlabel("Time (h)")
    ax_sep.legend(fontsize=8)

    if t_imp.size > 0:
        ch_imp_cart = np.asarray(
            extras["chaser_cart_pre_impulse"], dtype=float
        )
        tg_imp_cart = np.asarray(
            extras["target_cart_at_impulse"], dtype=float
        )
        ch_imp_mee = (
            Trajectory(
                times=t_imp, states=ch_imp_cart, state_type="cartesian"
            )
            .to_mee()
            .states
        )
        tg_imp_mee = (
            Trajectory(
                times=t_imp, states=tg_imp_cart, state_type="cartesian"
            )
            .to_mee()
            .states
        )
        imp_phase_deg = np.degrees(
            np.asarray(
                wrap_to_pi(ch_imp_mee[:, 5] - tg_imp_mee[:, 5]),
                dtype=float,
            )
        )
        imp_sep_km = (
            np.linalg.norm(
                ch_imp_cart[:, :3] - tg_imp_cart[:, :3], axis=1
            )
            / 1e3
        )
        t_imp_h = t_imp / 3600.0
        ax_phase.scatter(t_imp_h, imp_phase_deg, color="red", s=14, zorder=5)
        ax_sep.scatter(
            t_imp_h,
            np.maximum(imp_sep_km, 1e-12),
            color="red",
            s=14,
            zorder=5,
        )

    if has_aug:
        ax_aug = axes[2]
        t_step_start = np.concatenate([[0.0], t_imp[:-1]])
        aug_offset_km = (
            np.asarray(extras["augmented_target_sma"], dtype=float)
            - np.asarray(extras["actual_target_sma"], dtype=float)
        ) / 1e3
        ax_aug.plot(
            t_step_start / 3600.0,
            aug_offset_km,
            marker="o",
            markersize=4,
            color="black",
            label=r"$a_t^* - a_t$ (step start)",
        )
        ax_aug.axhline(0.0, color="gray", linewidth=0.8, linestyle=":")
        ax_aug.set_ylabel("Augmented SMA offset (km)")
        ax_aug.set_xlabel("Time (h)")
        ax_aug.legend(fontsize=8)
    else:
        ax_sep.set_xlabel("Time (h)")

    fig.suptitle(title)
    finish_figure(fig, save_path=save_path)


def save_result_plots(
    case_name: str, mode: str, result: Any, output_dir: Path
) -> list[Path]:
    """Save standard headless J2 trajectory/element/phase/impulse PDFs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stage_desc = (
        "J2 direct phasing"
        if mode == "direct"
        else f"J2 {mode} IQLaw stage"
    )
    base_title = f"{case_name} | {mode} | {stage_desc}"
    trajectory_path = output_dir / f"j2_{case_name}_{mode}_trajectory.pdf"
    elements_path = output_dir / f"j2_{case_name}_{mode}_elements.pdf"
    phase_path = output_dir / f"j2_{case_name}_{mode}_phase.pdf"
    impulses_path = output_dir / f"j2_{case_name}_{mode}_impulses.pdf"

    impulse_positions = np.asarray(
        result.extras.get("chaser_cart_pre_impulse", np.zeros((0, 6))),
        dtype=float,
    ).reshape(-1, 6)
    plot_trajectory_3d(
        result.trajectory,
        target=result.target_trajectory,
        impulses=impulse_positions,
        title=f"{base_title} (J2 trajectories)",
        save_path=trajectory_path,
    )
    plot_elements(
        result.trajectory,
        state_type="mee",
        target=result.target_trajectory,
        title=f"{base_title} (J2 MEE elements)",
        save_path=elements_path,
    )
    _plot_phase_j2(
        result,
        f"{base_title} (J2 phase and separation)",
        phase_path,
    )
    plot_impulse_stem(
        result.sequence,
        title=f"{base_title} (J2 impulses)",
        save_path=impulses_path,
    )
    return [trajectory_path, elements_path, phase_path, impulses_path]


def save_summary_plot(
    case_name: str,
    mode: str,
    rows: list[dict[str, Any]],
    output_dir: Path,
) -> Path | None:
    """Save a small bar chart comparing final miss across row strategies."""
    finite_rows = [
        (str(row.get("strategy")), float(row["terminal_separation_km"]))
        for row in rows
        if row.get("terminal_separation_km") is not None
        and np.isfinite(float(row["terminal_separation_km"]))
    ]
    if not finite_rows:
        return None
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"j2_{case_name}_{mode}_comparison.pdf"
    apply_style()
    fig, ax = plt.subplots(1, 1, figsize=FIG_SMALL)
    labels = [item[0] for item in finite_rows]
    values = [item[1] for item in finite_rows]
    colors = [
        {"baseline": "tab:blue", "aim": "tab:orange"}.get(label, "tab:green")
        for label in labels
    ]
    positions = np.arange(len(labels))
    ax.bar(positions, values, color=colors, width=0.6)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Terminal separation (km)")
    ax.set_xlabel("Terminal strategy")
    ax.set_title(f"{case_name} | {mode} | J2 final miss")
    ax.set_ylim(bottom=0.0)
    finish_figure(fig, save_path=path)
    return path


def main(argv: list[str] | None = None) -> None:
    """Run the selected J2 rendezvous matrix and write all outputs."""
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    start_time = time.perf_counter()
    rows: list[dict[str, Any]] = []
    pdf_paths: list[Path] = []
    print(
        "J2 rendezvous study: "
        f"cases={','.join(args.cases)} modes={','.join(args.modes)} "
        f"n_rev={args.n_rev} max_steps={args.max_steps} "
        f"conv_tol={args.conv_tol:g} gamma={args.gamma:g} "
        f"phasing_k={args.phasing_k:g} direct_k={args.direct_k:g} "
        f"phase_tol={args.phase_tol:g} "
        f"j2_rtol={args.j2_rtol:g} j2_atol={args.j2_atol:g} "
        f"j2_max_steps={args.j2_max_steps} solver={args.j2_solver}"
    )
    for case_name in args.cases:
        for mode in args.modes:
            t_case = time.perf_counter()
            run_rows, primary = run_case_mode(case_name, mode, args)
            rows.extend(run_rows)
            elapsed = time.perf_counter() - t_case
            if primary is not None:
                try:
                    pdf_paths.extend(
                        save_result_plots(
                            case_name, mode, primary, args.output_dir
                        )
                    )
                    summary_plot = save_summary_plot(
                        case_name, mode, run_rows, args.output_dir
                    )
                    if summary_plot is not None:
                        pdf_paths.append(summary_plot)
                except Exception as exc:  # noqa: BLE001  # pragma: no cover - plotting guard
                    print(
                        f"Warning: plotting failed for {case_name}/{mode}: "
                        f"{type(exc).__name__}: {exc}",
                        file=sys.stderr,
                    )
                print(
                    f"Ran {case_name}/{mode} in {elapsed:.2f} s "
                    f"(J2 operations; stage reuse for terminal strategies)"
                )
            else:
                print(
                    f"Ran {case_name}/{mode} in {elapsed:.2f} s (failed rows recorded)"
                )

    csv_path = args.output_dir / "j2_rendezvous_metrics.csv"
    table_path = args.output_dir / "j2_rendezvous_summary.tex"
    write_csv(rows, csv_path)
    table_path.write_text(format_latex_table(rows), encoding="utf-8")

    print(format_summary(rows))
    total_wall = time.perf_counter() - start_time
    print(
        f"Summary: {len(rows)} rows, {len(pdf_paths)} PDFs, "
        f"wall={total_wall:.2f} s"
    )
    print(f"Wrote {csv_path}")
    print(f"Wrote {table_path}")
    for path in pdf_paths:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
