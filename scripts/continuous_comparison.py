"""Compare continuous and impulsive Lyapunov guidance laws.

Runs matched law pairs on three dimensionful test cases:

- ``paper``: Keplerian chaser/target from the paper test case.
- ``leo_raise``: near-circular inclined LEO orbit raise.
- ``gto_eccentric``: eccentric GTO-like orbit raise/eccentricity reduction.

For each case and law pair the script runs the continuous law (``CCM``,
``Ilgen``, or ``QLaw``) and, unless ``--no-discrete`` is given, the
corresponding impulsive law (``ICCM``, ``ImpIlgen``, or ``IQLaw``). It writes a
metrics CSV, prints a concise summary, and saves headless PDF plots
(trajectory, 2x3 elements, CLF, continuous control history, and impulse
ball-and-stick). ``--quick`` runs a small smoke subset (paper case, one law
pair, short continuous horizon) by default.

Notes
-----
- The continuous simulator assumes constant thrust acceleration ``max_accel``
  and no mass model.
- When ``--j2`` is enabled, continuous and discrete simulations both include
  J2 and passively propagate the target under two-body + J2 dynamics. Discrete
  visual histories use piecewise impulse-epoch states from the J2 diagnostics
  (not a dense J2 integration); metrics come from the simulated impulse
  sequence. A failed discrete propagation is reported as a failure status and
  is never counted as converged.
- QLaw/IQLaw use zero deadband for these comparisons.
"""

import argparse
import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import jax.numpy as jnp
import numpy as np
from matplotlib import pyplot as plt

from ilf.converters import keplerian_to_cartesian, keplerian_to_mee
from ilf.guidance import CCM, ICCM, Ilgen, ImpIlgen, IQLaw, QLaw
from ilf.nondim import LU, MU_EARTH
from ilf.plotting import (
    FIG_LARGE,
    FIG_SMALL,
    apply_style,
    finish_figure,
    plot_clf,
    plot_control_history,
    plot_elements,
    plot_impulse_stem,
    plot_trajectory_3d,
)
from ilf.sim import (
    ContinuousResult,
    propagate_continuous_guidance,
    propagate_discrete_guidance,
    propagate_discrete_guidance_j2,
)
from ilf.trajectory import DiscreteResult, Trajectory

# Paper test-case dimensional Keplerian states [a(m), e, i, raan, argp, nu].
KEP0_CHASER = np.array([7164040.5518, 0.0019, 1.5079, 2.8765, 0.8909, 5.3923])
KEP0_TARGET = np.array([6989199.3166, 0.0030, 1.5081, 2.6417, 2.1655, 1.8687])

# Novel near-circular inclined LEO raise (7000 km -> 7300 km).
LEO_RAISE_CHASER = np.array(
    [
        7000e3,
        0.001,
        np.deg2rad(45.0),
        np.deg2rad(30.0),
        np.deg2rad(60.0),
        np.deg2rad(20.0),
    ]
)
LEO_RAISE_TARGET = np.array(
    [
        7300e3,
        0.002,
        np.deg2rad(45.2),
        np.deg2rad(30.5),
        np.deg2rad(62.0),
        np.deg2rad(80.0),
    ]
)

# Eccentric GTO-like orbit raise/perigee raise (a=18000 km, e=0.60 ->
# a=22000 km, e=0.35), with the initial perigee near the 6878 km penalty floor.
GTO_ECC_CHASER = np.array(
    [
        18000e3,
        0.60,
        np.deg2rad(28.5),
        np.deg2rad(40.0),
        np.deg2rad(180.0),
        np.deg2rad(10.0),
    ]
)
GTO_ECC_TARGET = np.array(
    [
        22000e3,
        0.35,
        np.deg2rad(28.0),
        np.deg2rad(42.0),
        np.deg2rad(185.0),
        np.deg2rad(30.0),
    ]
)

DEFAULT_MAX_ACCEL = 3.0 / 700.0  # m/s^2
DEFAULT_CONV_TOL = 1e-6
DISCRETE_MAX_STEPS = 50
QUICK_MAX_TIME_H = 1.0

LAW_KEYS = ("ccm", "ilgen", "qlaw")
LAW_PAIRS = {
    "ccm": ("CCM", "ICCM"),
    "ilgen": ("Ilgen", "ImpIlgen"),
    "qlaw": ("QLaw", "IQLaw"),
}
DISCRETE_GAMMAS = {"ccm": 200.0, "ilgen": 50.0, "qlaw": 100.0}
RP_MIN = 6878e3


@dataclass(frozen=True)
class CaseSpec:
    """Dimensionful test case with a default continuous horizon."""

    name: str
    kep_chaser: np.ndarray
    kep_target: np.ndarray
    default_max_time_h: float


CASE_SPECS = {
    "paper": CaseSpec(
        name="paper",
        kep_chaser=KEP0_CHASER,
        kep_target=KEP0_TARGET,
        default_max_time_h=250.0,
    ),
    "leo_raise": CaseSpec(
        name="leo_raise",
        kep_chaser=LEO_RAISE_CHASER,
        kep_target=LEO_RAISE_TARGET,
        default_max_time_h=400.0,
    ),
    "gto_eccentric": CaseSpec(
        name="gto_eccentric",
        kep_chaser=GTO_ECC_CHASER,
        kep_target=GTO_ECC_TARGET,
        default_max_time_h=400.0,
    ),
}
CASE_KEYS = tuple(CASE_SPECS)

CSV_COLUMNS = [
    "case",
    "law_key",
    "law_pair",
    "j2",
    "max_accel_ms2",
    "conv_tol",
    "max_time_s",
    "discrete_converged",
    "discrete_status",
    "discrete_tof_s",
    "discrete_tof_h",
    "discrete_total_dv_ms",
    "discrete_n_impulses",
    "discrete_final_clf",
    "discrete_initial_clf",
    "discrete_propagation_status",
    "continuous_converged",
    "continuous_status",
    "continuous_tof_s",
    "continuous_tof_h",
    "continuous_total_dv_ms",
    "continuous_thrust_duration_s",
    "continuous_thrust_duration_h",
    "continuous_n_steps",
    "continuous_n_accepted_steps",
    "continuous_n_rejected_steps",
    "continuous_final_clf",
    "continuous_initial_clf",
    "dv_ratio_continuous_to_discrete",
    "continuous_wall_s",
    "discrete_wall_s",
]


def build_continuous_law(law_key: str) -> Any:
    """Construct a fresh continuous guidance law for ``law_key``."""
    if law_key == "ccm":
        return CCM(
            params={"k": 10.0, "kp": 100.0, "wp": 1.0, "rp_min": RP_MIN}
        )
    if law_key == "ilgen":
        return Ilgen(
            params={
                "W": np.diag([1.0, 1.0, 1.0, 1.0, 1.0]),
                "kp": 100.0,
                "wp": 1.0,
                "rp_min": RP_MIN,
            }
        )
    if law_key == "qlaw":
        return QLaw(
            params={
                "woe": np.ones(5),
                "kp": 100.0,
                "wp": 1.0,
                "rp_min": RP_MIN,
                "deadband": np.zeros(5),
            }
        )
    raise ValueError(f"Unknown law key {law_key!r}")


def build_discrete_law(law_key: str) -> Any:
    """Construct a fresh impulsive guidance law for ``law_key``."""
    gamma = DISCRETE_GAMMAS[law_key]
    if law_key == "ccm":
        return ICCM(
            params={"k": 10.0, "kp": 100.0, "wp": 1.0, "rp_min": RP_MIN},
            gamma=gamma,
        )
    if law_key == "ilgen":
        return ImpIlgen(
            params={
                "W": np.diag([1.0, 1.0, 1.0, 1.0, 1.0]),
                "kp": 100.0,
                "wp": 1.0,
                "rp_min": RP_MIN,
            },
            gamma=gamma,
        )
    if law_key == "qlaw":
        return IQLaw(
            params={
                "woe": np.ones(5),
                "kp": 100.0,
                "wp": 1.0,
                "rp_min": RP_MIN,
                "deadband": np.zeros(5),
            },
            gamma=gamma,
        )
    raise ValueError(f"Unknown law key {law_key!r}")


def state_for_law(kep: np.ndarray, state_type: str) -> jnp.ndarray:
    """Convert dimensional Keplerian elements to a law's dimensional state."""
    kep_array = jnp.asarray(kep, dtype=float)
    if state_type == "cartesian":
        return keplerian_to_cartesian(kep_array, MU_EARTH)
    if state_type == "kep":
        return kep_array
    if state_type == "mee":
        return keplerian_to_mee(kep_array)
    raise ValueError(f"Unknown state_type {state_type!r}")


def target_mee_dim(kep_target: np.ndarray) -> np.ndarray:
    """Return dimensional MEE target elements as a float NumPy vector."""
    return np.asarray(keplerian_to_mee(jnp.asarray(kep_target)), dtype=float)


def run_continuous_case(
    law_key: str,
    case: CaseSpec,
    *,
    max_time_s: float,
    max_accel: float,
    conv_tol: float,
    j2: bool,
) -> ContinuousResult:
    """Run one continuous guidance case."""
    guidance = build_continuous_law(law_key)
    state_type = guidance.state_type
    initial = state_for_law(case.kep_chaser, state_type)
    target = state_for_law(case.kep_target, state_type)
    return propagate_continuous_guidance(
        guidance,
        initial,
        target,
        conv_tol=conv_tol,
        max_accel=max_accel,
        max_time=max_time_s,
        j2_enabled=j2,
        propagate_target=j2,
    )


def _canonical_mee_to_si(states: Any) -> np.ndarray:
    """Scale canonical MEE semi-major axes from LU to metres."""
    arr = np.array(states, dtype=float, copy=True)
    if arr.ndim >= 1:
        arr[..., 0] *= float(LU)
    return arr


def j2_diagnostic_trajectories(
    diagnostics: Any, case_name: str = ""
) -> tuple[Trajectory, Trajectory]:
    """Build piecewise MEE visual histories from J2 impulse diagnostics."""
    impulse_times = np.asarray(diagnostics.impulse_times, dtype=float)
    ch_init = _canonical_mee_to_si(diagnostics.chaser_mee_initial)
    ch_pre = np.atleast_2d(
        _canonical_mee_to_si(diagnostics.chaser_mee_pre_impulse)
    )
    ch_post = np.atleast_2d(
        _canonical_mee_to_si(diagnostics.chaser_mee_post_impulse)
    )
    ch_times = [0.0]
    ch_states = [ch_init]
    for k in range(impulse_times.size):
        ch_times.extend([float(impulse_times[k]), float(impulse_times[k])])
        ch_states.extend([ch_pre[k], ch_post[k]])
    metadata = {
        "case": case_name,
        "trajectory_source": "j2_diagnostics_impulse_states",
        "note": (
            "Piecewise impulse-epoch states from J2 diagnostics "
            "(not dense J2 integration)."
        ),
        "j2_enabled": bool(getattr(diagnostics, "j2_enabled", True)),
    }
    trajectory = Trajectory(
        times=np.asarray(ch_times, dtype=float),
        states=np.asarray(ch_states, dtype=float),
        state_type="mee",
        metadata=metadata,
    )
    tg_init = _canonical_mee_to_si(diagnostics.target_mee_initial)
    tg_imp = np.atleast_2d(
        _canonical_mee_to_si(diagnostics.target_mee_at_impulse)
    )
    tg_times = np.concatenate([[0.0], impulse_times])
    tg_states = np.vstack(
        [tg_init[None, :], tg_imp[: impulse_times.size]]
    )
    target_trajectory = Trajectory(
        times=tg_times,
        states=tg_states,
        state_type="mee",
        metadata=metadata,
    )
    return trajectory, target_trajectory


def run_discrete_case(
    law_key: str,
    case: CaseSpec,
    *,
    conv_tol: float,
    j2: bool,
    max_steps: int = DISCRETE_MAX_STEPS,
) -> tuple[DiscreteResult, np.ndarray, str]:
    """Run one impulsive guidance case and build a DiscreteResult."""
    guidance = build_discrete_law(law_key)
    state_type = guidance.state_type
    initial = state_for_law(case.kep_chaser, state_type)
    target = state_for_law(case.kep_target, state_type)
    propagation_status = "ok"
    diagnostics = None
    if j2:
        sequence, clf_values, diagnostics = propagate_discrete_guidance_j2(
            guidance,
            initial,
            target,
            conv_tol=conv_tol,
            max_steps=max_steps,
            j2_enabled=True,
            propagate_target=True,
        )
        propagation_status = diagnostics.propagation_status
    else:
        sequence, clf_values = propagate_discrete_guidance(
            guidance,
            initial,
            target,
            conv_tol=conv_tol,
            max_steps=max_steps,
        )

    clf_np = np.asarray(clf_values, dtype=float)
    if propagation_status == "ok":
        converged = bool(clf_np[-1] <= conv_tol)
        status = "converged" if converged else "max_steps"
    else:
        converged = False
        status = propagation_status
    if diagnostics is not None:
        trajectory, target_trajectory = j2_diagnostic_trajectories(
            diagnostics, case.name
        )
    else:
        trajectory = sequence.to_trajectory(n_samples=500)
        target_rows = np.tile(
            target_mee_dim(case.kep_target), (len(trajectory.times), 1)
        )
        target_trajectory = Trajectory(
            times=trajectory.times,
            states=target_rows,
            state_type="mee",
            metadata={
                "case": case.name,
                "target_kep": case.kep_target,
                "trajectory_source": "two_body_sequence_interpolation",
            },
        )
    impulse_times = np.asarray(sequence.impulse_times, dtype=float)
    clf_times = np.concatenate([[0.0], impulse_times])[: len(clf_np)]
    count = len(sequence)
    total_dv = float(sequence.total_dv) if count else 0.0
    total_tof = float(sequence.total_tof) if count else 0.0
    trajectory_source = (
        "j2_diagnostics_impulse_states"
        if diagnostics is not None
        else "two_body_sequence_interpolation"
    )
    result = DiscreteResult(
        sequence=sequence,
        trajectory=trajectory,
        target_trajectory=target_trajectory,
        clf_values=clf_np,
        extras={
            "converged": converged,
            "status": status,
            "conv_tol": conv_tol,
            "clf_times": clf_times,
            "propagation_status": propagation_status,
            "total_dv": total_dv,
            "total_tof": total_tof,
        },
        metadata={
            "case": case.name,
            "law_key": law_key,
            "conv_tol": conv_tol,
            "j2": j2,
            "trajectory_source": trajectory_source,
        },
    )
    return result, clf_np, propagation_status


def continuous_summary(result: ContinuousResult) -> dict[str, Any]:
    """Extract standard comparison metrics from a ContinuousResult."""
    tof_s = float(result.total_tof)
    thrust_s = float(result.thrust_duration)
    return {
        "converged": bool(result.converged),
        "status": result.status,
        "tof_s": tof_s,
        "tof_h": tof_s / 3600.0,
        "total_dv_ms": float(result.total_dv),
        "thrust_duration_s": thrust_s,
        "thrust_duration_h": thrust_s / 3600.0,
        "n_steps": int(result.n_steps),
        "n_accepted_steps": int(result.n_accepted_steps),
        "n_rejected_steps": int(result.n_rejected_steps),
        "final_clf": float(result.final_clf),
        "initial_clf": float(result.initial_clf),
    }


def discrete_summary(
    sequence: Any,
    clf_values: Any,
    *,
    conv_tol: float,
    propagation_status: str = "ok",
) -> dict[str, Any]:
    """Extract standard comparison metrics from an impulse sequence."""
    clf_np = np.asarray(clf_values, dtype=float).reshape(-1)
    if clf_np.size == 0:
        raise ValueError("clf_values must be non-empty.")
    count = len(sequence)
    total_dv = float(sequence.total_dv) if count else 0.0
    total_tof = float(sequence.total_tof) if count else 0.0
    if propagation_status == "ok":
        converged = bool(clf_np[-1] <= conv_tol)
        status = "converged" if converged else "max_steps"
    else:
        converged = False
        status = propagation_status
    return {
        "converged": converged,
        "status": status,
        "tof_s": total_tof,
        "tof_h": total_tof / 3600.0,
        "total_dv_ms": total_dv,
        "n_impulses": int(count),
        "final_clf": float(clf_np[-1]),
        "initial_clf": float(clf_np[0]),
        "propagation_status": propagation_status,
    }


def discrete_metrics_from_result(result: DiscreteResult) -> dict[str, Any]:
    """Extract comparison metrics from a DiscreteResult."""
    conv_tol = float(
        result.extras.get("conv_tol", result.metadata.get("conv_tol", 1e-6))
    )
    return discrete_summary(
        result.sequence,
        result.clf_values,
        conv_tol=conv_tol,
        propagation_status=str(result.extras.get("propagation_status", "ok")),
    )


def compute_dv_ratio(
    continuous: dict[str, Any] | None, discrete: dict[str, Any] | None
) -> float | None:
    """Return continuous/impulsive delta-v ratio when both converged."""
    if continuous is None or discrete is None:
        return None
    if not (continuous.get("converged") and discrete.get("converged")):
        return None
    dv_c = float(continuous["total_dv_ms"])
    dv_d = float(discrete["total_dv_ms"])
    if not (np.isfinite(dv_c) and np.isfinite(dv_d)) or dv_d <= 0.0:
        return None
    return dv_c / dv_d


def build_comparison_row(
    case_name: str,
    law_key: str,
    continuous: dict[str, Any] | None,
    discrete: dict[str, Any] | None,
    *,
    j2: bool,
    max_accel: float,
    conv_tol: float,
    max_time_s: float,
    continuous_wall_s: float | None = None,
    discrete_wall_s: float | None = None,
) -> dict[str, Any]:
    """Assemble one CSV/summary row from continuous and discrete metrics."""
    continuous_law, discrete_law = LAW_PAIRS[law_key]
    row: dict[str, Any] = {
        "case": case_name,
        "law_key": law_key,
        "law_pair": f"{continuous_law}/{discrete_law}",
        "j2": bool(j2),
        "max_accel_ms2": float(max_accel),
        "conv_tol": float(conv_tol),
        "max_time_s": float(max_time_s),
        "continuous_wall_s": continuous_wall_s,
        "discrete_wall_s": discrete_wall_s,
        "dv_ratio_continuous_to_discrete": compute_dv_ratio(
            continuous, discrete
        ),
    }
    continuous_fields = {
        "continuous_converged": "converged",
        "continuous_status": "status",
        "continuous_tof_s": "tof_s",
        "continuous_tof_h": "tof_h",
        "continuous_total_dv_ms": "total_dv_ms",
        "continuous_thrust_duration_s": "thrust_duration_s",
        "continuous_thrust_duration_h": "thrust_duration_h",
        "continuous_n_steps": "n_steps",
        "continuous_n_accepted_steps": "n_accepted_steps",
        "continuous_n_rejected_steps": "n_rejected_steps",
        "continuous_final_clf": "final_clf",
        "continuous_initial_clf": "initial_clf",
    }
    for output_key, source_key in continuous_fields.items():
        row[output_key] = (
            None if continuous is None else continuous.get(source_key)
        )
    discrete_fields = {
        "discrete_converged": "converged",
        "discrete_status": "status",
        "discrete_tof_s": "tof_s",
        "discrete_tof_h": "tof_h",
        "discrete_total_dv_ms": "total_dv_ms",
        "discrete_n_impulses": "n_impulses",
        "discrete_final_clf": "final_clf",
        "discrete_initial_clf": "initial_clf",
        "discrete_propagation_status": "propagation_status",
    }
    for output_key, source_key in discrete_fields.items():
        row[output_key] = None if discrete is None else discrete.get(source_key)
    return row


def format_summary(rows: list[dict[str, Any]]) -> str:
    """Return a concise human-readable summary table of comparison rows."""
    lines: list[str] = []
    for row in rows:
        pair = row["law_pair"]
        prefix = f"[{row['case']}] {pair}"
        if row.get("discrete_status") is None:
            discrete_text = "discrete skipped"
        else:
            discrete_text = (
                f"discrete {row['discrete_status']} "
                f"ToF={float(row['discrete_tof_h']):.2f} h, "
                f"dv={float(row['discrete_total_dv_ms']):.1f} m/s, "
                f"impulses={int(row['discrete_n_impulses'])}, "
                f"CLF={float(row['discrete_final_clf']):.3e}"
            )
        continuous_text = (
            f"continuous {row['continuous_status']} "
            f"ToF={float(row['continuous_tof_h']):.2f} h, "
            f"dv={float(row['continuous_total_dv_ms']):.1f} m/s, "
            f"steps={int(row['continuous_n_steps'])}, "
            f"thrust={float(row['continuous_thrust_duration_h']):.2f} h, "
            f"CLF={float(row['continuous_final_clf']):.3e}"
        )
        ratio = row.get("dv_ratio_continuous_to_discrete")
        ratio_text = "ratio n/a" if ratio is None else f"dv ratio={ratio:.3f}"
        lines.append(f"{prefix}: {discrete_text}; {continuous_text}; {ratio_text}")
    return "\n".join(lines)


def _csv_value(value: Any) -> str:
    """Format a value for CSV output."""
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    if isinstance(value, (float, np.floating)):
        return repr(float(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return str(value)


def write_metrics_csv(rows: list[dict[str, Any]], path: Path) -> None:
    """Write comparison rows to a CSV file with stable column order."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {key: _csv_value(row.get(key)) for key in CSV_COLUMNS}
            )


def _clf_times_for_discrete(result: DiscreteResult) -> np.ndarray:
    """Return CLF sample epochs (seconds) matching the CLF history length."""
    times = result.extras.get("clf_times")
    if times is not None:
        return np.asarray(times, dtype=float)
    return np.concatenate(
        [[0.0], np.asarray(result.sequence.impulse_times, dtype=float)]
    )[: len(result.clf_values)]


def save_pair_plots(
    case_name: str,
    law_key: str,
    continuous_result: ContinuousResult,
    discrete_result: DiscreteResult | None,
    output_dir: Path,
    *,
    conv_tol: float,
) -> list[Path]:
    """Save the standard comparison PDF plots for one case/law pair."""
    apply_style()
    continuous_law, discrete_law = LAW_PAIRS[law_key]
    j2_enabled = bool(continuous_result.metadata.get("j2_enabled", False))
    pair_title = (
        f"{case_name}: {continuous_law}/{discrete_law}"
        + (" (J2)" if j2_enabled else "")
    )
    stem = f"{case_name}_{law_key}"
    paths: list[Path] = []

    trajectory_path = output_dir / f"trajectory_{stem}.pdf"
    if discrete_result is None:
        plot_trajectory_3d(
            continuous_result.trajectory,
            target=continuous_result.target_trajectory,
            title=pair_title,
            save_path=trajectory_path,
        )
    else:
        fig = plt.figure(figsize=FIG_LARGE)
        ax_continuous = fig.add_subplot(
            1, 2, 1, projection="3d", computed_zorder=False
        )
        ax_discrete = fig.add_subplot(
            1, 2, 2, projection="3d", computed_zorder=False
        )
        plot_trajectory_3d(
            continuous_result.trajectory,
            target=continuous_result.target_trajectory,
            title="Continuous" + (" (J2)" if j2_enabled else ""),
            ax=ax_continuous,
        )
        plot_trajectory_3d(
            discrete_result.trajectory,
            target=discrete_result.target_trajectory,
            impulses=discrete_result.sequence,
            title=(
                "Impulsive (J2 diagnostic states)"
                if j2_enabled
                else "Impulsive"
            ),
            ax=ax_discrete,
        )
        fig.suptitle(pair_title)
        finish_figure(fig, save_path=trajectory_path)
    paths.append(trajectory_path)

    elements_path = output_dir / f"elements_{stem}.pdf"
    plot_elements(
        continuous_result.trajectory,
        state_type="mee",
        target=continuous_result.target_trajectory,
        title=pair_title,
        save_path=elements_path,
    )
    paths.append(elements_path)

    clf_path = output_dir / f"clf_{stem}.pdf"
    fig, ax = plt.subplots(1, 1, figsize=FIG_SMALL)
    plot_clf(
        continuous_result.clf_values,
        times=continuous_result.trajectory.times,
        conv_tol=conv_tol,
        ax=ax,
        title=pair_title,
    )
    if discrete_result is not None:
        discrete_times = _clf_times_for_discrete(discrete_result)
        ax.semilogy(
            discrete_times / 3600.0,
            np.maximum(discrete_result.clf_values, 1e-12),
            color="tab:red",
            linestyle="--",
            marker="s",
            markersize=3,
            label="Impulsive",
        )
        ax.legend(fontsize=8)
    finish_figure(fig, save_path=clf_path)
    paths.append(clf_path)

    control_path = output_dir / f"control_{stem}.pdf"
    plot_control_history(
        continuous_result.trajectory,
        title=f"{pair_title} Control",
        save_path=control_path,
    )
    paths.append(control_path)

    if discrete_result is not None:
        impulse_path = output_dir / f"impulses_{stem}.pdf"
        plot_impulse_stem(
            discrete_result.sequence,
            title=f"{pair_title} Impulses",
            save_path=impulse_path,
        )
        paths.append(impulse_path)
    return paths


def parse_laws(value: str | None) -> list[str]:
    """Parse a comma-separated law selection into canonical law keys."""
    if value is None or value.strip() == "" or value.strip().lower() == "all":
        return list(LAW_KEYS)
    aliases = {
        "ccm": "ccm",
        "iccm": "ccm",
        "ccm/iccm": "ccm",
        "ilgen": "ilgen",
        "impilgen": "ilgen",
        "ilgen/impilgen": "ilgen",
        "qlaw": "qlaw",
        "iqlaw": "qlaw",
        "qlaw/iqlaw": "qlaw",
    }
    selected: list[str] = []
    for token in value.split(","):
        key = aliases.get(token.strip().lower())
        if key is None:
            raise ValueError(
                f"Unknown law {token.strip()!r}; expected one of "
                f"{', '.join(LAW_KEYS)} or 'all'."
            )
        if key not in selected:
            selected.append(key)
    if not selected:
        raise ValueError("No laws selected.")
    return selected


def parse_cases(value: str | None) -> list[str]:
    """Parse a comma-separated case selection into canonical case names."""
    if value is None or value.strip() == "" or value.strip().lower() == "all":
        return list(CASE_KEYS)
    selected: list[str] = []
    for token in value.split(","):
        key = token.strip().lower()
        if key not in CASE_SPECS:
            raise ValueError(
                f"Unknown case {token.strip()!r}; expected one of "
                f"{', '.join(CASE_KEYS)} or 'all'."
            )
        if key not in selected:
            selected.append(key)
    if not selected:
        raise ValueError("No cases selected.")
    return selected


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Compare continuous and impulsive Lyapunov feedback guidance "
            "on paper, LEO raise, and eccentric GTO-like cases."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for CSV and PDF outputs. Default: outputs/.",
    )
    parser.add_argument(
        "--max-accel",
        type=float,
        default=DEFAULT_MAX_ACCEL,
        help=(
            "Constant thrust acceleration in m/s^2 for continuous runs. "
            f"Default: 3/700 = {DEFAULT_MAX_ACCEL:.6g}."
        ),
    )
    parser.add_argument(
        "--conv-tol",
        type=float,
        default=DEFAULT_CONV_TOL,
        help="CLF convergence tolerance. Default: 1e-6.",
    )
    parser.add_argument(
        "--max-time",
        type=float,
        default=None,
        help=(
            "Continuous simulation horizon in hours, overriding case "
            "defaults (and --quick horizon)."
        ),
    )
    parser.add_argument(
        "--j2",
        action="store_true",
        help=(
            "Enable J2 and passive target propagation in continuous and "
            "discrete simulations."
        ),
    )
    parser.add_argument(
        "--no-discrete",
        action="store_true",
        help="Skip impulsive simulations and only run continuous laws.",
    )
    parser.add_argument(
        "--laws",
        type=str,
        default=None,
        help=(
            "Comma-separated law pairs to run: ccm, ilgen, qlaw, or all "
            "(default: all; --quick defaults to ccm unless overridden)."
        ),
    )
    parser.add_argument(
        "--cases",
        type=str,
        default=None,
        help=(
            "Comma-separated cases: paper, leo_raise, gto_eccentric, or all "
            "(default: all; --quick defaults to paper unless overridden)."
        ),
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help=(
            "Quick smoke mode: paper case, one law pair (ccm unless --laws), "
            f"and a {QUICK_MAX_TIME_H:g} h continuous horizon unless --max-time."
        ),
    )
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and validate command-line arguments."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.max_accel < 0.0:
        parser.error("--max-accel must be >= 0")
    if args.conv_tol <= 0.0:
        parser.error("--conv-tol must be > 0")
    if args.max_time is not None and args.max_time <= 0.0:
        parser.error("--max-time must be > 0")
    try:
        parse_laws(args.laws)
        parse_cases(args.cases)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main(argv: list[str] | None = None) -> int:
    """Run the comparison, write CSV/PDF outputs, and print a summary."""
    args = parse_args(argv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.laws is not None:
        law_keys = parse_laws(args.laws)
    elif args.quick:
        law_keys = ["ccm"]
    else:
        law_keys = parse_laws(None)

    if args.cases is not None:
        case_keys = parse_cases(args.cases)
    elif args.quick:
        case_keys = ["paper"]
    else:
        case_keys = parse_cases(None)

    rows: list[dict[str, Any]] = []
    for case_key in case_keys:
        case = CASE_SPECS[case_key]
        for law_key in law_keys:
            if args.max_time is not None:
                max_time_h = float(args.max_time)
            elif args.quick:
                max_time_h = QUICK_MAX_TIME_H
            else:
                max_time_h = case.default_max_time_h
            max_time_s = max_time_h * 3600.0

            start = time.perf_counter()
            continuous_result = run_continuous_case(
                law_key,
                case,
                max_time_s=max_time_s,
                max_accel=args.max_accel,
                conv_tol=args.conv_tol,
                j2=args.j2,
            )
            continuous_wall_s = time.perf_counter() - start

            discrete_result: DiscreteResult | None = None
            discrete_wall_s: float | None = None
            discrete_metrics: dict[str, Any] | None = None
            if not args.no_discrete:
                start = time.perf_counter()
                discrete_result, _, _ = run_discrete_case(
                    law_key,
                    case,
                    conv_tol=args.conv_tol,
                    j2=args.j2,
                )
                discrete_wall_s = time.perf_counter() - start
                discrete_metrics = discrete_metrics_from_result(discrete_result)

            continuous_metrics = continuous_summary(continuous_result)
            row = build_comparison_row(
                case_key,
                law_key,
                continuous_metrics,
                discrete_metrics,
                j2=args.j2,
                max_accel=args.max_accel,
                conv_tol=args.conv_tol,
                max_time_s=max_time_s,
                continuous_wall_s=continuous_wall_s,
                discrete_wall_s=discrete_wall_s,
            )
            rows.append(row)

            pdf_paths = save_pair_plots(
                case_key,
                law_key,
                continuous_result,
                discrete_result,
                output_dir,
                conv_tol=args.conv_tol,
            )
            print(
                f"Done {case_key}/{law_key}: "
                f"continuous {continuous_result.status} "
                f"({continuous_result.total_tof / 3600.0:.2f} h), "
                f"discrete "
                + (
                    "skipped"
                    if discrete_result is None
                    else f"{discrete_result.extras.get('status')} "
                    f"({float(discrete_result.extras.get('total_tof', 0.0)) / 3600.0:.2f} h)"
                )
                + f"; wrote {len(pdf_paths)} PDFs"
            )

    csv_path = output_dir / "comparison_metrics.csv"
    write_metrics_csv(rows, csv_path)
    print(format_summary(rows))
    print(f"Wrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
