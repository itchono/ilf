"""J2-enabled discrete guidance demonstration on the paper test case.

Runs IQLaw (or ICCM) on the paper test case from ``scripts/iqlaw.py`` twice:
once with J2 disabled (pure two-body adaptive propagation between impulses)
and once with J2 enabled. The target is held fixed by default (static-target
orbit transfer); pass ``--moving-target`` to propagate the target passively
under two-body + J2 alongside the chaser.

The script prints per-case and comparison metrics (impulse count, total
delta-v, time of flight, final CLF, convergence, propagation status, solver
statistics, and relative MEE element errors) and saves a headless PDF with
four standard plots: 2x3 orbital elements, CLF decay, impulse magnitudes,
and the 3D trajectory.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from ilf.converters import (
    keplerian_to_cartesian,
    keplerian_to_mee,
)
from ilf.guidance import ICCM, IQLaw
from ilf.guidance.framework import DiscreteGuidance
from ilf.nondim import MU_EARTH
from ilf.plotting import (
    FIG_SMALL,
    apply_style,
    plot_clf,
    plot_elements,
    plot_impulse_stem,
    plot_trajectory_3d,
)
from ilf.sim import propagate_discrete_guidance_j2

KEP0_CHASER = np.array([7164040.5518, 0.0019, 1.5079, 2.8765, 0.8909, 5.3923])
KEP0_TARGET = np.array([6989199.3166, 0.0030, 1.5081, 2.6417, 2.1655, 1.8687])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Run IQLaw/ICCM discrete guidance with two-body+J2 adaptive "
            "propagation on the paper test case and compare J2 on vs off."
        )
    )
    parser.add_argument(
        "--law",
        choices=("iqlaw", "iccm"),
        default="iqlaw",
        help="Discrete guidance law to run. Default: iqlaw.",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=100.0,
        help="Discrete guidance LM parameter gamma. Default: 100.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=50,
        help="Maximum number of impulses. Default: 50.",
    )
    parser.add_argument(
        "--conv-tol",
        type=float,
        default=1e-6,
        help="CLF convergence tolerance. Default: 1e-6.",
    )
    parser.add_argument(
        "--j2-rtol",
        type=float,
        default=1e-8,
        help="Relative tolerance of the adaptive J2 propagator. Default: 1e-8.",
    )
    parser.add_argument(
        "--j2-atol",
        type=float,
        default=1e-8,
        help="Absolute tolerance of the adaptive J2 propagator. Default: 1e-8.",
    )
    parser.add_argument(
        "--j2-max-steps",
        type=int,
        default=4096,
        help="Maximum solver steps per J2 propagation. Default: 4096.",
    )
    parser.add_argument(
        "--j2-solver",
        choices=("Tsit5", "Dopri5", "Dopri8", "Bosh3"),
        default="Tsit5",
        help="Diffrax solver for J2 propagation. Default: Tsit5.",
    )
    parser.add_argument(
        "--moving-target",
        action="store_true",
        help=(
            "Propagate the target passively under two-body + J2 alongside "
            "the chaser. Default: hold the target fixed."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("j2_results.pdf"),
        help="Output PDF figure path. Default: j2_results.pdf.",
    )
    args = parser.parse_args(argv)
    if args.max_steps < 1:
        parser.error("--max-steps must be >= 1")
    if args.j2_max_steps < 1:
        parser.error("--j2-max-steps must be >= 1")
    if args.j2_rtol <= 0.0 or args.j2_atol <= 0.0:
        parser.error("--j2-rtol and --j2-atol must be > 0")
    return args


def build_guidance(
    args: argparse.Namespace,
) -> tuple[DiscreteGuidance, np.ndarray, np.ndarray]:
    """Build the guidance law and dimensional initial/target states."""
    if args.law == "iqlaw":
        guidance = IQLaw(
            params={
                "woe": np.ones(5),
                "kp": 100,
                "wp": 1.0,
                "rp_min": 6878e3,
                "deadband": np.zeros(5),
            },
            gamma=args.gamma,
        )
        state0 = keplerian_to_mee(KEP0_CHASER)
        target0 = keplerian_to_mee(KEP0_TARGET)
    else:
        guidance = ICCM(
            params={
                "k": 10,
                "kp": 100,
                "wp": 1.0,
                "rp_min": 6878e3,
            },
            gamma=args.gamma,
        )
        state0 = keplerian_to_cartesian(KEP0_CHASER, MU_EARTH)
        target0 = keplerian_to_cartesian(KEP0_TARGET, MU_EARTH)
    return guidance, np.asarray(state0), np.asarray(target0)


def run_case(
    guidance: DiscreteGuidance,
    state0: np.ndarray,
    target0: np.ndarray,
    *,
    j2_enabled: bool,
    conv_tol: float,
    max_steps: int,
    j2_rtol: float,
    j2_atol: float,
    j2_max_steps: int,
    j2_solver: str,
    propagate_target: bool,
) -> dict:
    """Run one J2 on/off case and compute summary metrics."""
    result = propagate_discrete_guidance_j2(
        guidance,
        state0,
        target0,
        conv_tol=conv_tol,
        max_steps=max_steps,
        j2_enabled=j2_enabled,
        j2_rtol=j2_rtol,
        j2_atol=j2_atol,
        j2_max_steps=j2_max_steps,
        j2_solver=j2_solver,
        propagate_target=propagate_target,
    )
    sequence = result.sequence
    extras = result.extras
    clf_values = np.asarray(result.clf_values, dtype=float)
    impulse_times = np.asarray(sequence.impulse_times, dtype=float)
    impulse_dvs = np.asarray(sequence.impulse_dvs, dtype=float)
    total_dv = float(np.sum(impulse_dvs)) if len(sequence) else 0.0
    tof_h = float(result.trajectory.total_tof) / 3600.0

    ch_init = np.asarray(extras["chaser_mee_initial"], dtype=float)
    tg_init = np.asarray(extras["target_mee_initial"], dtype=float)
    ch_final = np.asarray(extras["chaser_mee_final"], dtype=float)
    tg_final = np.asarray(extras["target_mee_final"], dtype=float)
    rel_err_init = (ch_init[:5] - tg_init[:5]) / np.array(
        [tg_init[0], 1.0, 1.0, 1.0, 1.0]
    )
    rel_err = (ch_final[:5] - tg_final[:5]) / np.array(
        [tg_final[0], 1.0, 1.0, 1.0, 1.0]
    )

    return {
        "j2_enabled": bool(extras["j2_enabled"]),
        "propagate_target": bool(extras["propagate_target"]),
        "result": result,
        "sequence": sequence,
        "clf_values": clf_values,
        "impulse_times_h": impulse_times / 3600.0,
        "impulse_dvs": impulse_dvs,
        "total_dv": total_dv,
        "tof_h": tof_h,
        "n_impulses": len(sequence),
        "final_clf": float(extras["final_clf"]),
        "converged": bool(extras["converged"]),
        "propagation_status": str(extras["propagation_status"]),
        "n_propagations": int(extras["n_propagations"]),
        "total_solver_steps": int(extras["total_solver_steps"]),
        "max_solver_steps": int(extras["max_solver_steps"]),
        "total_rejected_steps": int(extras["total_rejected_steps"]),
        "j2_solver": str(extras["j2_solver"]),
        "j2_rtol": float(extras["j2_rtol"]),
        "j2_atol": float(extras["j2_atol"]),
        "j2_max_steps": int(extras["j2_max_steps"]),
        "initial_rel_err_norm": float(np.linalg.norm(rel_err_init)),
        "rel_err": rel_err,
        "rel_err_norm": float(np.linalg.norm(rel_err)),
        "max_rel_sma_error": float(abs(rel_err[0])),
        "max_abs_elem_error": float(np.max(np.abs(rel_err[1:]))),
    }


def _clf_times_s(case: dict) -> np.ndarray:
    """Return CLF sample epochs in seconds matching ``clf_values``."""
    clf_values = np.asarray(case["clf_values"], dtype=float)
    impulse_times = np.asarray(case["sequence"].impulse_times, dtype=float)
    return np.concatenate([[0.0], impulse_times])[: clf_values.size]


def plot_results(
    results: dict[str, dict],
    output: Path,
    *,
    law: str,
    conv_tol: float,
) -> None:
    """Save the standard J2 comparison plots to a headless PDF."""
    apply_style()
    on = results["on"]
    off = results["off"]
    on_result = on["result"]
    target_note = "moving target" if on["propagate_target"] else "fixed target"
    title = f"{law.upper()} with two-body+J2 adaptive propagation ({target_note})"
    output.parent.mkdir(parents=True, exist_ok=True)

    with PdfPages(output) as pdf:
        fig_elem = plot_elements(
            on_result.trajectory,
            state_type="mee",
            target=on_result.target_trajectory,
            title=f"{title}: orbital elements",
        )
        pdf.savefig(fig_elem, bbox_inches="tight")
        plt.close(fig_elem)

        fig_clf, ax_clf = plt.subplots(1, 1, figsize=FIG_SMALL)
        plot_clf(
            on["clf_values"],
            times=_clf_times_s(on),
            conv_tol=conv_tol,
            ax=ax_clf,
            title=f"{title}: CLF",
        )
        if ax_clf.lines:
            ax_clf.lines[0].set_label("J2 on")
        ax_clf.semilogy(
            _clf_times_s(off) / 3600.0,
            np.maximum(off["clf_values"], 1e-12),
            color="gray",
            linestyle="--",
            marker="x",
            markersize=3,
            linewidth=1.0,
            label="J2 off",
        )
        ax_clf.legend(fontsize=7)
        pdf.savefig(fig_clf, bbox_inches="tight")
        plt.close(fig_clf)

        fig_dv, ax_dv = plt.subplots(1, 1, figsize=FIG_SMALL)
        plot_impulse_stem(
            on["sequence"], ax=ax_dv, title=f"{title}: impulses"
        )
        if ax_dv.lines:
            ax_dv.lines[0].set_label("J2 on")
        if len(off["impulse_times_h"]):
            ax_dv.vlines(
                off["impulse_times_h"],
                0.0,
                off["impulse_dvs"],
                color="gray",
                linestyle="--",
                alpha=0.6,
            )
            ax_dv.plot(
                off["impulse_times_h"],
                off["impulse_dvs"],
                linestyle="none",
                marker="x",
                color="gray",
                markersize=4,
                label="J2 off",
            )
        ax_dv.legend(fontsize=7)
        pdf.savefig(fig_dv, bbox_inches="tight")
        plt.close(fig_dv)

        impulses = on_result.extras.get("chaser_cart_post_impulse")
        if impulses is not None and np.asarray(impulses).shape[0] == 0:
            impulses = None
        fig_traj = plot_trajectory_3d(
            on_result.trajectory,
            target=on_result.target_trajectory,
            impulses=impulses,
            title=f"{title}: 3D trajectory",
        )
        pdf.savefig(fig_traj, bbox_inches="tight")
        plt.close(fig_traj)


def print_summary(results: dict[str, dict], law: str, output: Path) -> None:
    """Print per-case and J2 on/off comparison summary."""
    print(f"=== {law.upper()} J2 discrete simulation (paper test case) ===")
    on_target = bool(results["on"]["propagate_target"])
    target_mode = "moving (--moving-target)" if on_target else "fixed (default)"
    print(f"target_mode={target_mode}")
    for key in ("off", "on"):
        case = results[key]
        label = "J2 on " if case["j2_enabled"] else "J2 off"
        print(
            f"[{label}] impulses={case['n_impulses']} "
            f"total_dv={case['total_dv']:.2f} m/s "
            f"tof={case['tof_h']:.3f} h "
            f"final_clf={case['final_clf']:.3e} "
            f"converged={case['converged']} "
            f"propagation_status={case['propagation_status']} "
            f"propagate_target={case['propagate_target']}"
        )
        print(
            "  propagation stats: "
            f"n_propagations={case['n_propagations']} "
            f"solver_steps={case['total_solver_steps']} "
            f"(max_per_prop={case['max_solver_steps']}, "
            f"rejected={case['total_rejected_steps']}); "
            f"solver={case['j2_solver']}, rtol={case['j2_rtol']:g}, "
            f"atol={case['j2_atol']:g}, j2_max_steps={case['j2_max_steps']}"
        )
        print(
            "  MEE error norm: "
            f"{case['initial_rel_err_norm']:.3e} -> {case['rel_err_norm']:.3e} "
            f"(|da|/a_t={case['max_rel_sma_error']:.3e}, "
            f"max|df,dg,dh,dk|={case['max_abs_elem_error']:.3e})"
        )
        if case["n_impulses"]:
            for k in range(case["n_impulses"]):
                print(
                    f"  impulse {k + 1}: t={case['impulse_times_h'][k]:.4f} h "
                    f"dv={case['impulse_dvs'][k]:.2f} m/s "
                    f"clf_after={case['clf_values'][k + 1]:.3e}"
                )

    on = results["on"]
    off = results["off"]
    dv_delta = on["total_dv"] - off["total_dv"]
    dv_pct = 100.0 * dv_delta / off["total_dv"] if off["total_dv"] else 0.0
    tof_delta = on["tof_h"] - off["tof_h"]
    print("--- J2 on vs off ---")
    print(
        f"  delta total_dv: {dv_delta:+.2f} m/s ({dv_pct:+.2f}%); "
        f"delta tof: {tof_delta:+.4f} h; "
        f"impulses: {off['n_impulses']} (off) vs {on['n_impulses']} (on)"
    )
    print(
        f"  final CLF: {off['final_clf']:.3e} (off) vs {on['final_clf']:.3e} (on); "
        f"propagation_status: {off['propagation_status']} (off) vs "
        f"{on['propagation_status']} (on)"
    )
    print(f"Figure saved to {output} ({output.stat().st_size} bytes)")


def main(argv: list[str] | None = None) -> None:
    """Entry point."""
    args = parse_args(argv)
    guidance, state0, target0 = build_guidance(args)
    results = {}
    for key, j2_enabled in (("off", False), ("on", True)):
        results[key] = run_case(
            guidance,
            state0,
            target0,
            j2_enabled=j2_enabled,
            conv_tol=args.conv_tol,
            max_steps=args.max_steps,
            j2_rtol=args.j2_rtol,
            j2_atol=args.j2_atol,
            j2_max_steps=args.j2_max_steps,
            j2_solver=args.j2_solver,
            propagate_target=args.moving_target,
        )
    plot_results(results, args.output, law=args.law, conv_tol=args.conv_tol)
    print_summary(results, args.law, args.output)


if __name__ == "__main__":
    main()
