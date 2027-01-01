"""Command-line interface for two-body IQLaw rendezvous simulations.

Runs the paper test case in one of three modes:

- ``hybrid``: Naasz target-SMA phasing is active during IQLaw orbit matching,
  followed by a two-impulse multi-revolution Lambert terminal rendezvous.
- ``traditional``: no phasing during IQLaw orbit matching, followed by the
  same Lambert terminal rendezvous.
- ``direct``: Naasz phasing active throughout; no Lambert terminal maneuver.

The Lambert terminal is a multi-rev Lambert transfer over ``--n-rev`` target
revolutions. The first Lambert impulse is combined with the last IQLaw impulse
at the same epoch (legacy ``fbqlaw`` convention) and the velocity-matching
impulse is appended after the transfer time of flight.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
from matplotlib import pyplot as plt

from ilf.guidance.phasing import wrap_to_pi
from ilf.nondim import MU_EARTH
from ilf.orbit import propagate_lagrange_dim
from ilf.plotting import (
    FIG_LARGE,
    apply_style,
    finish_figure,
    plot_elements,
    plot_impulse_stem,
    plot_trajectory_3d,
)
from ilf.rendezvous import (
    RendezvousConfig,
    RendezvousResult,
    run_rendezvous,
)
from ilf.trajectory import Trajectory

MODE_TITLES = {
    "hybrid": "Hybrid: RIQ-Law + Lambert Terminal",
    "traditional": "Traditional: IQ-Law + Lambert Terminal",
    "direct": "Direct: RIQ-Law Phasing",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Run rendezvous-enabled impulsive Q-law simulations on the paper "
            "test case and save a LaTeX table and PDF plots."
        )
    )
    parser.add_argument(
        "--mode",
        choices=("hybrid", "traditional", "direct"),
        default="hybrid",
        help=(
            "hybrid: Naasz phasing during IQLaw then Lambert terminal; "
            "traditional: IQLaw then Lambert; direct: Naasz phasing "
            "throughout without Lambert. Default: hybrid."
        ),
    )
    parser.add_argument(
        "--phasing-k",
        type=float,
        default=0.005,
        help="Naasz phasing gain (dimensionless, canonical mu=1). Default: 0.005.",
    )
    parser.add_argument(
        "--n-rev",
        type=int,
        default=3,
        help="Target revolutions spanned by the Lambert terminal. Default: 3.",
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
        help="Maximum IQLaw impulses. Default: 50.",
    )
    parser.add_argument(
        "--conv-tol",
        type=float,
        default=1e-6,
        help="CLF convergence tolerance. Default: 1e-6.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for the table and PDF plots. Default: outputs/.",
    )
    args = parser.parse_args(argv)
    if args.mode in ("hybrid", "traditional") and args.n_rev < 1:
        parser.error("--n-rev must be >= 1 for hybrid and traditional modes")
    if args.max_steps < 1:
        parser.error("--max-steps must be >= 1")
    return args


def _plot_phase(
    result: RendezvousResult,
    title: str,
    save_path: Path,
) -> None:
    """Plot phase difference, separation, and augmented target-SMA offset."""
    apply_style()
    target = result.target_trajectory
    if target is None:
        raise ValueError("Rendezvous result has no target trajectory.")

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
        np.linalg.norm(ch_cart.states[:, :3] - tg_cart.states[:, :3], axis=1)
        / 1e3
    )
    time_h = chaser.times / 3600.0

    n_iqlaw = int(
        result.metadata.get("n_iqlaw", result.extras.get("steps_executed", 0))
    )
    phasing_k = float(result.metadata.get("phasing_k", 0.0))
    has_phasing_panel = (
        phasing_k > 0.0
        and n_iqlaw > 0
        and "augmented_target_sma" in result.extras
        and "actual_target_sma" in result.extras
    )
    n_rows = 3 if has_phasing_panel else 2
    fig, axes = plt.subplots(n_rows, 1, figsize=FIG_LARGE, sharex=True)
    axes = np.atleast_1d(axes)

    ax_phase, ax_sep = axes[0], axes[1]
    ax_phase.plot(time_h, phase_deg, color="black", label="Wrapped phase difference")
    ax_phase.set_ylabel(r"$\Delta L$ (deg)")
    ax_phase.axhline(0.0, color="gray", linewidth=0.8, linestyle=":")
    ax_phase.legend(fontsize=8)

    ax_sep.semilogy(
        time_h,
        np.maximum(separation_km, 1e-12),
        color="black",
        label="Separation",
    )
    ax_sep.set_ylabel("Separation (km)")
    ax_sep.set_xlabel("Time (h)")
    ax_sep.legend(fontsize=8)

    t_imp = np.asarray(result.sequence.impulse_times, dtype=float)
    if t_imp.size > 0:
        r_imp, v_imp = result.sequence.sample_trajectory(t_imp)
        ch_imp_cart = np.concatenate([r_imp, v_imp], axis=1)
        ch_imp_mee = Trajectory(
            times=t_imp, states=ch_imp_cart, state_type="cartesian"
        ).to_mee().states
        # Propagate the target exactly to impulse epochs instead of linearly
        # interpolating the dense trajectory samples.
        target0 = np.asarray(tg_cart.states[0], dtype=float)
        tg_imp_states = np.empty((t_imp.size, 6), dtype=float)
        for idx, t_eval in enumerate(t_imp):
            r_tg, v_tg = propagate_lagrange_dim(
                float(t_eval), target0[:3], target0[3:], MU_EARTH
            )
            tg_imp_states[idx] = np.concatenate(
                [np.asarray(r_tg, dtype=float), np.asarray(v_tg, dtype=float)]
            )
        tg_imp_traj = Trajectory(
            times=t_imp, states=tg_imp_states, state_type="cartesian"
        )
        tg_imp_mee = tg_imp_traj.to_mee().states
        imp_phase_deg = np.degrees(
            np.asarray(
                wrap_to_pi(ch_imp_mee[:, 5] - tg_imp_mee[:, 5]),
                dtype=float,
            )
        )
        imp_sep_km = (
            np.linalg.norm(
                ch_imp_cart[:, :3] - tg_imp_traj.states[:, :3], axis=1
            )
            / 1e3
        )
        t_imp_h = t_imp / 3600.0
        ax_phase.scatter(t_imp_h, imp_phase_deg, color="red", s=14, zorder=5)
        ax_sep.scatter(
            t_imp_h, np.maximum(imp_sep_km, 1e-12), color="red", s=14, zorder=5
        )

    if has_phasing_panel:
        ax_aug = axes[2]
        t_iqlaw_imp = t_imp[:n_iqlaw]
        step_start = np.concatenate([[0.0], t_iqlaw_imp[:-1]])
        aug_offset_km = (
            np.asarray(result.extras["augmented_target_sma"], dtype=float)
            - np.asarray(result.extras["actual_target_sma"], dtype=float)
        ) / 1e3
        ax_aug.plot(
            step_start / 3600.0,
            aug_offset_km,
            marker="o",
            markersize=4,
            color="black",
            label=r"$a_t^* - a_t$",
        )
        ax_aug.axhline(0.0, color="gray", linewidth=0.8, linestyle=":")
        ax_aug.set_ylabel("Augmented SMA offset (km)")
        ax_aug.set_xlabel("Time (h)")
        ax_aug.legend(fontsize=8)

    fig.suptitle(title)
    finish_figure(fig, save_path=save_path)


def main(argv: list[str] | None = None) -> None:
    """Run the requested rendezvous simulation, print metrics, save outputs."""
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    config = RendezvousConfig.from_mode(
        args.mode,
        phasing_k=args.phasing_k,
        n_revs=args.n_rev,
        gamma=args.gamma,
        max_steps=args.max_steps,
        conv_tol=args.conv_tol,
    )
    result = run_rendezvous(config)
    mode = config.mode
    phasing_k = config.effective_phasing_k
    title = MODE_TITLES[mode]

    iqlaw_result = result.iqlaw_result
    if iqlaw_result is None:
        raise RuntimeError("Rendezvous result is missing the IQLaw stage.")
    iqlaw_metrics = iqlaw_result.metrics
    iqlaw_final_clf = float(
        iqlaw_result.extras.get("final_clf", iqlaw_metrics.final_clf)
    )
    n_iqlaw = len(iqlaw_result.sequence)
    lambert_plan = result.lambert_plan
    metrics = result.metrics

    table_path = args.output_dir / f"rendezvous_{mode}_table.tex"
    trajectory_path = args.output_dir / f"rendezvous_{mode}_trajectory.pdf"
    elements_path = args.output_dir / f"rendezvous_{mode}_elements.pdf"
    phase_path = args.output_dir / f"rendezvous_{mode}_phase.pdf"
    impulses_path = args.output_dir / f"rendezvous_{mode}_impulses.pdf"

    table_path.write_text(
        result.sequence.as_latex_table(result.clf_values) + "\n",
        encoding="utf-8",
    )
    plot_trajectory_3d(
        result.trajectory,
        target=result.target_trajectory,
        impulses=result.sequence,
        title=title,
        save_path=trajectory_path,
    )
    plot_elements(
        result.trajectory,
        state_type="mee",
        target=result.target_trajectory,
        title=title,
        save_path=elements_path,
    )
    _plot_phase(result, title, phase_path)
    plot_impulse_stem(
        result.sequence,
        title=f"{title} Impulses",
        save_path=impulses_path,
    )

    print(f"Mode: {mode}")
    print(
        "Parameters: "
        f"gamma={args.gamma}, phasing_k={phasing_k}, "
        f"n_rev={args.n_rev}, max_steps={args.max_steps}, "
        f"conv_tol={args.conv_tol}"
    )
    print(
        f"IQLaw stage: {n_iqlaw} impulses, "
        f"converged={iqlaw_metrics.converged}, "
        f"initial CLF={float(iqlaw_metrics.initial_clf):.4e}, "
        f"final CLF={iqlaw_final_clf:.4e}"
    )
    if lambert_plan is not None:
        print(
            "Lambert terminal: "
            f"tof={lambert_plan.tof:.2f} s, revs={lambert_plan.revs}, "
            f"is_low_path={lambert_plan.is_low_path}, "
            f"|dv1|={np.linalg.norm(lambert_plan.dv1):.2f} m/s, "
            f"|dv2|={np.linalg.norm(lambert_plan.dv2):.2f} m/s, "
            f"pos_res={lambert_plan.position_residual:.2e}, "
            f"vel_res={lambert_plan.velocity_residual:.2e}, "
            "final_match_res="
            f"{lambert_plan.final_velocity_match_residual:.2e}"
        )
    total_tof = float(metrics.total_tof)
    print(f"Total delta-v: {float(metrics.total_dv):.2f} m/s")
    print(f"Total ToF: {total_tof:.2f} s ({total_tof / 3600.0:.2f} h)")
    print(f"Impulse count: {metrics.n_impulses}")
    print(f"Final separation: {result.final_separation_m:.3f} m")
    final_phase = result.final_phase_diff_rad
    print(
        "Final phase difference: "
        f"{final_phase:.6f} rad "
        f"({np.degrees(final_phase):.4f} deg)"
    )
    print(f"Final velocity error: {result.final_velocity_error:.4e} m/s")
    print(f"Wrote {table_path}")
    print(f"Wrote {trajectory_path}")
    print(f"Wrote {elements_path}")
    print(f"Wrote {phase_path}")
    print(f"Wrote {impulses_path}")


if __name__ == "__main__":
    main()
