"""Rendezvous-enabled impulsive Q-law (IQLaw) simulation script.

Runs the paper test case from ``scripts/iqlaw.py`` in one of three modes:

- ``hybrid``: Naasz target-SMA phasing is active during IQLaw orbit matching,
  followed by a two-impulse multi-revolution Lambert terminal rendezvous.
- ``traditional``: no phasing during IQLaw orbit matching, followed by the
  same Lambert terminal rendezvous.
- ``direct``: Naasz phasing active throughout; no Lambert terminal maneuver.

The lambert terminal is a multi-rev Lambert transfer over ``--n-rev`` target
revolutions. The first Lambert impulse is combined with the last IQLaw impulse
at the same epoch (legacy ``fbqlaw`` convention) and the velocity-matching
impulse is appended after the transfer time of flight.

Notes
-----
The 2026-11-17 slides use ``wp=1`` and a legacy vis-viva two-impulse phasing
maneuver (not Lambert) with a per-case length unit. This script defaults to
``wp=1`` to match the slides' Q-law weighting, but uses the current ``ilf``
canonical units and a multi-rev Lambert terminal, so exact numbers differ
from the slide tables. The slide direct-phasing result used ``k=0.05``; invoke
``--mode direct --phasing-k 0.05`` for that comparison (the CLI default is the
plan's ``k=0.005``).
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import jax
import jax.numpy as jnp
import numpy as np
from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from ilf.converters import cartesian_to_mee, keplerian_to_mee, mee_to_cartesian
from ilf.guidance import IQLaw
from ilf.maneuvers import apply_lambert_terminal, plan_lambert_rendezvous
from ilf.nondim import LU, MU_EARTH
from ilf.orbit import propagate_lagrange_dim
from ilf.sim.rendezvous_sim import propagate_discrete_guidance_rendezvous

KEP0_CHASER = np.array([7164040.5518, 0.0019, 1.5079, 2.8765, 0.8909, 5.3923])
KEP0_TARGET = np.array([6989199.3166, 0.0030, 1.5081, 2.6417, 2.1655, 1.8687])

SLIDE_REFERENCE = {
    "hybrid": {
        "dv_ms": 2038.12,
        "tof_h": 14.3,
        "impulses": 9,
        "note": "k=0.005, 3 revs, legacy vis-viva terminal",
    },
    "traditional": {
        "dv_ms": 2807.79,
        "tof_h": 12.3,
        "impulses": 8,
        "note": "3 revs, legacy vis-viva terminal",
    },
    "direct": {
        "dv_ms": 3619.77,
        "tof_h": 159891.72 / 3600.0,
        "impulses": 50,
        "note": "k=0.05, max_steps=50 (slide table)",
    },
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Run rendezvous-enabled impulsive Q-law simulations on the paper "
            "test case and save LaTeX table and PDF plots."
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
        "--wp",
        type=float,
        default=1.0,
        help=(
            "Q-law periapsis penalty weight. Default: 1 (matches the "
            "2026-11-17 slides; scripts/iqlaw.py uses 0)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("out"),
        help="Directory for the table and PDF plots. Default: out/.",
    )
    args = parser.parse_args(argv)
    if args.mode in ("hybrid", "traditional") and args.n_rev < 1:
        parser.error("--n-rev must be >= 1 for hybrid and traditional modes")
    if args.max_steps < 1:
        parser.error("--max-steps must be >= 1")
    return args


def _wrap_angle_np(angle: np.ndarray | float) -> np.ndarray | float:
    """Wrap angle(s) in radians to ``[-pi, pi)`` with NumPy."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def _to_mee_batch(cart_states: np.ndarray) -> np.ndarray:
    """Convert a batch of dimensional Cartesian states to MEE (metres/rad)."""
    carts = jnp.asarray(cart_states)
    mees = jax.vmap(lambda cart: cartesian_to_mee(cart, MU_EARTH))(carts)
    return np.asarray(mees)


def _sample_chaser_trajectory(sequence, times: np.ndarray) -> np.ndarray:
    """Sample chaser positions at arbitrary times, handling impulse epochs."""
    times = np.asarray(times, dtype=float)
    n_imp = len(sequence)
    if n_imp == 0:
        r0 = np.asarray(sequence.r0, dtype=float)
        return np.repeat(r0[None, :], len(times), axis=0)

    pos_ckpts, vel_ckpts = sequence.pos_vel_at_impulses
    pos_ckpts = np.asarray(pos_ckpts, dtype=float)
    vel_ckpts = np.asarray(vel_ckpts, dtype=float)
    t_imp = np.asarray(sequence.impulse_times, dtype=float)
    r0 = np.asarray(sequence.r0, dtype=float)
    v0 = np.asarray(sequence.v0, dtype=float)

    positions = []
    for t_eval in times:
        # side="right" maps t_eval == t_imp[i] to the post-impulse state i.
        idx = int(np.searchsorted(t_imp, t_eval, side="right")) - 1
        if idx < 0:
            r, _ = propagate_lagrange_dim(float(t_eval), r0, v0, sequence.mu)
        else:
            dt = float(t_eval - t_imp[idx])
            r, _ = propagate_lagrange_dim(
                dt, pos_ckpts[idx], vel_ckpts[idx], sequence.mu
            )
        positions.append(np.asarray(r, dtype=float))
    return np.asarray(positions)


def _sample_target_trajectory(
    r_t0: np.ndarray, v_t0: np.ndarray, times: np.ndarray
) -> np.ndarray:
    """Sample target positions from t=0 at the given times (seconds)."""
    positions = []
    for t_eval in np.asarray(times, dtype=float):
        r, _ = propagate_lagrange_dim(float(t_eval), r_t0, v_t0, MU_EARTH)
        positions.append(np.asarray(r, dtype=float))
    return np.asarray(positions)


def _sample_target_states(
    r_t0: np.ndarray, v_t0: np.ndarray, times: np.ndarray
) -> np.ndarray:
    """Sample target Cartesian states from t=0 at the given times (seconds)."""
    states = []
    for t_eval in np.asarray(times, dtype=float):
        r, v = propagate_lagrange_dim(float(t_eval), r_t0, v_t0, MU_EARTH)
        states.append(
            np.concatenate(
                [np.asarray(r, dtype=float), np.asarray(v, dtype=float)]
            )
        )
    return np.asarray(states)


def _plot_trajectory(
    sequence,
    r_t0: np.ndarray,
    v_t0: np.ndarray,
    total_tof: float,
    mode: str,
    save_path: Path,
) -> None:
    """Plot chaser and target trajectories in 3D and save to PDF."""
    plt.style.use("ilf.plotstyle")
    t_grid = np.linspace(0.0, max(total_tof, 1.0), 700)
    chaser_pos = _sample_chaser_trajectory(sequence, t_grid)
    target_pos = _sample_target_trajectory(r_t0, v_t0, t_grid)

    fig = plt.figure(figsize=(7.0, 6.0))
    ax = fig.add_subplot(111, projection="3d", computed_zorder=False)

    # Earth wireframe
    u = np.linspace(0, 2 * np.pi, 60)
    v = np.linspace(0, np.pi, 60)
    earth_radius = 6378.137e3
    x = earth_radius * np.outer(np.cos(u), np.sin(v))
    y = earth_radius * np.outer(np.sin(u), np.sin(v))
    z = earth_radius * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(x, y, z, color="blue", alpha=0.15)

    points = np.array([chaser_pos[:-1], chaser_pos[1:]]).transpose(1, 0, 2)
    time_h = t_grid / 3600.0
    norm = plt.Normalize(vmin=float(time_h[0]), vmax=float(max(time_h[-1], 1e-9)))
    segments = Line3DCollection(points, cmap="viridis", linewidth=1.8, norm=norm)
    segments.set_array(time_h[:-1])
    ax.add_collection3d(segments)

    ax.plot(
        target_pos[:, 0],
        target_pos[:, 1],
        target_pos[:, 2],
        color="tab:orange",
        linestyle="--",
        linewidth=1.0,
        label="Target",
    )

    if len(sequence) > 0:
        pos_imp, _ = sequence.pos_vel_at_impulses
        pos_imp = np.asarray(pos_imp, dtype=float)
        ax.scatter(
            pos_imp[:, 0],
            pos_imp[:, 1],
            pos_imp[:, 2],
            color="red",
            s=22,
            label="Impulses",
            zorder=20,
        )

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.axes.set_aspect("equal")
    ax.legend(loc="upper right")

    cbar = plt.colorbar(segments, ax=ax, pad=0.1, shrink=0.7)
    cbar.set_label("Time (h)")

    normal_vec = np.cross(np.asarray(sequence.r0), np.asarray(sequence.v0))
    normal_norm = np.linalg.norm(normal_vec)
    if normal_norm > 0:
        ax.view_init(
            elev=np.arcsin(normal_vec[2] / normal_norm) * 180.0 / np.pi,
            azim=np.arctan2(normal_vec[1], normal_vec[0]) * 180.0 / np.pi,
        )
    ax.set_title(f"Rendezvous trajectory ({mode})")
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_elements(
    sequence,
    diagnostics,
    n_iqlaw: int,
    r_t0: np.ndarray,
    v_t0: np.ndarray,
    mode: str,
    phasing_k: float,
    save_path: Path,
) -> None:
    """Plot chaser and target MEE element histories and save to PDF."""
    plt.style.use("ilf.plotstyle")
    t_imp = np.asarray(sequence.impulse_times, dtype=float)
    times = np.concatenate([[0.0], t_imp])

    if len(sequence) > 0:
        pos_ckpts, vel_ckpts = sequence.pos_vel_at_impulses
        chaser_carts = np.vstack(
            [
                np.concatenate([np.asarray(sequence.r0), np.asarray(sequence.v0)])[
                    None, :
                ],
                np.column_stack(
                    [
                        np.asarray(pos_ckpts, dtype=float),
                        np.asarray(vel_ckpts, dtype=float),
                    ]
                ),
            ]
        )
    else:
        chaser_carts = np.concatenate(
            [np.asarray(sequence.r0), np.asarray(sequence.v0)]
        )[None, :]
    target_carts = _sample_target_states(r_t0, v_t0, times)

    chaser_mee = _to_mee_batch(chaser_carts)
    target_mee = _to_mee_batch(target_carts)
    time_h = times / 3600.0

    labels = [
        ("a (km)", 1e-3),
        ("f", 1.0),
        ("g", 1.0),
        ("h", 1.0),
        ("k", 1.0),
        ("L (rad, unwrapped)", 1.0),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(11.0, 6.0), sharex=True)
    axes = axes.ravel()
    for j, (label, scale) in enumerate(labels):
        ax = axes[j]
        ch_vals = chaser_mee[:, j] * scale
        tg_vals = target_mee[:, j] * scale
        if j == 5:
            ch_vals = np.unwrap(ch_vals)
            tg_vals = np.unwrap(tg_vals)
        ax.plot(time_h, ch_vals, marker="o", markersize=3, label="Chaser")
        ax.plot(time_h, tg_vals, linestyle="--", label="Target")
        if j == 0 and phasing_k > 0.0 and n_iqlaw > 0:
            t_iqlaw_imp = np.asarray(sequence.impulse_times, dtype=float)[:n_iqlaw]
            step_start = np.concatenate([[0.0], t_iqlaw_imp[:-1]]) / 3600.0
            aug_a_km = np.asarray(diagnostics.augmented_target_sma) * LU / 1e3
            ax.plot(
                step_start,
                aug_a_km,
                linestyle=":",
                marker="x",
                markersize=5,
                label="Naasz target a",
            )
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)
        if j == 0:
            ax.legend(fontsize=8)
    for ax in axes[3:]:
        ax.set_xlabel("Time (h)")
    fig.suptitle(f"Chaser and target MEE elements ({mode})")
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_phase(
    sequence,
    diagnostics,
    n_iqlaw: int,
    r_t0: np.ndarray,
    v_t0: np.ndarray,
    total_tof: float,
    mode: str,
    phasing_k: float,
    save_path: Path,
) -> None:
    """Plot phase difference, separation, and Naasz target-SMA offset."""
    plt.style.use("ilf.plotstyle")
    t_grid = np.linspace(0.0, max(total_tof, 1.0), 700)
    chaser_pos = _sample_chaser_trajectory(sequence, t_grid)
    target_pos = _sample_target_trajectory(r_t0, v_t0, t_grid)

    if len(sequence) > 0:
        chaser_states = []
        t_imp = np.asarray(sequence.impulse_times, dtype=float)
        pos_ckpts, vel_ckpts = sequence.pos_vel_at_impulses
        pos_ckpts = np.asarray(pos_ckpts, dtype=float)
        vel_ckpts = np.asarray(vel_ckpts, dtype=float)
        # Sample chaser velocity at grid times via segment propagation so MEE L
        # is available everywhere.
        for t_eval in t_grid:
            idx = int(np.searchsorted(t_imp, t_eval, side="right")) - 1
            if idx < 0:
                r, v = propagate_lagrange_dim(
                    float(t_eval),
                    np.asarray(sequence.r0),
                    np.asarray(sequence.v0),
                    MU_EARTH,
                )
            else:
                dt = float(t_eval - t_imp[idx])
                r, v = propagate_lagrange_dim(
                    dt, pos_ckpts[idx], vel_ckpts[idx], MU_EARTH
                )
            chaser_states.append(
                np.concatenate([np.asarray(r, dtype=float), np.asarray(v, dtype=float)])
            )
        chaser_carts = np.asarray(chaser_states)
    else:
        chaser_carts = np.repeat(
            np.concatenate([np.asarray(sequence.r0), np.asarray(sequence.v0)])[None, :],
            len(t_grid),
            axis=0,
        )

    target_carts = _sample_target_states(r_t0, v_t0, t_grid)
    chaser_mee = _to_mee_batch(chaser_carts)
    target_mee = _to_mee_batch(target_carts)

    phase_deg = np.degrees(_wrap_angle_np(chaser_mee[:, 5] - target_mee[:, 5]))
    separation_km = np.linalg.norm(chaser_pos - target_pos, axis=1) / 1e3
    time_h = t_grid / 3600.0

    has_phasing_panel = phasing_k > 0.0 and n_iqlaw > 0
    n_rows = 3 if has_phasing_panel else 2
    fig, axes = plt.subplots(n_rows, 1, figsize=(7.5, 6.5), sharex=True)
    if n_rows == 2:
        axes = np.asarray(axes)

    ax_phase, ax_sep = axes[0], axes[1]
    ax_phase.plot(time_h, phase_deg, label="Wrapped phase difference")
    ax_phase.set_ylabel(r"$\Delta L$ (deg)")
    ax_phase.axhline(0.0, color="gray", linewidth=0.8, linestyle=":")
    ax_phase.grid(True, alpha=0.3)
    ax_phase.legend(fontsize=8)

    ax_sep.semilogy(time_h, np.maximum(separation_km, 1e-12), label="Separation")
    ax_sep.set_ylabel("Separation (km)")
    ax_sep.set_xlabel("Time (h)")
    ax_sep.grid(True, alpha=0.3)
    ax_sep.legend(fontsize=8)

    if len(sequence) > 0:
        t_imp_plot = np.asarray(sequence.impulse_times, dtype=float)
        # Evaluate phase/separation at impulse epochs for markers.
        imp_states_ch = []
        pos_ckpts, vel_ckpts = sequence.pos_vel_at_impulses
        pos_ckpts = np.asarray(pos_ckpts, dtype=float)
        vel_ckpts = np.asarray(vel_ckpts, dtype=float)
        for i, t_eval in enumerate(t_imp_plot):
            imp_states_ch.append(
                np.concatenate([pos_ckpts[i], vel_ckpts[i]])
            )
        imp_carts_ch = np.asarray(imp_states_ch)
        imp_carts_tg = _sample_target_states(r_t0, v_t0, t_imp_plot)
        imp_mee_ch = _to_mee_batch(imp_carts_ch)
        imp_mee_tg = _to_mee_batch(imp_carts_tg)
        imp_phase = np.degrees(
            _wrap_angle_np(imp_mee_ch[:, 5] - imp_mee_tg[:, 5])
        )
        imp_pos_ch = _sample_chaser_trajectory(sequence, t_imp_plot)
        imp_pos_tg = _sample_target_trajectory(r_t0, v_t0, t_imp_plot)
        imp_sep = np.linalg.norm(imp_pos_ch - imp_pos_tg, axis=1) / 1e3
        t_imp_h = t_imp_plot / 3600.0
        ax_phase.scatter(t_imp_h, imp_phase, color="red", s=14, zorder=5)
        ax_sep.scatter(
            t_imp_h, np.maximum(imp_sep, 1e-12), color="red", s=14, zorder=5
        )

    if has_phasing_panel:
        ax_aug = axes[2]
        t_iqlaw_imp = np.asarray(sequence.impulse_times, dtype=float)[:n_iqlaw]
        step_start = np.concatenate([[0.0], t_iqlaw_imp[:-1]])
        aug_offset_km = (
            np.asarray(diagnostics.augmented_target_sma)
            - np.asarray(diagnostics.actual_target_sma)
        ) * LU / 1e3
        ax_aug.plot(
            step_start / 3600.0,
            aug_offset_km,
            marker="o",
            markersize=4,
            label=r"$a_{\mathrm{aug}} - a_t$",
        )
        ax_aug.axhline(0.0, color="gray", linewidth=0.8, linestyle=":")
        ax_aug.set_ylabel("Naasz SMA offset (km)")
        ax_aug.set_xlabel("Time (h)")
        ax_aug.grid(True, alpha=0.3)
        ax_aug.legend(fontsize=8)

    fig.suptitle(f"Rendezvous phase and separation ({mode})")
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    """Run the requested rendezvous simulation, print metrics, save outputs."""
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    mee0 = keplerian_to_mee(KEP0_CHASER)
    meet = keplerian_to_mee(KEP0_TARGET)
    target_cart0 = np.asarray(mee_to_cartesian(meet, MU_EARTH), dtype=float)
    r_t0, v_t0 = target_cart0[:3], target_cart0[3:]

    guidance = IQLaw(
        params={
            "woe": np.ones(5),
            "kp": 100.0,
            "wp": args.wp,
            "rp_min": 6878e3,
            "deadband": np.zeros(5),
        },
        gamma=args.gamma,
    )

    phasing_k = args.phasing_k if args.mode in ("hybrid", "direct") else 0.0

    sequence_iqlaw, clf_iqlaw, diagnostics = (
        propagate_discrete_guidance_rendezvous(
            guidance,
            initial_state=mee0,
            target_state=meet,
            conv_tol=args.conv_tol,
            max_steps=args.max_steps,
            phasing_k=phasing_k,
        )
    )
    n_iqlaw = len(sequence_iqlaw)

    lambert_plan = None
    if args.mode != "direct":
        if n_iqlaw == 0:
            raise RuntimeError(
                "IQLaw produced no impulses before the Lambert terminal; "
                "cannot plan a terminal rendezvous."
            )
        t_last = float(sequence_iqlaw.impulse_times[-1])
        pos_iqlaw, vel_iqlaw = sequence_iqlaw.pos_vel_at_impulses
        r_chaser_last = np.asarray(pos_iqlaw[-1], dtype=float)
        v_chaser_last = np.asarray(vel_iqlaw[-1], dtype=float)

        r_target_last, v_target_last = propagate_lagrange_dim(
            t_last, r_t0, v_t0, MU_EARTH
        )
        r_target_last = np.asarray(r_target_last, dtype=float)
        v_target_last = np.asarray(v_target_last, dtype=float)

        target_period = 2.0 * np.pi * np.sqrt(meet[0] ** 3 / MU_EARTH)
        tof = args.n_rev * target_period
        revs_candidates = tuple(
            sorted({max(args.n_rev - 1, 0), args.n_rev})
        )
        lambert_plan = plan_lambert_rendezvous(
            r_chaser_last,
            v_chaser_last,
            r_target_last,
            v_target_last,
            tof,
            mu=MU_EARTH,
            revs_candidates=revs_candidates,
            is_low_paths=(True, False),
        )
        sequence, clf_values = apply_lambert_terminal(
            sequence_iqlaw,
            clf_iqlaw,
            lambert_plan.dv1,
            lambert_plan.dv2,
            lambert_plan.tof,
        )
    else:
        sequence = sequence_iqlaw
        clf_values = clf_iqlaw

    n_impulses = len(sequence)
    if n_impulses > 0:
        total_tof = float(sequence.impulse_times[-1])
        pos_ckpts, vel_ckpts = sequence.pos_vel_at_impulses
        r_final = np.asarray(pos_ckpts[-1], dtype=float)
        v_final = np.asarray(vel_ckpts[-1], dtype=float)
    else:
        total_tof = 0.0
        r_final = np.asarray(sequence.r0, dtype=float)
        v_final = np.asarray(sequence.v0, dtype=float)

    total_dv = float(np.sum(sequence.impulse_dvs)) if n_impulses > 0 else 0.0
    r_target_final, v_target_final = propagate_lagrange_dim(
        total_tof, r_t0, v_t0, MU_EARTH
    )
    r_target_final = np.asarray(r_target_final, dtype=float)
    v_target_final = np.asarray(v_target_final, dtype=float)
    final_separation_m = float(
        np.linalg.norm(r_final - r_target_final)
    )
    final_velocity_error = float(
        np.linalg.norm(v_final - v_target_final)
    )
    chaser_mee_final = np.asarray(
        cartesian_to_mee(
            jnp.asarray(np.concatenate([r_final, v_final])), MU_EARTH
        ),
        dtype=float,
    )
    target_mee_final = np.asarray(
        cartesian_to_mee(
            jnp.asarray(np.concatenate([r_target_final, v_target_final])),
            MU_EARTH,
        ),
        dtype=float,
    )
    final_phase_diff_rad = float(
        _wrap_angle_np(chaser_mee_final[5] - target_mee_final[5])
    )

    table_path = args.output_dir / f"rendezvous_{args.mode}_table.tex"
    trajectory_path = args.output_dir / f"rendezvous_{args.mode}_trajectory.pdf"
    elements_path = args.output_dir / f"rendezvous_{args.mode}_elements.pdf"
    phase_path = args.output_dir / f"rendezvous_{args.mode}_phase.pdf"

    table_path.write_text(sequence.as_latex_table(clf_values) + "\n", encoding="utf-8")
    _plot_trajectory(sequence, r_t0, v_t0, total_tof, args.mode, trajectory_path)
    _plot_elements(
        sequence,
        diagnostics,
        n_iqlaw,
        r_t0,
        v_t0,
        args.mode,
        phasing_k,
        elements_path,
    )
    _plot_phase(
        sequence,
        diagnostics,
        n_iqlaw,
        r_t0,
        v_t0,
        total_tof,
        args.mode,
        phasing_k,
        phase_path,
    )

    ref = SLIDE_REFERENCE[args.mode]
    print(f"Mode: {args.mode}")
    print(
        "Parameters: "
        f"gamma={args.gamma}, wp={args.wp}, phasing_k={phasing_k}, "
        f"n_rev={args.n_rev}, max_steps={args.max_steps}, "
        f"conv_tol={args.conv_tol}"
    )
    print(
        f"IQLaw stage: {n_iqlaw} impulses, "
        f"converged={diagnostics.converged}, "
        f"initial CLF={float(clf_iqlaw[0]):.4e}, "
        f"final CLF={diagnostics.final_clf:.4e}"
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
    print(f"Total delta-v: {total_dv:.2f} m/s")
    print(f"Total ToF: {total_tof:.2f} s ({total_tof / 3600.0:.2f} h)")
    print(f"Impulse count: {n_impulses}")
    print(f"Final separation: {final_separation_m:.3f} m")
    print(
        "Final phase difference: "
        f"{final_phase_diff_rad:.6f} rad "
        f"({np.degrees(final_phase_diff_rad):.4f} deg)"
    )
    print(f"Final velocity error: {final_velocity_error:.4e} m/s")
    print(
        f"Slide reference ({args.mode}, {ref['note']}): "
        f"{ref['dv_ms']:.2f} m/s, {ref['tof_h']:.2f} h, "
        f"{ref['impulses']} impulses"
    )
    print(
        "Difference from slide reference: "
        f"dv={total_dv - ref['dv_ms']:+.2f} m/s, "
        f"tof={total_tof / 3600.0 - ref['tof_h']:+.2f} h, "
        f"impulses={n_impulses - ref['impulses']:+d}"
    )
    print(
        "Note: slide results use a legacy vis-viva terminal maneuver and "
        "legacy Q-law scaling; exact values are expected to differ."
    )
    if args.mode == "direct" and not np.isclose(phasing_k, 0.05):
        print(
            "Note: the slide direct result used k=0.05; rerun with "
            "--phasing-k 0.05 for that comparison."
        )
    print(f"Wrote {table_path}")
    print(f"Wrote {trajectory_path}")
    print(f"Wrote {elements_path}")
    print(f"Wrote {phase_path}")


if __name__ == "__main__":
    main()
