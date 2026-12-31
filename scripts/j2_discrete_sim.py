"""J2-enabled discrete guidance demonstration on the paper test case.

Runs IQLaw (or ICCM) on the paper test case from ``scripts/iqlaw.py`` twice:
once with J2 disabled (pure two-body adaptive propagation between impulses)
and once with J2 enabled. By default the target is propagated passively under
the same dynamics so the chaser guidance law must track a J2-drifting target;
use ``--fixed-target`` to hold the target elements fixed instead.

The script prints per-case and comparison metrics (total delta-v, time of
flight, impulse count, final CLF, relative MEE element errors, and target J2
drift) and saves a headless PDF figure with MEE elements, relative element
errors, CLF decay, target drift, and impulse magnitudes.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
from matplotlib import pyplot as plt

from ilf.converters import (
    keplerian_to_cartesian,
    keplerian_to_mee,
    mee_to_cartesian,
)
from ilf.guidance import ICCM, IQLaw
from ilf.guidance.framework import DiscreteGuidance
from ilf.nondim import LU, MU_EARTH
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
        "--fixed-target",
        action="store_true",
        help=(
            "Hold the target elements/state fixed instead of propagating the "
            "target passively alongside the chaser."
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
    sequence, clf_values, diagnostics = propagate_discrete_guidance_j2(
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

    impulse_times_h = np.asarray(sequence.impulse_times, dtype=float) / 3600.0
    impulse_dvs = np.asarray(sequence.impulse_dvs, dtype=float)
    total_dv = float(np.sum(impulse_dvs)) if len(sequence) else 0.0
    tof_h = float(diagnostics.total_tof) / 3600.0

    ch_init = np.asarray(diagnostics.chaser_mee_initial, dtype=float)
    ch_final = np.asarray(diagnostics.chaser_mee_final, dtype=float)
    tg_final = np.asarray(diagnostics.target_mee_final, dtype=float)
    tg_init = np.asarray(diagnostics.target_mee_initial, dtype=float)
    rel_err_init = (ch_init[:5] - tg_init[:5]) / np.array(
        [tg_init[0], 1.0, 1.0, 1.0, 1.0]
    )
    rel_err = (ch_final[:5] - tg_final[:5]) / np.array(
        [tg_final[0], 1.0, 1.0, 1.0, 1.0]
    )
    target_drift = (tg_final[:5] - tg_init[:5]) / np.array(
        [tg_init[0], 1.0, 1.0, 1.0, 1.0]
    )

    ch_cart = np.asarray(mee_to_cartesian(ch_final, 1.0))
    tg_cart = np.asarray(mee_to_cartesian(tg_final, 1.0))
    final_separation_km = float(np.linalg.norm(ch_cart[:3] - tg_cart[:3]) * LU / 1e3)

    return {
        "j2_enabled": j2_enabled,
        "sequence": sequence,
        "clf_values": np.asarray(clf_values, dtype=float),
        "diagnostics": diagnostics,
        "impulse_times_h": impulse_times_h,
        "impulse_dvs": impulse_dvs,
        "total_dv": total_dv,
        "tof_h": tof_h,
        "n_impulses": len(sequence),
        "final_clf": float(clf_values[-1]),
        "converged": bool(diagnostics.converged),
        "initial_rel_err_norm": float(np.linalg.norm(rel_err_init)),
        "rel_err": rel_err,
        "rel_err_norm": float(np.linalg.norm(rel_err)),
        "max_rel_sma_error": float(abs(rel_err[0])),
        "max_abs_elem_error": float(np.max(np.abs(rel_err[1:]))),
        "target_drift": target_drift,
        "target_drift_norm": float(np.linalg.norm(target_drift)),
        "final_separation_km": final_separation_km,
    }


def _chaser_series(diag) -> tuple[np.ndarray, np.ndarray]:
    """Build piecewise chaser MEE history (initial + pre/post impulses)."""
    t = np.asarray(diag.impulse_times, dtype=float)
    pre = np.asarray(diag.chaser_mee_pre_impulse, dtype=float)
    post = np.asarray(diag.chaser_mee_post_impulse, dtype=float)
    times = [0.0]
    values = [np.asarray(diag.chaser_mee_initial, dtype=float)]
    for k in range(len(t)):
        times.extend([t[k], t[k]])
        values.extend([pre[k], post[k]])
    return np.asarray(times), np.asarray(values)


def _target_series(diag) -> tuple[np.ndarray, np.ndarray]:
    """Build target MEE history at the initial and impulse epochs."""
    t = np.asarray(diag.impulse_times, dtype=float)
    times = np.concatenate([[0.0], t])
    values = np.vstack(
        [
            np.asarray(diag.target_mee_initial, dtype=float)[None, :],
            np.asarray(diag.target_mee_at_impulse, dtype=float).reshape(-1, 6),
        ]
    )
    return times, values


def _relative_error_series(
    diag,
) -> tuple[np.ndarray, np.ndarray]:
    """Build relative MEE error (normalized a) at initial/pre/post epochs."""
    t = np.asarray(diag.impulse_times, dtype=float)
    pre = np.asarray(diag.chaser_mee_pre_impulse, dtype=float)
    post = np.asarray(diag.chaser_mee_post_impulse, dtype=float)
    tg_imp = np.asarray(diag.target_mee_at_impulse, dtype=float)
    ch_init = np.asarray(diag.chaser_mee_initial, dtype=float)
    tg_init = np.asarray(diag.target_mee_initial, dtype=float)

    def norm_err(ch, tg):
        return (ch[:5] - tg[:5]) / np.array([tg[0], 1.0, 1.0, 1.0, 1.0])

    times = [0.0]
    values = [norm_err(ch_init, tg_init)]
    for k in range(len(t)):
        times.extend([t[k], t[k]])
        values.extend([norm_err(pre[k], tg_imp[k]), norm_err(post[k], tg_imp[k])])
    return np.asarray(times), np.asarray(values)


def plot_results(
    results: dict[str, dict],
    output: Path,
    *,
    law: str,
    conv_tol: float,
) -> None:
    """Save the J2 comparison figure (headless)."""
    plt.style.use("ilf.plotstyle")
    fig, axes = plt.subplots(3, 3, figsize=(12.0, 9.5), sharex=True)
    axes_flat = axes.ravel()

    on = results["on"]
    off = results["off"]
    on_diag = on["diagnostics"]
    off_diag = off["diagnostics"]
    on_t_s, on_ch = _chaser_series(on_diag)
    on_tg_t, on_tg = _target_series(on_diag)

    # Top row: semi-major axis and MEE f, g for chaser vs target (J2 on).
    elem_specs = [
        (0, "a (km)", LU / 1e3, 0),
        (1, "$f$", 1.0, 1),
        (2, "$g$", 1.0, 2),
    ]
    for col, label, scale, idx in elem_specs:
        ax = axes_flat[idx]
        ax.plot(
            on_t_s / 3600.0,
            on_ch[:, col] * scale,
            color="black",
            label="Chaser (J2)",
        )
        ax.plot(
            on_tg_t / 3600.0,
            on_tg[:, col] * scale,
            color="tab:red",
            linestyle="--",
            label="Target (J2)",
        )
        ax.set_ylabel(label)
        if idx == 0:
            ax.legend(fontsize=8)

    # Middle row: h, k (J2 on) and target J2 secular drift.
    for idx, (col, label) in enumerate(((3, "$h$"), (4, "$k$"))):
        ax = axes_flat[3 + idx]
        ax.plot(on_t_s / 3600.0, on_ch[:, col], color="black", label="Chaser (J2)")
        ax.plot(
            on_tg_t / 3600.0,
            on_tg[:, col],
            color="tab:red",
            linestyle="--",
            label="Target (J2)",
        )
        ax.set_ylabel(label)
        if idx == 0:
            ax.legend(fontsize=8)

    ax_drift = axes_flat[5]
    tg_t_on, tg_on = _target_series(on_diag)
    tg_t_off, tg_off = _target_series(off_diag)
    for col, style, label in ((3, "-", "$h$"), (4, "--", "$k$")):
        ax_drift.plot(
            tg_t_on / 3600.0,
            tg_on[:, col] - on_diag.target_mee_initial[col],
            color="tab:red",
            linestyle=style,
            marker="o",
            markersize=4,
            label=f"Target $\\Delta {label[1:-1]}$ (J2 on)",
        )
        ax_drift.plot(
            tg_t_off / 3600.0,
            tg_off[:, col] - off_diag.target_mee_initial[col],
            color="gray",
            linestyle=style,
            marker="x",
            markersize=4,
            label=f"Target $\\Delta {label[1:-1]}$ (J2 off)",
        )
    ax_drift.set_ylabel("Target MEE drift from $t=0$")
    ax_drift.legend(fontsize=7, ncol=2)

    # Bottom row: relative element errors, CLF decay, impulse magnitudes.
    ax_err = axes_flat[6]
    err_t_on, err_on = _relative_error_series(on_diag)
    err_t_off, err_off = _relative_error_series(off_diag)
    labels = [
        "$|\\Delta a|/a_t$",
        "$|\\Delta f|$",
        "$|\\Delta g|$",
        "$|\\Delta h|$",
        "$|\\Delta k|$",
    ]
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:purple", "tab:brown"]
    floor = 1e-12
    for j in range(5):
        ax_err.semilogy(
            err_t_on / 3600.0,
            np.maximum(np.abs(err_on[:, j]), floor),
            color=colors[j],
            linewidth=0.9,
            label=labels[j],
        )
    ax_err.semilogy(
        err_t_off / 3600.0,
        np.maximum(np.linalg.norm(err_off, axis=1), floor),
        color="gray",
        linestyle=":",
        linewidth=1.0,
        label="Norm (J2 off)",
    )
    ax_err.set_ylabel("Relative MEE error")
    ax_err.legend(fontsize=7, ncol=2)

    ax_clf = axes_flat[7]
    for case, color, linestyle, marker, label in (
        (off, "gray", "--", "x", "J2 off"),
        (on, "black", "-", "o", "J2 on"),
    ):
        t_clf = (
            np.concatenate(
                [
                    [0.0],
                    np.asarray(case["sequence"].impulse_times, dtype=float),
                ]
            )
            / 3600.0
        )
        ax_clf.semilogy(
            t_clf,
            np.maximum(case["clf_values"], floor),
            color=color,
            linestyle=linestyle,
            marker=marker,
            markersize=4,
            label=label,
        )
    ax_clf.axhline(
        conv_tol, color="tab:red", linestyle=":", linewidth=0.9, label="Tolerance"
    )
    ax_clf.set_ylabel("CLF")
    ax_clf.legend(fontsize=7)

    ax_dv = axes_flat[8]
    for case, color, linestyle, marker, label in (
        (off, "gray", "--", "x", "J2 off"),
        (on, "black", "-", "o", "J2 on"),
    ):
        t_imp = case["impulse_times_h"]
        dvs = case["impulse_dvs"]
        if len(t_imp):
            ax_dv.vlines(t_imp, 0.0, dvs, color=color, linestyle=linestyle, alpha=0.7)
            ax_dv.plot(
                t_imp,
                dvs,
                color=color,
                linestyle="none",
                marker=marker,
                markersize=5,
                label=label,
            )
    ax_dv.set_ylabel("Impulse $\\Delta v$ (m/s)")
    ax_dv.legend(fontsize=7)

    for idx in (6, 7, 8):
        axes_flat[idx].set_xlabel("Time (h)")

    target_note = "moving target" if on_diag.propagate_target else "fixed target"
    fig.suptitle(
        f"{law.upper()} with two-body+J2 adaptive propagation ({target_note})"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def print_summary(results: dict[str, dict], law: str, output: Path) -> None:
    """Print per-case and J2 on/off comparison summary."""
    print(f"=== {law.upper()} J2 discrete simulation (paper test case) ===")
    for key in ("off", "on"):
        case = results[key]
        diag = case["diagnostics"]
        label = "J2 on " if case["j2_enabled"] else "J2 off"
        print(
            f"[{label}] impulses={case['n_impulses']} "
            f"total_dv={case['total_dv']:.2f} m/s "
            f"tof={case['tof_h']:.3f} h "
            f"final_clf={case['final_clf']:.3e} "
            f"converged={case['converged']} "
            f"propagation_status={diag.propagation_status}"
        )
        print(
            "  propagation stats: "
            f"n_propagations={diag.n_propagations} "
            f"solver_steps={diag.total_solver_steps} "
            f"(max_per_prop={diag.max_solver_steps}, "
            f"rejected={diag.total_rejected_steps}); "
            f"solver={diag.j2_solver}, rtol={diag.j2_rtol:g}, "
            f"atol={diag.j2_atol:g}, j2_max_steps={diag.j2_max_steps}"
        )
        print(
            "  MEE error norm: "
            f"{case['initial_rel_err_norm']:.3e} -> {case['rel_err_norm']:.3e} "
            f"(|da|/a_t={case['max_rel_sma_error']:.3e}, "
            f"max|df,dg,dh,dk|={case['max_abs_elem_error']:.3e}); "
            f"target_drift_norm={case['target_drift_norm']:.3e}; "
            f"final_sep_km={case['final_separation_km']:.1f} "
            "(phase not controlled by orbit-matching CLF)"
        )
        if case["n_impulses"]:
            for k in range(case["n_impulses"]):
                print(
                    f"  impulse {k + 1}: t={case['impulse_times_h'][k]:.4f} h "
                    f"dv={case['impulse_dvs'][k]:.2f} m/s "
                    f"clf_after={case['clf_values'][k + 1]:.3e}"
                )
            if diag.propagate_target:
                print(
                    "  target drift from t=0 (a/a0, f, g, h, k): "
                    + np.array2string(case["target_drift"], precision=3)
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
        f"target drift norm: {off['target_drift_norm']:.3e} (off) vs "
        f"{on['target_drift_norm']:.3e} (on)"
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
            propagate_target=not args.fixed_target,
        )
    plot_results(results, args.output, law=args.law, conv_tol=args.conv_tol)
    print_summary(results, args.law, args.output)


if __name__ == "__main__":
    main()
