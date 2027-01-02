"""Impulsive Q-law (MEE) demo on the paper test case.

Converts the paper's Keplerian demonstration states to modified equinoctial
elements, runs ``IQLaw`` on them, prints concise metrics, and saves a LaTeX
impulse table plus headless trajectory, orbital-element, and impulse-stem
PDFs.
"""

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import jax.numpy as jnp
import numpy as np

from ilf.converters import keplerian_to_mee
from ilf.guidance import IQLaw
from ilf.nondim import LU
from ilf.plotting import plot_elements, plot_impulse_stem
from ilf.sim import propagate_discrete_guidance
from ilf.trajectory import Trajectory

KEP0 = np.array([7164040.5518, 0.0019, 1.5079, 2.8765, 0.8909, 5.3923])
KEPT = np.array([6989199.3166, 0.0030, 1.5081, 2.6417, 2.1655, 1.8687])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Run the impulsive Q-law (IQLaw) demo on the paper test case and "
            "save a LaTeX table plus trajectory, element, and impulse PDFs."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for the output table and PDF. Default: outputs/.",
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
    args = parser.parse_args(argv)
    if args.max_steps < 1:
        parser.error("--max-steps must be >= 1")
    if not math.isfinite(args.gamma) or args.gamma <= 0.0:
        parser.error("--gamma must be positive and finite")
    if not math.isfinite(args.conv_tol) or args.conv_tol <= 0.0:
        parser.error("--conv-tol must be positive and finite")
    return args


def main(argv: list[str] | None = None) -> None:
    """Run the demo, print metrics, and save the table and figure."""
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    mee0 = keplerian_to_mee(jnp.asarray(KEP0))
    meet = keplerian_to_mee(jnp.asarray(KEPT))

    iqlaw = IQLaw(
        params={
            "woe": np.ones(5),
            "kp": 100,
            "wp": 1,
            "rp_min": 6878e3,
            "deadband": np.zeros(5),
        },
        gamma=args.gamma,
    )
    # plot the effectivity curve
    mee0_nd = mee0.at[0].divide(LU)
    meet_nd = meet.at[0].divide(LU)

    iqlaw.plot_effectivity_scan(
        mee0_nd, meet_nd, save_path=args.output_dir / "iqlaw_effectivity.pdf"
    )

    impulses, clf_values = propagate_discrete_guidance(
        initial_state=mee0,
        target_state=meet,
        guidance=iqlaw,
        conv_tol=args.conv_tol,
        max_steps=args.max_steps,
    )

    n_impulses = len(impulses)
    total_dv = float(impulses.total_dv) if n_impulses else 0.0
    total_tof = float(impulses.total_tof) if n_impulses else 0.0
    final_clf = float(clf_values[-1])

    print(f"Impulses: {n_impulses}")
    print(f"Total delta-v: {total_dv:.2f} m/s")
    print(f"Total ToF: {total_tof:.2f} s ({total_tof / 3600.0:.3f} h)")
    print(f"Final Lyapunov function value: {final_clf:.6e}")
    print(f"Converged: {final_clf < args.conv_tol}")

    table_path = args.output_dir / "iqlaw_table.tex"
    table_path.write_text(impulses.as_latex_table(clf_values) + "\n", encoding="utf-8")
    print(f"Wrote {table_path}")

    if n_impulses > 0:
        t = np.linspace(0.0, total_tof, 500)
        trajectory = impulses.to_trajectory(t)
        save_path = args.output_dir / "iqlaw_trajectory.pdf"
        impulses.plot_trajectory(t, save_path=str(save_path), show=False)
        print(f"Wrote {save_path}")

        target_trajectory = Trajectory(
            times=t,
            states=np.tile(np.asarray(meet, dtype=float), (t.size, 1)),
            state_type="mee",
        )
        elements_path = args.output_dir / "iqlaw_elements.pdf"
        plot_elements(
            trajectory,
            state_type="mee",
            target=target_trajectory,
            title=f"IQLaw: MEE elements (gamma={args.gamma:g})",
            save_path=elements_path,
        )
        print(f"Wrote {elements_path}")

        impulses_path = args.output_dir / "iqlaw_impulses.pdf"
        plot_impulse_stem(
            impulses,
            title=f"IQLaw: impulses (gamma={args.gamma:g})",
            save_path=impulses_path,
        )
        print(f"Wrote {impulses_path}")


if __name__ == "__main__":
    main()
