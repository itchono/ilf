"""Impulsive CCM (Cartesian) demo on the paper test case.

Converts the paper's Keplerian demonstration states to Cartesian coordinates,
runs ``ICCM`` on them, prints concise metrics, and saves a LaTeX impulse table
plus headless trajectory, orbital-element, and impulse-stem PDFs.
"""

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np

from ilf.converters import keplerian_to_cartesian
from ilf.guidance import ICCM
from ilf.nondim import MU_EARTH
from ilf.plotting import plot_elements, plot_impulse_stem
from ilf.sim import propagate_discrete_guidance
from ilf.trajectory import Trajectory

KEP0 = np.array([7164040.5518, 0.0019, 1.5079, 2.8765, 0.8909, 5.3923])
KEPT = np.array([6989199.3166, 0.0030, 1.5081, 2.6417, 2.1655, 1.8687])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Run the impulsive CCM (ICCM) demo on the paper test case and "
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

    cart0 = keplerian_to_cartesian(KEP0, MU_EARTH)
    cartt = keplerian_to_cartesian(KEPT, MU_EARTH)
    iccm = ICCM(
        params={
            "k": 10,
            "kp": 100,
            "wp": 1,
            "rp_min": 6878e3,
        },
        gamma=args.gamma,
    )

    impulses, clf_values = propagate_discrete_guidance(
        initial_state=cart0,
        target_state=cartt,
        guidance=iccm,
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

    table_path = args.output_dir / "iccm_table.tex"
    table_path.write_text(
        impulses.as_latex_table(clf_values) + "\n", encoding="utf-8"
    )
    print(f"Wrote {table_path}")

    if n_impulses > 0:
        t = np.linspace(0.0, total_tof, 500)
        trajectory = impulses.to_trajectory(t)
        save_path = args.output_dir / "iccm_trajectory.pdf"
        impulses.plot_trajectory(t, save_path=str(save_path), show=False)
        print(f"Wrote {save_path}")

        target_trajectory = Trajectory(
            times=t,
            states=np.tile(KEPT, (t.size, 1)),
            state_type="kep",
        )
        elements_path = args.output_dir / "iccm_elements.pdf"
        plot_elements(
            trajectory,
            state_type="kep",
            target=target_trajectory,
            title=f"ICCM: Keplerian elements (gamma={args.gamma:g})",
            save_path=elements_path,
        )
        print(f"Wrote {elements_path}")

        impulses_path = args.output_dir / "iccm_impulses.pdf"
        plot_impulse_stem(
            impulses,
            title=f"ICCM: impulses (gamma={args.gamma:g})",
            save_path=impulses_path,
        )
        print(f"Wrote {impulses_path}")


if __name__ == "__main__":
    main()
