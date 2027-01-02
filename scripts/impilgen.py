"""Impulsive Ilgen (MEE) demo on the paper test case.

Converts the paper's Keplerian demonstration states to modified equinoctial
elements, runs ``ImpIlgen`` on them, prints concise metrics, and saves a LaTeX
impulse table plus headless trajectory, orbital-element, and impulse-stem PDFs.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import jax.numpy as jnp
import numpy as np

from ilf.converters import keplerian_to_mee
from ilf.guidance import ImpIlgen
from ilf.plotting import plot_elements, plot_impulse_stem
from ilf.sim import propagate_discrete_guidance
from ilf.trajectory import Trajectory

KEP0 = np.array([7164040.5518, 0.0019, 1.5079, 2.8765, 0.8909, 5.3923])
KEPT = np.array([6989199.3166, 0.0030, 1.5081, 2.6417, 2.1655, 1.8687])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Run the impulsive Ilgen (MEE) demo on the paper test case and "
            "save trajectory, element, and impulse PDFs."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for the output PDF. Default: outputs/.",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=50.0,
        help="Discrete guidance LM parameter gamma. Default: 50.",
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
    return args


def main(argv: list[str] | None = None) -> None:
    """Run the demo, print metrics, and save the trajectory figure."""
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    mee0 = keplerian_to_mee(jnp.asarray(KEP0))
    meet = keplerian_to_mee(jnp.asarray(KEPT))

    impilgen = ImpIlgen(
        params={
            "W": np.diag([1.0, 1.0, 1.0, 1.0, 1.0]),
            "kp": 100.0,
            "wp": 1.0,
            "rp_min": 6878e3,
        },
        gamma=args.gamma,
    )

    impulses, clf_values = propagate_discrete_guidance(
        initial_state=mee0,
        target_state=meet,
        guidance=impilgen,
        conv_tol=args.conv_tol,
        max_steps=args.max_steps,
    )

    n_impulses = len(impulses)
    total_dv = float(impulses.total_dv) if n_impulses else 0.0
    total_tof = float(impulses.total_tof) if n_impulses else 0.0
    initial_clf = float(clf_values[0])
    final_clf = float(clf_values[-1])

    print(f"Impulses: {n_impulses}")
    print(f"Total delta-v: {total_dv:.2f} m/s")
    print(f"Total ToF: {total_tof:.2f} s ({total_tof / 3600.0:.3f} h)")
    print(f"Initial CLF: {initial_clf:.6e}")
    print(f"Final CLF: {final_clf:.6e}")
    print(f"Converged: {final_clf < args.conv_tol}")

    table_path = args.output_dir / "impilgen_table.tex"
    table_path.write_text(
        impulses.as_latex_table(clf_values) + "\n", encoding="utf-8"
    )
    print(f"Wrote {table_path}")

    if n_impulses > 0:
        t = np.linspace(0.0, total_tof, 500)
        trajectory = impulses.to_trajectory(t)
        save_path = args.output_dir / "impilgen_trajectory.pdf"
        impulses.plot_trajectory(t, save_path=str(save_path), show=False)
        print(f"Wrote {save_path}")

        target_trajectory = Trajectory(
            times=t,
            states=np.tile(np.asarray(meet, dtype=float), (t.size, 1)),
            state_type="mee",
        )
        elements_path = args.output_dir / "impilgen_elements.pdf"
        plot_elements(
            trajectory,
            state_type="mee",
            target=target_trajectory,
            title=f"ImpIlgen: MEE elements (gamma={args.gamma:g})",
            save_path=elements_path,
        )
        print(f"Wrote {elements_path}")

        impulses_path = args.output_dir / "impilgen_impulses.pdf"
        plot_impulse_stem(
            impulses,
            title=f"ImpIlgen: impulses (gamma={args.gamma:g})",
            save_path=impulses_path,
        )
        print(f"Wrote {impulses_path}")


if __name__ == "__main__":
    main()
