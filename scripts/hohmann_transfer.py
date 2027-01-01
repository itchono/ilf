"""Hohmann transfer demo with a headless 3D trajectory PDF."""

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np

from ilf.maneuvers import hohmann_transfer
from ilf.nondim import MU_EARTH
from ilf.sequence import ImpulseSequence


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Compute a two-impulse Hohmann transfer and save a LaTeX table "
            "plus a headless 3D trajectory PDF."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for the output table and PDF. Default: outputs/.",
    )
    parser.add_argument(
        "--r1-km",
        type=float,
        default=7000.0,
        help="Initial circular orbit radius in km. Default: 7000.",
    )
    parser.add_argument(
        "--r2-km",
        type=float,
        default=10000.0,
        help="Final circular orbit radius in km. Default: 10000.",
    )
    args = parser.parse_args(argv)
    if not (math.isfinite(args.r1_km) and math.isfinite(args.r2_km)):
        parser.error("--r1-km and --r2-km must be finite")
    if args.r1_km <= 0.0 or args.r2_km <= 0.0:
        parser.error("--r1-km and --r2-km must be > 0")
    return args


def main(argv: list[str] | None = None) -> None:
    """Run the Hohmann demo, print metrics, and write outputs."""
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    starting_radius = args.r1_km * 1e3
    ending_radius = args.r2_km * 1e3

    r0 = np.array([starting_radius, 0.0, 0.0])
    v_circ = np.sqrt(MU_EARTH / np.linalg.norm(r0))
    v0 = np.array([0.0, v_circ, 0.0])
    period0 = 2.0 * np.pi * np.sqrt(starting_radius**3 / MU_EARTH)
    periodf = 2.0 * np.pi * np.sqrt(ending_radius**3 / MU_EARTH)

    impulse_times, impulse_dvs = hohmann_transfer(
        starting_radius, ending_radius, MU_EARTH
    )
    impulse_vals = np.array(
        [
            [0.0, impulse_dvs[0], 0.0],
            [0.0, -impulse_dvs[1], 0.0],
        ]
    )
    times = np.linspace(-period0, impulse_times[1] + periodf, 200)
    sequence = ImpulseSequence(r0, v0, impulse_times, impulse_vals, MU_EARTH)

    print(f"Total delta-v: {float(np.sum(impulse_dvs)):.2f} m/s")
    print(
        "Impulses: "
        f"dv1={impulse_dvs[0]:.2f} m/s, dv2={impulse_dvs[1]:.2f} m/s"
    )
    table_path = args.output_dir / "hohmann_table.tex"
    table_path.write_text(sequence.as_latex_table() + "\n", encoding="utf-8")
    print(f"Wrote {table_path}")

    save_path = args.output_dir / "hohmann_trajectory.pdf"
    sequence.plot_trajectory(times, save_path=str(save_path), show=False)
    print(f"Wrote {save_path}")


if __name__ == "__main__":
    main()
