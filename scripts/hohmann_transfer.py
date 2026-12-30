import numpy as np

from ilf.maneuvers import hohmann_transfer
from ilf.nondim import MU_EARTH
from ilf.sequence import ImpulseSequence

starting_radius = 7000e3
ending_radius = 10000e3

r0 = np.array([starting_radius, 0, 0])
v_circ = np.sqrt(MU_EARTH / np.linalg.norm(r0))
v0 = np.array([0, v_circ, 0])
T0 = 2 * np.pi * np.sqrt(starting_radius**3 / MU_EARTH)  # period of starting orbit
Tf = 2 * np.pi * np.sqrt(ending_radius**3 / MU_EARTH)  # period of ending orbit

impulse_times, impulse_dvs = hohmann_transfer(starting_radius, ending_radius, MU_EARTH)

impulse_vals = np.array(
    [
        [0, impulse_dvs[0], 0],
        [0, -impulse_dvs[1], 0],
    ]
)

times = np.linspace(-T0, impulse_times[1] + Tf, 200)
seq = ImpulseSequence(r0, v0, impulse_times, impulse_vals, MU_EARTH)

seq.plot_trajectory(times)
