import numpy as np

from ilf.maneuvers import hohmann_transfer
from ilf.nondim import MU_EARTH
from ilf.sequence import ImpulseSequence


def test_impulse_sequence():
    starting_radius = 7000e3
    ending_radius = 10000e3

    r0 = np.array([starting_radius, 0, 0])
    v_circ = np.sqrt(MU_EARTH / np.linalg.norm(r0))
    v0 = np.array([0, v_circ, 0])

    T0 = (
        2 * np.pi * np.sqrt(starting_radius**3 / MU_EARTH)
    )  # orbital period of starting orbit

    # hohmann transfer
    impulse_times, impulse_dvs = hohmann_transfer(
        starting_radius, ending_radius, MU_EARTH
    )
    impulse_times += (
        T0 / 2
    )  # shift impulse times to be after one half orbit of starting orbit

    # modify impulse dvs to be in given coordinate system
    impulse_vals = np.array(
        [
            [0, -impulse_dvs[0], 0],
            [0, impulse_dvs[1], 0],
        ]
    )  # hack: we are half an orbit ahead, so everything is backwards

    seq = ImpulseSequence(r0, v0, impulse_times, impulse_vals, MU_EARTH)

    positions, velocities = seq.pos_vel_at_impulses

    expected_positions = np.array(
        [
            [-7.00000000e06, 6.86309549e-09, 0.00000000e00],
            [1.00000000e07, -3.21366388e-08, 0.00000000e00],
        ]
    )
    expected_velocities = np.array(
        [
            [-7.89589247e-12, -8.18484397e03, 0.00000000e00],
            [1.56781161e-11, 6.31348115e03, 0.00000000e00],
        ]
    )

    assert np.allclose(positions, expected_positions, rtol=1e-6, atol=1)
    assert np.allclose(velocities, expected_velocities, rtol=1e-6, atol=1)
