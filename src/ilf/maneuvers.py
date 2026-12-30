import numpy as np


def hohmann_transfer(r1: float, r2: float, mu: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute delta-v and impulse times for a Hohmann transfer between two circular orbits.

    Parameters
    ----------
    r1 : float
        Radius of the initial circular orbit (m).
    r2 : float
        Radius of the final circular orbit (m).
    mu : float
        Gravitational parameter of the central body (m^3/s^2).

    Returns
    -------
    times : np.ndarray
        Times of the impulses (s) (shape (2,)).
    delta_vs : np.ndarray
        Delta velocities for each impulse (m/s) (shape (2,)),
        in the velocity direction of the orbit at the impulse time.
    """
    v1 = np.sqrt(mu / np.linalg.norm(r1))
    v2 = np.sqrt(mu / np.linalg.norm(r2))

    a = (r1 + r2) / 2  # semi-major axis of the transfer orbit
    vp = np.sqrt(mu * (2 / r1 - 1 / a))  # velocity at periapsis
    va = np.sqrt(mu * (2 / r2 - 1 / a))  # velocity at apoapsis

    dv1 = vp - v1  # delta-v for the first impulse
    dv2 = v2 - va  # delta-v for the second impulse

    # time of flight for the transfer orbit
    tof = np.pi * np.sqrt(a**3 / mu)

    return np.array([0, tof]), np.array([dv1, dv2])
