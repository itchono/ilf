import jax
import jax.numpy as jnp

from .converters import (
    cartesian_to_keplerian,
    cartesian_to_mee,
    keplerian_to_cartesian,
    mee_to_cartesian,
)

STUMP_EPS = 1e-5
ROOTFIND_TOL = 1e-9
ROOTFIND_MAXITER = 100


def stumpuff_s(z: float) -> float:
    """
    Stumpuff function for a scalar input z.

    S(z>0) = (sqrt(z) - sin(sqrt(z)))/z^(3/2)
    S(z<0) = (sinh(sqrt(-z)) - sqrt(-z))/(-z)^(3/2)
    S(z=0) = 1/6

    We use a Taylor expansion for small |z| to avoid numerical issues.
    """
    z_mag = jnp.abs(z)

    # define branches
    def branch_small(z):
        return 1 / 6 + z / 120 + z**2 / 5040

    def branch_positive(z):
        return (jnp.sqrt(z) - jnp.sin(jnp.sqrt(z))) / z ** (3 / 2)

    def branch_negative(z):
        return (jnp.sinh(jnp.sqrt(-z)) - jnp.sqrt(-z)) / (-z) ** (3 / 2)

    # use jax.lax.cond to select the appropriate branch
    return jax.lax.cond(
        z_mag < STUMP_EPS,
        branch_small,
        lambda z: jax.lax.cond(z > 0, branch_positive, branch_negative, z),
        z,
    )


def stumpuff_c(z: float) -> float:
    """
    Stumpuff function for a scalar input z.

    C(z>0) = (1 - cos(sqrt(z)))/z
    C(z<0) = (cosh(sqrt(-z)) - 1)/(-z)
    C(z=0) = 1/2

    We use a Taylor expansion for small |z| to avoid numerical issues.
    """
    z_mag = jnp.abs(z)

    # define branches
    def branch_small(z):
        return 1 / 2 + z / 24 + z**2 / 720

    def branch_positive(z):
        return (1 - jnp.cos(jnp.sqrt(z))) / z

    def branch_negative(z):
        return (jnp.cosh(jnp.sqrt(-z)) - 1) / (-z)

    # use jax.lax.cond to select the appropriate branch
    return jax.lax.cond(
        z_mag < STUMP_EPS,
        branch_small,
        lambda z: jax.lax.cond(z > 0, branch_positive, branch_negative, z),
        z,
    )


def universal_anomaly(dt: float, r0_vec: jax.Array, v0_vec: jax.Array):
    """
    Compute the universal anomaly at time t after given initial position r0 and velocity v0.

    Assume canonical units (mu = 1).

    """
    r0 = jnp.linalg.norm(r0_vec)
    alpha = 2 / r0 - (v0_vec @ v0_vec)
    vr0 = r0_vec @ v0_vec / r0

    # universal kepler equation algorithm
    chi_guess = jnp.abs(alpha) * dt

    # helper coefficients
    k0 = -dt
    k1 = r0
    k2c = r0 * vr0
    k3s = 1 - alpha * r0

    def func(chi):
        # function iterate for Newton's method
        z = alpha * chi**2
        c_z = stumpuff_c(z)
        s_z = stumpuff_s(z)

        return k0 + k1 * chi + k2c * chi**2 * c_z + k3s * chi**3 * s_z

    def func_deriv(chi):
        # derivative of the function for Newton's method
        z = alpha * chi**2
        c_z = stumpuff_c(z)
        s_z = stumpuff_s(z)

        return r0 + r0 * vr0 * chi * (1 - z * s_z) + (1 - alpha * r0) * chi**2 * c_z

    def while_loop_body(carry: tuple[float, int]):
        # Newton's method iteration
        chi, itercount = carry

        f_val = func(chi)
        f_deriv = func_deriv(chi)
        return chi - f_val / f_deriv, itercount + 1

    def while_cond(carry: tuple[float, int]):
        # Continue iterating until the newton step is small enough or we reach maxiters
        chi, itercount = carry
        f_val = func(chi)
        f_deriv = func_deriv(chi)

        not_converged = jnp.abs(f_val / f_deriv) > ROOTFIND_TOL
        not_max_iter = itercount < ROOTFIND_MAXITER
        return not_converged & not_max_iter

    # Use jax.lax.while_loop to perform the Newton's method iteration
    chi_final, _ = jax.lax.while_loop(while_cond, while_loop_body, (chi_guess, 0))
    return chi_final


def lagrange_coeffs(dt: float, r0_vec: jax.Array, v0_vec: jax.Array):
    """
    Compute the Lagrange coefficients f and g at time t after given initial position r0 and velocity v0.

    Assume canonical units (mu = 1).

    To run with dimensional units, use nondimensionalize_rv and dimensionalize_rv to convert to/from canonical units,
    and scale time by TU, i.e. dt_nd = dt / TU.
    """
    chi = universal_anomaly(dt, r0_vec, v0_vec)
    r0 = jnp.linalg.norm(r0_vec)
    alpha = 2 / r0 - (v0_vec @ v0_vec)
    z = alpha * chi**2
    c_z = stumpuff_c(z)
    s_z = stumpuff_s(z)

    f = 1 - chi**2 * c_z / r0
    g = dt - chi**3 * s_z

    r_final = f * r0_vec + g * v0_vec
    r = jnp.linalg.norm(r_final)

    f_dot = 1 / (r * r0) * chi * (z * s_z - 1)
    g_dot = 1 - chi**2 * c_z / r

    return f, f_dot, g, g_dot


@jax.jit
def propagate_lagrange(dt: float, r0_vec: jax.Array, v0_vec: jax.Array):
    """
    Propagate position and velocity vectors using Lagrange coefficients.

    Assume canonical units (mu = 1).

    To run with dimensional units, use nondimensionalize_rv and dimensionalize_rv to convert to/from canonical units,
    and scale time by TU, i.e. dt_nd = dt / TU.
    """
    f, f_dot, g, g_dot = lagrange_coeffs(dt, r0_vec, v0_vec)
    r_final = f * r0_vec + g * v0_vec
    v_final = f_dot * r0_vec + g_dot * v0_vec
    return r_final, v_final


@jax.jit
def propagate_lagrange_dim(dt: float, r0_vec: jax.Array, v0_vec: jax.Array, mu: float):
    """
    Propagate position and velocity vectors using Lagrange coefficients.

    This function handles dimensional units (m, m/s, s) by converting to canonical units,
    propagating, and then converting back to dimensional units.

    Note: uses different code for dimensionalization to accept other length scales.

    Parameters
    ----------
    dt : float
        Time step (s).
    r0_vec : Array
        Initial position vector (m).
    v0_vec : Array
        Initial velocity vector (m/s).

    Returns
    -------
    r_final : Array
        Final position vector (m).
    v_final : Array
        Final velocity vector (m/s).
    """
    LU = jnp.linalg.norm(r0_vec)  # Use the norm of initial position as the length unit
    TU = jnp.sqrt(LU**3 / mu)  # Compute the time unit

    r0_nd = r0_vec / LU
    v0_nd = v0_vec * TU / LU
    dt_nd = dt / TU  # convert to canonical time units

    r_final_nd, v_final_nd = propagate_lagrange(dt_nd, r0_nd, v0_nd)
    r_final = r_final_nd * LU
    v_final = v_final_nd * LU / TU

    return r_final, v_final


@jax.jit
def propagate_lagrange_cart(dt: float, state: jax.Array):
    """
    Propagate a non-dimensional 6-element Cartesian state vector using Lagrange coefficients.
    """
    r0_vec = state[:3]
    v0_vec = state[3:]

    r_final, v_final = propagate_lagrange(dt, r0_vec, v0_vec)
    return jnp.concatenate([r_final, v_final])


@jax.jit
def propagate_lagrange_kep(dt: float, state: jax.Array):
    """
    Propagate a non-dimensional 6-element Keplerian state vector using Lagrange coefficients.
    """
    cart0 = keplerian_to_cartesian(state, 1.0)
    r0_vec = cart0[:3]
    v0_vec = cart0[3:]
    r_final, v_final = propagate_lagrange(dt, r0_vec, v0_vec)
    return cartesian_to_keplerian(jnp.concatenate([r_final, v_final]), 1.0)


@jax.jit
def propagate_lagrange_mee(dt: float, state: jax.Array):
    """
    Propagate a non-dimensional 6-element MEE state vector using Lagrange coefficients.
    """
    cart0 = mee_to_cartesian(state, 1.0)
    r0_vec = cart0[:3]
    v0_vec = cart0[3:]
    r_final, v_final = propagate_lagrange(dt, r0_vec, v0_vec)
    return cartesian_to_mee(jnp.concatenate([r_final, v_final]), 1.0)


def time_since_periapsis(kep: jax.Array) -> float:
    """
    Compute the time since periapsis passage for a given set of Keplerian elements.

    Parameters
    ----------
    kep : np.ndarray
        Keplerian elements [a, e, i, Omega, omega, theta]

    Returns
    -------
    float
        Time since periapsis passage.

    """
    a, e, *_, theta = kep

    # compute mean motion
    n = jnp.sqrt(1 / a**3)

    # compute E
    E = 2 * jnp.arctan(jnp.tan(theta / 2) / jnp.sqrt((1 + e) / (1 - e)))
    # compute M
    M = E - e * jnp.sin(E)
    # compute time since periapsis
    return M / n


def sma_from_state(r_vec: jax.Array, v_vec: jax.Array) -> float:
    """
    Compute the semi-major axis from position and velocity vectors.

    Parameters
    ----------
    r_vec : jax.Array
        Position vector (LU).
    v_vec : jax.Array
        Velocity vector (LU/TU).

    Returns
    -------
    float
        Semi-major axis (LU).
    """
    r = jnp.linalg.norm(r_vec)
    v = jnp.linalg.norm(v_vec)
    return 1 / (2 / r - v**2)


def eccentricity_vec(r: jnp.ndarray, v: jnp.ndarray) -> jnp.ndarray:
    """Eccentricity vector, assuming mu = 1 (nondimensionalized)."""
    return jnp.cross(v, jnp.cross(r, v)) - r / jnp.linalg.norm(r)
