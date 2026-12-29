import jax
import jax.numpy as jnp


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
        z_mag < 1e-5,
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
        z_mag < 1e-5,
        branch_small,
        lambda z: jax.lax.cond(z > 0, branch_positive, branch_negative, z),
        z,
    )


def universal_anomaly(dt: float, r0_vec: jax.Array, v0_vec: jax.Array, mu: float):
    """
    Compute the universal anomaly at time t after given initial position r0 and velocity v0.

    """
    r0 = jnp.linalg.norm(r0_vec)
    alpha = 2 / r0 - (v0_vec @ v0_vec) / mu
    vr0 = r0_vec @ v0_vec / r0

    # universal kepler equation algorithm
    chi_guess = jnp.sqrt(mu) * jnp.abs(alpha) * dt

    # helper coefficients
    k0 = -dt * jnp.sqrt(mu)
    k1 = r0
    k2c = r0 * vr0 / jnp.sqrt(mu)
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

        return (
            r0
            + r0 * vr0 / jnp.sqrt(mu) * chi * (1 - z * s_z)
            + (1 - alpha * r0) * chi**2 * c_z
        )

    def while_loop_body(chi):
        # Newton's method iteration
        f_val = func(chi)
        f_deriv = func_deriv(chi)
        return chi - f_val / f_deriv

    def while_cond(chi):
        # Continue iterating until the newton step is small enough
        f_val = func(chi)
        f_deriv = func_deriv(chi)
        return jnp.abs(f_val / f_deriv) > 1e-8

    # Use jax.lax.while_loop to perform the Newton's method iteration
    chi_final = jax.lax.while_loop(while_cond, while_loop_body, chi_guess)
    return chi_final


def lagrange_coeffs(dt: float, r0_vec: jax.Array, v0_vec: jax.Array, mu: float):
    """
    Compute the Lagrange coefficients f and g at time t after given initial position r0 and velocity v0.

    Assume canonical units (mu = 1).
    """
    chi = universal_anomaly(dt, r0_vec, v0_vec, mu)
    r0 = jnp.linalg.norm(r0_vec)
    alpha = 2 / r0 - (v0_vec @ v0_vec) / mu
    z = alpha * chi**2
    c_z = stumpuff_c(z)
    s_z = stumpuff_s(z)

    f = 1 - chi**2 * c_z / r0
    g = dt - chi**3 * s_z / jnp.sqrt(mu)

    r_final = f * r0_vec + g * v0_vec
    r = jnp.linalg.norm(r_final)

    f_dot = jnp.sqrt(mu) / (r * r0) * chi * (z * s_z - 1)
    g_dot = 1 - chi**2 * c_z / r

    return f, f_dot, g, g_dot
