"""Canonical J2 perturbation and secular rates.

All internal quantities use the ILF canonical units defined in
:mod:`ilf.nondim`: length unit ``LU = 6378.137 km`` (Earth equatorial
radius), time unit ``TU = sqrt(LU**3 / MU_EARTH)``, and gravitational
parameter ``mu = 1``. Earth's J2 oblateness coefficient and body radius are
kept as explicit constants so the formulas can be reused with another body or
scaling if desired.

The MEE/LVLH acceleration and secular Keplerian rates are adapted from
``hindsight/dynamics/j2.py`` (same author).
"""

import jax
import jax.numpy as jnp

from .nondim import LU

J2_EARTH = 1.08262668e-3
R_EARTH = 6378.137e3  # m, Earth equatorial radius
R_BODY_ND = R_EARTH / LU  # 1.0 in ILF canonical units


def j2_accel_cart(
    state_cart: jax.Array,
    mu: float = 1.0,
    j2: float = J2_EARTH,
    r_body: float = R_EARTH / LU,
) -> jax.Array:
    """
    J2 oblateness acceleration in canonical inertial Cartesian coordinates.

    Parameters
    ----------
    state_cart : jax.Array
        Canonical Cartesian state ``[x, y, z, vx, vy, vz]`` (position in
        ``LU``, velocity in ``LU/TU``; velocity is not used).
    mu : float, optional
        Canonical gravitational parameter. Default is 1.0.
    j2 : float, optional
        J2 coefficient; ``0.0`` disables the perturbation. Default is
        ``J2_EARTH``.
    r_body : float, optional
        Body equatorial radius in canonical length units. Default is
        ``R_EARTH / LU`` (= 1.0 for Earth with ILF units).

    Returns
    -------
    jax.Array
        Perturbing acceleration in canonical inertial coordinates
        (``LU/TU**2``).
    """
    r = state_cart[:3]
    r_vec = jnp.asarray(r)
    r_norm = jnp.linalg.norm(r_vec)
    z2_over_r2 = r_vec[2] ** 2 / r_norm**2
    factor = -1.5 * j2 * mu * r_body**2 / r_norm**5
    return factor * jnp.array(
        [
            r_vec[0] * (1.0 - 5.0 * z2_over_r2),
            r_vec[1] * (1.0 - 5.0 * z2_over_r2),
            r_vec[2] * (3.0 - 5.0 * z2_over_r2),
        ]
    )


def mee_j2_lvlh(
    state_mee: jax.Array,
    mu: float = 1.0,
    j2: float = J2_EARTH,
    r_body: float = R_EARTH / LU,
) -> jax.Array:
    """
    J2 perturbing acceleration in the LVLH frame from MEE.

    The components are ordered ``[radial, transverse, out-of-plane]``, matching
    ``ilf.converters.rot_inertial_lvlh`` columns ``(e_r, e_theta, e_h)``.

    Parameters
    ----------
    state_mee : jax.Array
        Canonical modified equinoctial elements ``[a, f, g, h, k, L]`` with
        semi-major axis in ``LU`` and angles in radians.
    mu : float, optional
        Canonical gravitational parameter. Default is 1.0.
    j2 : float, optional
        J2 coefficient; ``0.0`` disables the perturbation. Default is
        ``J2_EARTH``.
    r_body : float, optional
        Body equatorial radius in canonical length units. Default is
        ``R_EARTH / LU``.

    Returns
    -------
    jax.Array
        Perturbing acceleration in the LVLH frame (``LU/TU**2``).
    """
    a, f, g, h, k, L = state_mee

    p = a * (1.0 - f**2 - g**2)
    q = 1.0 + f * jnp.cos(L) + g * jnp.sin(L)
    r = p / q

    denominator = (1.0 + h**2 + k**2) ** 2
    prefactor = -mu * j2 * r_body**2 / r**4

    h_sin_k_cos = h * jnp.sin(L) - k * jnp.cos(L)
    h_cos_k_sin = h * jnp.cos(L) + k * jnp.sin(L)

    return prefactor * jnp.array(
        [
            1.5 * (1.0 - 12.0 * h_sin_k_cos**2 / denominator),
            12.0 * h_sin_k_cos * h_cos_k_sin / denominator,
            6.0 * (1.0 - h**2 - k**2) * h_sin_k_cos / denominator,
        ]
    )


def kep_secular_j2(
    state_kep: jax.Array,
    mu: float = 1.0,
    j2: float = J2_EARTH,
    r_body: float = R_EARTH / LU,
) -> jax.Array:
    """
    Secular J2 rates in Keplerian elements.

    Only the node (RAAN) and argument of periapsis rates are non-zero; the
    semi-major axis, eccentricity, inclination, and anomaly components are
    returned as zero. This is the standard doubly-averaged first-order J2
    secular model.

    Parameters
    ----------
    state_kep : jax.Array
        Canonical Keplerian elements ``[a, e, i, raan, argp, nu]`` with
        semi-major axis in ``LU`` and angles in radians.
    mu : float, optional
        Canonical gravitational parameter. Default is 1.0.
    j2 : float, optional
        J2 coefficient; ``0.0`` disables the perturbation. Default is
        ``J2_EARTH``.
    r_body : float, optional
        Body equatorial radius in canonical length units. Default is
        ``R_EARTH / LU``.

    Returns
    -------
    jax.Array
        Time derivatives ``[0, 0, 0, d_raan, d_argp, 0]`` in canonical
        element units (``1/TU`` for angles).
    """
    a, e, i = state_kep[:3]

    fac = j2 * r_body**2
    one_minus_e2_sq = (1.0 - e**2) ** 2

    d_raan = (
        -1.5 * fac * jnp.cos(i) / one_minus_e2_sq * jnp.sqrt(mu / a**7)
    )
    d_argp = (
        0.75
        * fac
        * (5.0 * jnp.cos(i) ** 2 - 1.0)
        / one_minus_e2_sq
        * jnp.sqrt(mu / a**7)
    )

    return jnp.array([0.0, 0.0, 0.0, d_raan, d_argp, 0.0])


def _cartesian_rhs(
    state_cart: jax.Array,
    mu: float = 1.0,
    j2: float = J2_EARTH,
    r_body: float = R_BODY_ND,
) -> jax.Array:
    """Two-body plus J2 Cartesian equations of motion (canonical units)."""
    r = state_cart[:3]
    v = state_cart[3:]
    r_norm = jnp.linalg.norm(r)
    accel = -mu * r / r_norm**3 + j2_accel_cart(
        state_cart, mu=mu, j2=j2, r_body=r_body
    )
    return jnp.concatenate([v, accel])


@jax.jit(static_argnames=("n_substeps",))
def propagate_rk4_j2(
    dt: float,
    state_cart: jax.Array,
    n_substeps: int = 64,
    j2: float = J2_EARTH,
    mu: float = 1.0,
    r_body: float = R_EARTH / LU,
) -> jax.Array:
    """
    Propagate a canonical Cartesian state under two-body + J2 with fixed-step RK4.

    Parameters
    ----------
    dt : float
        Propagation interval in canonical time units (``TU``).
    state_cart : jax.Array
        Canonical Cartesian state ``[x, y, z, vx, vy, vz]``.
    n_substeps : int, optional
        Number of equal RK4 substeps (static for JIT). Default is 64.
    j2 : float, optional
        J2 coefficient; ``0.0`` disables the perturbation. Default is
        ``J2_EARTH``.
    mu : float, optional
        Canonical gravitational parameter. Default is 1.0.
    r_body : float, optional
        Body equatorial radius in canonical length units. Default is
        ``R_EARTH / LU``.

    Returns
    -------
    jax.Array
        Propagated canonical Cartesian state.
    """
    if n_substeps < 1:
        raise ValueError("n_substeps must be >= 1")

    state_cart = jnp.asarray(state_cart)
    h = dt / n_substeps

    def rhs(state: jax.Array) -> jax.Array:
        return _cartesian_rhs(state, mu=mu, j2=j2, r_body=r_body)

    def rk4_step(state: jax.Array, _) -> tuple[jax.Array, None]:
        k1 = rhs(state)
        k2 = rhs(state + 0.5 * h * k1)
        k3 = rhs(state + 0.5 * h * k2)
        k4 = rhs(state + h * k3)
        return state + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), None

    state_final, _ = jax.lax.scan(rk4_step, state_cart, None, length=n_substeps)
    return state_final
