import jax.numpy as jnp

LU = 6378.137e3  # m, earth radius
EARTH_MU = 3.986004418e14  # m^3/s^2, earth gravitational parameter
TU = jnp.sqrt(LU**3 / EARTH_MU)  # s, canonical time unit


def nondimensionalize_cartesian(cart: jnp.ndarray) -> jnp.ndarray:
    """
    Nondimensionalize Cartesian elements.

    Parameters
    ----------
    cart : Array
        Cartesian elements [x, y, z, vx, vy, vz] (m and m/s).

    Returns
    -------
    cart_nd : Array
        Nondimensionalized Cartesian elements [x, y, z, vx, vy, vz] (LU and LU/TU).
    """
    cart = jnp.asarray(cart)
    pos = cart[0:3] / LU
    vel = cart[3:6] * TU / LU
    return jnp.concatenate([pos, vel])


def dimensionalize_cartesian(cart_nd: jnp.ndarray) -> jnp.ndarray:
    """
    Dimensionalize Cartesian elements.

    Parameters
    ----------
    cart_nd : Array
        Nondimensionalized Cartesian elements [x, y, z, vx, vy, vz] (LU and LU/TU).

    Returns
    -------
    cart : Array
        Cartesian elements [x, y, z, vx, vy, vz] (m and m/s).
    """
    cart_nd = jnp.asarray(cart_nd)
    pos = cart_nd[0:3] * LU
    vel = cart_nd[3:6] * LU / TU
    return jnp.concatenate([pos, vel])


def nondimensionalize_elements(elements: jnp.ndarray) -> jnp.ndarray:
    """
    Nondimensionalize orbital elements (mee or kep).

    Parameters
    ----------
    elements : Array
        Orbital elements [a(m), ...]

    Returns
    -------
    elements_nd : Array
        Nondimensionalized orbital elements [a(LU), ...]
    """

    elements = jnp.asarray(elements)
    return elements.at[0].set(elements[0] / LU)


def dimensionalize_elements(elements_nd: jnp.ndarray) -> jnp.ndarray:
    """
    Dimensionalize orbital elements (mee or kep).

    Parameters
    ----------
    elements_nd : Array
        Nondimensionalized orbital elements [a(LU), ...]

    Returns
    -------
    elements : Array
        Orbital elements [a(m), ...]
    """

    elements_nd = jnp.asarray(elements_nd)
    return elements_nd.at[0].set(elements_nd[0] * LU)
