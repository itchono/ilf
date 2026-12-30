import jax
import jax.numpy as jnp
from jax.numpy import arctan, arctan2, cos, sin


@jax.jit
def mee_to_cartesian(mee: jax.Array, mu: float) -> jax.Array:
    """
    Convert modified equinoctial elements to Cartesian elements.

    Parameters
    ----------
    mee : jax.Array
        Modified equinoctial elements [a(m), f, g, h, k, L(rad)].
    mu : float
        Gravitational parameter of the central body;
        changing mu triggers a JIT recompile.

    Returns
    -------
    cart : jax.Array
        Cartesian elements [x, y, z, vx, vy, vz] (m and m/s).

    Notes
    -----
    Formulation from
    https://spsweb.fltops.jpl.nasa.gov/portaldataops/mpg/MPG_Docs/Source%20Docs/EquinoctalElements-modified.pdf

    """
    # unpack state vector
    a, f, g, h, k, L = mee

    # convert SMA and ecc to p
    p = a * (1 - f**2 - g**2)

    # shorthand quantities defined in the document
    al_sq = h**2 - k**2
    s_sq = 1 + h**2 + k**2
    q = 1 + f * cos(L) + g * sin(L)
    r = p / q

    # states
    pos_x = cos(L) + al_sq * cos(L) + 2 * h * k * sin(L)
    pos_y = sin(L) - al_sq * sin(L) + 2 * h * k * cos(L)
    pos_z = 2 * (h * sin(L) - k * cos(L))
    pos = r / s_sq * jnp.array([pos_x, pos_y, pos_z])

    vel_x = -(
        sin(L) + al_sq * sin(L) - 2 * h * k * cos(L) + g - 2 * f * h * k + al_sq * g
    )
    vel_y = -(
        -cos(L) + al_sq * cos(L) + 2 * h * k * sin(L) - f + 2 * g * h * k + al_sq * f
    )
    vel_z = 2 * (h * cos(L) + k * sin(L) + f * h + g * k)
    vel = jnp.sqrt(mu / p) / s_sq * jnp.array([vel_x, vel_y, vel_z])

    return jnp.concatenate([pos, vel])


def cartesian_to_mee(cart: jax.Array, mu: float) -> jax.Array:
    """
    Convert Cartesian elements to modified equinoctial elements.

    Parameters
    ----------
    cart : jax.Array
        Cartesian elements [x, y, z, vx, vy, vz] (m and m/s).
    mu : float
        Gravitational parameter of the central body.

    Returns
    -------
    mee : jax.Array
        Modified equinoctial elements [a(m), f, g, h, k, L(rad)].
    mu : float
        Gravitational parameter of the central body.

    Notes
    -----
    Transcribed from Fortran Astrodynamics Toolkit by jacobwilliams

    """
    pos = cart[0:3]
    vel = cart[3:6]
    rdv = pos @ vel
    rhat = pos / jnp.linalg.norm(pos, ord=2)
    rmag = jnp.linalg.norm(pos, ord=2)
    hvec = jnp.cross(pos, vel)
    hmag = jnp.linalg.norm(hvec, ord=2)
    hhat = hvec / hmag
    vhat = (rmag * vel - rdv * rhat) / hmag
    p = hmag**2 / mu
    k = hhat[0] / (1 + hhat[2])
    h = -hhat[1] / (1 + hhat[2])
    kk = k**2
    hh = h**2
    s2 = 1 + hh + kk
    tkh = 2 * k * h
    ecc = jnp.cross(vel, hvec) / mu - rhat
    fhat = jnp.array([1 - kk + hh, tkh, -2 * k])
    ghat = jnp.array([tkh, 1 + kk - hh, 2 * h])
    fhat = fhat / s2
    ghat = ghat / s2
    f = ecc @ fhat
    g = ecc @ ghat
    truelong = jnp.atan2(rhat[1] - vhat[0], rhat[0] + vhat[1])

    # convert a to p
    a = p / (1 - f**2 - g**2)

    return jnp.array([a, f, g, h, k, truelong])


@jax.jit
def keplerian_to_mee(kep: jax.Array) -> jax.Array:
    """
    Convert Keplerian elements to modified equinoctial elements.

    Parameters
    ----------
    kep : jax.Array
        Keplerian elements [a(m), e, i(rad), Omega(rad), omega(rad), theta(rad)].

    Returns
    -------
    mee : jax.Array
        Modified equinoctial elements [a(m), f, g, h, k, L(rad)].

    """
    a, e, i, raan, aop, theta = kep

    # compute the equinoctial elements
    f = e * cos(aop + raan)
    g = e * sin(aop + raan)
    h = jnp.tan(i / 2) * cos(raan)
    k = jnp.tan(i / 2) * sin(raan)
    truelong = aop + theta + raan

    return jnp.array([a, f, g, h, k, truelong])


@jax.jit
def mee_to_keplerian(mee: jax.Array) -> jax.Array:
    """
    Convert modified equinoctial elements to Keplerian elements.

    Parameters
    ----------
    mee : jax.Array
        Modified equinoctial elements [a(m), f, g, h, k, L(rad)].

    Returns
    -------
    kep : jax.Array
        Keplerian elements [a(m), e, i(rad), Omega(rad), omega(rad), theta(rad)].

    """
    a, f, g, h, k, truelong = mee

    # compute the Keplerian elements
    e = jnp.sqrt(f**2 + g**2)
    i = 2 * arctan(jnp.sqrt(h**2 + k**2))
    raan = arctan2(k, h)
    aop = arctan2(g * h - f * k, f * h + g * k)
    theta = truelong - aop - raan

    return jnp.array([a, e, i, raan, aop, theta])


@jax.jit
def cartesian_to_keplerian(cart: jax.Array, mu: float) -> jax.Array:
    """
    Convert Cartesian elements to Keplerian elements.

    Parameters
    ----------
    cart : jax.Array
        Cartesian elements [x, y, z, vx, vy, vz] (m and m/s).
    mu : float
        Gravitational parameter of the central body.

    Returns
    -------
    kep : jax.Array
        Keplerian elements [a(m), e, i(rad), Omega(rad), omega(rad), theta(rad)].

    """
    mee = cartesian_to_mee(cart, mu)
    return mee_to_keplerian(mee)


@jax.jit
def keplerian_to_cartesian(kep: jax.Array, mu: float) -> jax.Array:
    """
    Convert Keplerian elements to Cartesian elements.

    Parameters
    ----------
    kep : jax.Array
        Keplerian elements [a(m), e, i(rad), Omega(rad), omega(rad), theta(rad)].
    mu : float
        Gravitational parameter of the central body.

    Returns
    -------
    cart : jax.Array
        Cartesian elements [x, y, z, vx, vy, vz] (m and m/s).

    """
    mee = keplerian_to_mee(kep)
    return mee_to_cartesian(mee, mu)


@jax.jit
def rot_inertial_lvlh(y: jax.Array) -> jax.Array:
    """
    Generate the rotation matrix C_IO rotating vectors from the lvlh frame
    to the inertial frame.

    i.e. v_I = C_IO @ v_O

    Parameters
    ----------
    y : jax.Array
        Cartesian State vector [m, m/s]

    Returns
    -------
    C_IO : jax.Array
        Rotation matrix from LVLH to Inertial frame

    """
    pos = y[:3]
    vel = y[3:]

    e_r = pos / jnp.linalg.norm(pos)

    h = jnp.cross(pos, vel)
    e_h = h / jnp.linalg.norm(h)

    e_theta = jnp.cross(e_h, e_r)

    return jnp.column_stack((e_r, e_theta, e_h))


@jax.jit
def rot_lvlh_inertial(cart: jax.Array) -> jax.Array:
    """
    Generate the rotation matrix C_OI rotating vectors from the inertial frame
    to the lvlh frame.

    i.e. v_O = C_OI @ v_I

    Parameters
    ----------
    cart : jax.Array
        Cartesian State vector [m, m/s]

    Returns
    -------
    C_OI : jax.Array
        Rotation matrix from Inertial to LVLH frame

    """
    return rot_inertial_lvlh(cart).T
