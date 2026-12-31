"""Canonical state helpers shared by guidance laws and simulators.

All state vectors use the canonical units of :mod:`ilf.nondim` (``mu = 1``,
length in ``LU``, time in ``TU``) unless a helper explicitly converts to or
from dimensional units.

State types
-----------
``"cartesian"``
    Cartesian state ``[x, y, z, vx, vy, vz]``.
``"kep"``
    Keplerian elements ``[a, e, i, raan, argp, nu]``.
``"mee"``
    Modified equinoctial elements ``[a, f, g, h, k, L]``.

Notes
-----
Element conversions preserve the input length unit: ``keplerian_to_mee`` in
:mod:`ilf.converters` does not rescale ``a``, so converting a dimensional
Keplerian state yields a dimensional MEE state and a canonical state yields a
canonical state.
"""

from collections.abc import Callable

import jax

from . import nondim as nd
from .converters import (
    cartesian_to_keplerian,
    cartesian_to_mee,
    keplerian_to_cartesian,
    keplerian_to_mee,
    mee_to_cartesian,
    mee_to_keplerian,
)
from .orbit import (
    propagate_lagrange_cart,
    propagate_lagrange_kep,
    propagate_lagrange_mee,
)

STATE_TYPES = ("cartesian", "kep", "mee")


def _validate_state_type(state_type: str) -> None:
    """Validate a state-type string."""
    if state_type not in STATE_TYPES:
        raise ValueError(
            f"Unknown state_type {state_type!r}; expected one of {STATE_TYPES}."
        )


def to_mee(state: jax.Array, state_type: str, mu: float = 1.0) -> jax.Array:
    """
    Convert a state to MEE.

    Parameters
    ----------
    state : jax.Array
        State vector in ``state_type`` units.
    state_type : {"cartesian", "kep", "mee"}
        Representation of ``state``.
    mu : float, optional
        Gravitational parameter matching the state units; only used for
        Cartesian inputs. Default is ``1.0`` (canonical).

    Returns
    -------
    jax.Array
        MEE state ``[a, f, g, h, k, L]`` in the same length unit as ``state``.
    """
    _validate_state_type(state_type)
    match state_type:
        case "cartesian":
            return cartesian_to_mee(state, mu)
        case "kep":
            # keplerian_to_mee does not rescale a; keeps input length unit.
            return keplerian_to_mee(state)
        case "mee":
            return state


def from_mee(mee: jax.Array, state_type: str, mu: float = 1.0) -> jax.Array:
    """
    Convert an MEE state to another state representation.

    Parameters
    ----------
    mee : jax.Array
        MEE state ``[a, f, g, h, k, L]``.
    state_type : {"cartesian", "kep", "mee"}
        Desired output representation.
    mu : float, optional
        Gravitational parameter matching the state units; only used for
        Cartesian outputs. Default is ``1.0`` (canonical).

    Returns
    -------
    jax.Array
        State in ``state_type`` in the same length unit as ``mee``.
    """
    _validate_state_type(state_type)
    match state_type:
        case "mee":
            return mee
        case "kep":
            return mee_to_keplerian(mee)
        case "cartesian":
            return mee_to_cartesian(mee, mu)


def to_cartesian(
    state: jax.Array, state_type: str, mu: float = 1.0
) -> jax.Array:
    """
    Convert a state to Cartesian coordinates.

    Parameters
    ----------
    state : jax.Array
        State vector in ``state_type`` units.
    state_type : {"cartesian", "kep", "mee"}
        Representation of ``state``.
    mu : float, optional
        Gravitational parameter matching the state units. Default is ``1.0``
        (canonical); use ``ilf.nondim.MU_EARTH`` for dimensional elements.

    Returns
    -------
    jax.Array
        Cartesian state ``[x, y, z, vx, vy, vz]``.
    """
    _validate_state_type(state_type)
    match state_type:
        case "cartesian":
            return state
        case "kep":
            return keplerian_to_cartesian(state, mu)
        case "mee":
            return mee_to_cartesian(state, mu)


def from_cartesian(
    cart: jax.Array, state_type: str, mu: float = 1.0
) -> jax.Array:
    """
    Convert a Cartesian state to another state representation.

    Parameters
    ----------
    cart : jax.Array
        Cartesian state ``[x, y, z, vx, vy, vz]``.
    state_type : {"cartesian", "kep", "mee"}
        Desired output representation.
    mu : float, optional
        Gravitational parameter matching the state units. Default is ``1.0``
        (canonical); use ``ilf.nondim.MU_EARTH`` for dimensional elements.

    Returns
    -------
    jax.Array
        State in ``state_type`` in the units implied by ``cart`` and ``mu``.
    """
    _validate_state_type(state_type)
    match state_type:
        case "cartesian":
            return cart
        case "kep":
            return cartesian_to_keplerian(cart, mu)
        case "mee":
            return cartesian_to_mee(cart, mu)


def apply_impulse(
    state: jax.Array,
    delta_v: jax.Array,
    state_type: str,
    mu: float = 1.0,
) -> jax.Array:
    """
    Apply an inertial delta-v impulse to a state.

    Parameters
    ----------
    state : jax.Array
        State vector in ``state_type`` units.
    delta_v : jax.Array
        Inertial velocity increment (same velocity units as ``state``).
    state_type : {"cartesian", "kep", "mee"}
        Representation of ``state`` and the returned state.
    mu : float, optional
        Gravitational parameter matching the state units. Default is ``1.0``
        (canonical).

    Returns
    -------
    jax.Array
        Post-impulse state in ``state_type``.
    """
    _validate_state_type(state_type)
    if state_type == "cartesian":
        return state.at[3:6].add(delta_v)

    cart = to_cartesian(state, state_type, mu)
    new_cart = cart.at[3:6].add(delta_v)
    return from_cartesian(new_cart, state_type, mu)


def nondimensionalize_state(state: jax.Array, state_type: str) -> jax.Array:
    """
    Convert a dimensional state to canonical units.

    Parameters
    ----------
    state : jax.Array
        Dimensional state (Cartesian ``m``, ``m/s`` or elements with ``a`` in
        metres and angles in radians).
    state_type : {"cartesian", "kep", "mee"}
        Representation of ``state``.

    Returns
    -------
    jax.Array
        State in canonical units (``a`` or position in ``LU``, velocity in
        ``LU/TU``, angles unchanged in radians).
    """
    _validate_state_type(state_type)
    if state_type == "cartesian":
        return nd.nondimensionalize_cartesian(state)
    return nd.nondimensionalize_elements(state)


def dimensionalize_state(state_nd: jax.Array, state_type: str) -> jax.Array:
    """
    Convert a canonical state to dimensional SI units.

    Parameters
    ----------
    state_nd : jax.Array
        Canonical state (``a`` or position in ``LU``, velocity in ``LU/TU``).
    state_type : {"cartesian", "kep", "mee"}
        Representation of ``state_nd``.

    Returns
    -------
    jax.Array
        Dimensional state (Cartesian ``m``, ``m/s`` or elements with ``a`` in
        metres and angles in radians).
    """
    _validate_state_type(state_type)
    if state_type == "cartesian":
        return nd.dimensionalize_cartesian(state_nd)
    return nd.dimensionalize_elements(state_nd)


def propagate_state(
    dt: float,
    state: jax.Array,
    state_type: str,
    *,
    cartesian_propagator: Callable[[float, jax.Array], jax.Array] | None = None,
) -> jax.Array:
    """
    Propagate a canonical state by ``dt`` canonical time units.

    By default this is the analytic two-body (Lagrange) propagator for
    ``state_type``. When ``cartesian_propagator`` is given, the state is
    converted to Cartesian, propagated by ``cartesian_propagator(dt, cart)``,
    and converted back to ``state_type``; this lets alternate dynamics (e.g.
    J2 propagation) reuse the same conversion path.

    Parameters
    ----------
    dt : float
        Time step in canonical time units (``TU``). May be negative.
    state : jax.Array
        Canonical state vector in ``state_type``.
    state_type : {"cartesian", "kep", "mee"}
        Representation of ``state``.
    cartesian_propagator : callable, optional
        Function ``(dt, cartesian_state) -> cartesian_state`` operating in
        canonical Cartesian coordinates. If omitted, analytic two-body
        propagation is used.

    Returns
    -------
    jax.Array
        Propagated canonical state in ``state_type``.
    """
    _validate_state_type(state_type)
    if cartesian_propagator is not None:
        cart0 = to_cartesian(state, state_type)
        cart_final = cartesian_propagator(dt, cart0)
        return from_cartesian(cart_final, state_type)

    match state_type:
        case "cartesian":
            return propagate_lagrange_cart(dt, state)
        case "kep":
            return propagate_lagrange_kep(dt, state)
        case "mee":
            return propagate_lagrange_mee(dt, state)


__all__ = [
    "STATE_TYPES",
    "apply_impulse",
    "dimensionalize_state",
    "from_cartesian",
    "from_mee",
    "nondimensionalize_state",
    "propagate_state",
    "to_cartesian",
    "to_mee",
]
