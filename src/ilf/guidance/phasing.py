"""Phasing helpers for impulsive Q-law rendezvous.

Functions in this module assume canonical nondimensional units (``mu = 1``,
lengths in LU, times in TU) unless noted. The Naasz target-SMA augmentation
follows the 2026-11-17 slides and the legacy ``miro`` ``aug_tg_for_phasing``
helper, with an explicit guard for the non-positive-base regime.
"""

import jax
import jax.numpy as jnp


def wrap_to_pi(angle: jax.Array | float) -> jax.Array | float:
    """
    Wrap angle(s) to the interval ``[-pi, pi)``.

    Parameters
    ----------
    angle : float or jax.Array
        Angle(s) in radians.

    Returns
    -------
    jax.Array or float
        Equivalent angle(s) wrapped to ``[-pi, pi)``.
    """
    return (angle + jnp.pi) % (2 * jnp.pi) - jnp.pi


def delta_angle(
    angle_a: jax.Array | float, angle_b: jax.Array | float
) -> jax.Array | float:
    """
    Signed wrapped angular difference ``angle_a - angle_b``.

    Parameters
    ----------
    angle_a : float or jax.Array
        First angle in radians.
    angle_b : float or jax.Array
        Second angle in radians.

    Returns
    -------
    jax.Array or float
        ``wrap_to_pi(angle_a - angle_b)`` in ``[-pi, pi)``.
    """
    return wrap_to_pi(angle_a - angle_b)


def naasz_target_sma(
    target_sma: jax.Array | float,
    phase_diff: jax.Array | float,
    k: float,
    *,
    min_base_fraction: float = 0.5,
) -> jax.Array | float:
    """
    Compute the Naasz phasing target semi-major axis.

    The formula is

    .. math::

        a^* = \\left(a_t^{-3/2} - k \\Delta L / \\sqrt{\\mu}\\right)^{-2/3},

    evaluated with canonical ``mu = 1``. ``Delta L`` is the wrapped chaser
    minus target true longitude, so a chaser that is ahead (``Delta L > 0``)
    is given a raised target SMA and slows down.

    The base of the outer power can become non-positive for extreme phase
    errors or gains. To keep the target SMA positive and bounded, the base is
    floored at ``min_base_fraction * a_t^{-3/2}``.

    Parameters
    ----------
    target_sma : float or jax.Array
        Target semi-major axis in canonical units (LU).
    phase_diff : float or jax.Array
        Wrapped true-longitude difference ``L_chaser - L_target`` (rad).
    k : float
        Phasing gain (dimensionless in canonical units; slides use 0.005).
    min_base_fraction : float, optional
        Floor on the base term as a fraction of ``target_sma ** (-3/2)``.
        Default is 0.5, which bounds ``a* <= a_t * 2**(2/3)``.

    Returns
    -------
    jax.Array or float
        Phased target semi-major axis in canonical units (LU), strictly
        positive.
    """
    a_t = jnp.asarray(target_sma)
    d_l = jnp.asarray(phase_diff)
    base = a_t ** (-3 / 2) - k * d_l
    base_floor = min_base_fraction * a_t ** (-3 / 2)
    base_safe = jnp.maximum(base, base_floor)
    return base_safe ** (-2 / 3)


def augment_target_naasz(
    chaser_mee: jax.Array,
    target_mee: jax.Array,
    k: float,
    *,
    min_base_fraction: float = 0.5,
) -> jax.Array:
    """
    Augment a target MEE state for Naasz phasing.

    The augmented target keeps the target's ``f, g, h, k`` elements, replaces
    the semi-major axis with the Naasz phasing target SMA, and sets the target
    true longitude to the chaser's true longitude (matching the legacy
    ``aug_tg_for_phasing`` convention).

    Parameters
    ----------
    chaser_mee : jax.Array
        Chaser modified equinoctial elements ``[a, f, g, h, k, L]`` in
        canonical units.
    target_mee : jax.Array
        Target modified equinoctial elements ``[a, f, g, h, k, L]`` in
        canonical units.
    k : float
        Phasing gain (dimensionless in canonical units; slides use 0.005).
    min_base_fraction : float, optional
        Passed to :func:`naasz_target_sma`.

    Returns
    -------
    jax.Array
        Augmented target MEE state ``[a_aug, f_tg, g_tg, h_tg, k_tg, L_ch]``.
    """
    d_l = delta_angle(chaser_mee[5], target_mee[5])
    a_aug = naasz_target_sma(
        target_mee[0], d_l, k, min_base_fraction=min_base_fraction
    )
    return jnp.array(
        [
            a_aug,
            target_mee[1],
            target_mee[2],
            target_mee[3],
            target_mee[4],
            chaser_mee[5],
        ]
    )
