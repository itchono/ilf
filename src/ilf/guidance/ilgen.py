"""MEE-formulated Ilgen guidance law.

``IlgenDef`` defines the modified-equinoctial CLF used by both the continuous
:class:`ilf.guidance.laws.Ilgen` and discrete
:class:`ilf.guidance.laws.ImpIlgen` laws. Both use the MEE state
``[a, f, g, h, k, L]``; there is no Keplerian-form Ilgen implementation.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from ilf.nondim import LU


def _mee_eccentricity(f: jax.Array, g: jax.Array) -> jax.Array:
    """
    Compute eccentricity from modified equinoctial elements ``f`` and ``g``.

    The value is ``sqrt(f**2 + g**2)`` away from the origin.  At exact
    circularity (``f = g = 0``) the square root has an undefined derivative;
    mask the radicand there so the CLF value is exact and first/second
    derivatives stay finite.
    """
    e_sq = f**2 + g**2
    safe_e_sq = jnp.where(e_sq > 0, e_sq, 1.0)
    return jnp.where(e_sq > 0, jnp.sqrt(safe_e_sq), 0.0)


@dataclass
class IlgenDef:
    """
    Ilgen guidance law based on modified equinoctial elements.

    Uses the MEE state ``[a, f, g, h, k, L]`` with the CLF evaluated on the
    first five elements; true longitude ``L`` does not enter the CLF.  The
    eccentricity and periapsis radius are recovered from
    ``e = sqrt(f**2 + g**2)`` and ``rp = a * (1 - e)``.

    Params
    ------
    W: 5x5 SPD matrix
    kp: float
    wp: float
    rp_min: float

    """

    params: dict[str, float]

    @property
    def state_type(self) -> str:
        return "mee"

    def nondimensionalize_params(self):
        self.params["rp_min"] /= LU

    def clf(self, state: jax.Array, target: jax.Array) -> float:
        W = self.params["W"]
        delta = (state - target)[:5]

        V = 0.5 * delta.T @ W @ delta

        # evaluate periapsis penalty
        kp = self.params["kp"]
        rp_min = self.params["rp_min"]
        wp = self.params["wp"]

        a = state[0]
        e = _mee_eccentricity(state[1], state[2])
        rp = a * (1 - e)
        penalty = jnp.exp(kp * (1 - rp / rp_min))

        return (1 + wp * penalty) * V
