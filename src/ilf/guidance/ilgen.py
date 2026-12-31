from dataclasses import dataclass

import jax
import jax.numpy as jnp

from ilf.nondim import LU


@dataclass
class IlgenDef:
    """
    Ilgen guidance law based on Keplerian elements.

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
        return "kep"

    def nondimensionalize_params(self):
        self.params["rp_min"] /= LU

    def clf(self, state: jax.Array, target: jax.Array) -> float:
        W = self.params["W"]
        delta = (state - target)[:5]

        # jax.debug.breakpoint()
        V = 0.5 * delta.T @ W @ delta

        # evaluate periapsis penalty
        kp = self.params["kp"]
        rp_min = self.params["rp_min"]
        wp = self.params["wp"]

        a, e = state[0], state[1]
        rp = a * (1 - e)
        penalty = jnp.exp(kp * (1 - rp / rp_min))

        return (1 + wp * penalty) * V
