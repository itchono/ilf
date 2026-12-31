from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax.tree_util import register_dataclass

from ilf.nondim import LU

from ..orbit import eccentricity_vec
from .continuous_guidance import ContinuousGuidance
from .discrete_guidance import DiscreteGuidance


@dataclass
class CCM(ContinuousGuidance):
    """
    CCM guidance law based on Cartesian state.

    Params
    ------
    k: float
    kp: float
    wp: float
    rp_min: float

    """

    @property
    def state_type(self) -> str:
        return "cartesian"

    def nondimensionalize_params(self):
        self.params["rp_min"] /= LU

    def ccm_base_clf(self, state: jax.Array, target: jax.Array) -> float:
        r_c = state[:3]
        rdot_c = state[3:6]

        r_t = target[:3]
        rdot_t = target[3:6]

        # compute 1. angular momentum and 2. Laplace vector
        h_c = jnp.cross(r_c, rdot_c)
        ecc_c = eccentricity_vec(r_c, rdot_c)

        h_t = jnp.cross(r_t, rdot_t)
        ecc_t = eccentricity_vec(r_t, rdot_t)
        k = self.params["k"]

        return (
            1 / 2 * k * jnp.linalg.norm(h_c - h_t) ** 2
            + 1 / 2 * jnp.linalg.norm(ecc_c - ecc_t) ** 2
        )

    def clf(self, state: jax.Array, target: jax.Array) -> float:
        # evaluate periapsis penalty
        kp = self.params["kp"]
        rp_min = self.params["rp_min"]
        wp = self.params["wp"]

        r_c = state[:3]
        rdot_c = state[3:6]
        h_c = jnp.cross(r_c, rdot_c)
        h_norm = jnp.linalg.norm(h_c)
        ecc = eccentricity_vec(r_c, rdot_c)
        ecc_norm = jnp.linalg.norm(ecc)

        # compute sma and ecc
        p = h_norm**2

        # Evaluate penalty
        rp = p / (1 + ecc_norm)
        penalty = jnp.exp(kp * (1 - rp / rp_min))

        return (1 + wp * penalty) * self.ccm_base_clf(state, target)


@dataclass
class ICCM(CCM, DiscreteGuidance):
    """
    ICCM guidance law based on Cartesian state.

    Params
    ------
    k: float
    kp: float
    wp: float
    rp_min: float

    """


register_dataclass(
    ICCM, data_fields=["params", "gamma"], meta_fields=["_is_dimensional"]
)
