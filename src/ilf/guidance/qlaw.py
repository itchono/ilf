from dataclasses import dataclass

import jax
import jax.numpy as jnp

from ilf.nondim import LU


def oexx_mee_per_accel(mee_5: jax.Array) -> jax.Array:
    """
    Compute maximum achievable rates of change of
    modified equinoctial elements per unit acceleration.

    Uses a simplified approximate formulation for f and g.

    Parameters
    ----------
    mee_5: jax.Array
        Modified equinoctial elements in the form
        [a, f, g, h, k], which excludes true longitude.

    """
    a, f, g, h, k = mee_5

    # compute eccentricity and semi-latus rectum
    e = jnp.sqrt(f**2 + g**2)
    p = a * (1 - e**2)

    a_dot_max = 2 * a * jnp.sqrt(a) * jnp.sqrt((1 + e) / (1 - e))
    f_dot_max = 2 * jnp.sqrt(p)
    g_dot_max = 2 * jnp.sqrt(p)
    s_squared = 1 + h**2 + k**2
    h_dot_max = 1 / 2 * jnp.sqrt(p) * s_squared / (jnp.sqrt(1 - g**2) + f)
    k_dot_max = 1 / 2 * jnp.sqrt(p) * s_squared / (jnp.sqrt(1 - f**2) + g)

    return jnp.array([a_dot_max, f_dot_max, g_dot_max, h_dot_max, k_dot_max])


@jax.jit
def est_dv_go(xc: jax.Array, xt: jax.Array) -> jax.Array:
    """
    Estimate delta-v to go between two modified equinoctial states.

    Uses the maximum rates of change of the modified equinoctial elements per
    unit acceleration at the current and target states, averaged over the two
    proximity quotients.

    Ported from ``miro.guidance.qlaw.est_dv_go`` (same author).

    Parameters
    ----------
    xc : jax.Array
        Current state in modified equinoctial elements ``[a, f, g, h, k, L]``
        (canonical units; true longitude is ignored).
    xt : jax.Array
        Target state in modified equinoctial elements ``[a, f, g, h, k, L]``
        (canonical units; true longitude is ignored).

    Returns
    -------
    jax.Array
        Estimated delta-v to go in canonical velocity units (LU/TU).
    """
    oexx_c = oexx_mee_per_accel(xc[:5])
    oexx_t = oexx_mee_per_accel(xt[:5])
    c_est = jnp.linalg.norm((xc[:5] - xt[:5]) / oexx_c, ord=2)
    t_est = jnp.linalg.norm((xc[:5] - xt[:5]) / oexx_t, ord=2)

    return 3 / 2 * (c_est + t_est) / 2


@dataclass
class QLawDef:
    """
    Q-law based on modified equinoctial elements.

    Params
    ------
    woe: 5-vector
    wp: float
    rp_min: float
    kp: float
    deadband: 5-vector

    """

    params: dict[str, float]

    @property
    def state_type(self) -> str:
        return "mee"

    def nondimensionalize_params(self):
        self.params["rp_min"] /= LU

    def clf(self, state: jax.Array, target: jax.Array) -> jax.Array:
        """
        Proximity quotient candidate control-Lypaunov function
        for the Q-law, in terms of modified equinoctial elements.

        Main Features
        -------------
        - Deadband for w_oe to suppress chattering
        - Improved version of function for computing oexx

        """
        w_oe = self.params["woe"]
        wp = self.params["wp"]
        rp_min = self.params["rp_min"]
        kp = self.params["kp"]
        deadband = self.params["deadband"]

        # Compute difference between current and target states
        dx = state[:5] - target[:5]

        # Compute w_oe deadband
        w_oe = jnp.where(w_oe > 0, w_oe, 0.0) * jnp.where(
            jnp.abs(dx) > deadband, 1.0, 0.0
        )

        # Compute scaling
        s_a = jnp.sqrt(1 + ((state[0] - target[0]) / (3 * target[0])) ** 4)
        s_oe = jnp.array([s_a, 1, 1, 1, 1])

        # Evaluate penalty
        a, f, g = state[:3]
        rp = a * (1 - jnp.sqrt(f**2 + g**2))
        penalty = jnp.exp(kp * (1 - rp / rp_min))

        # Compute oexx
        oexx = oexx_mee_per_accel(state[:5])

        return (1 + wp * penalty) * jnp.sum(w_oe * s_oe * (dx / oexx) ** 2)
