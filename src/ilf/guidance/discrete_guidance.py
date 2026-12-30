from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
from jax.tree_util import register_dataclass
from matplotlib import pyplot as plt

from ..converters import (
    keplerian_to_cartesian,
    mee_to_cartesian,
    mee_to_keplerian,
    rot_inertial_lvlh,
)
from ..orbit import propagate_lagrange_cart, sma_from_state, time_since_periapsis
from ..utils.min_scalar import minimize_scalar_bounded
from .continuous_guidance import ContinuousGuidance


@dataclass
class DiscreteGuidance(ContinuousGuidance):
    """
    Representing discrete guidance law for a low-thrust spacecraft.

    Assumes a control-Lyapunov function based guidance law.

    All discrete laws implement an extra parameter `gamma` which is
    used to control stepsize (LM parameter for discrete step).
    """

    gamma: float = field(kw_only=True)

    def effectivity_scan_func(
        self, state: jax.Array, target: jax.Array, var: float
    ) -> float:
        """
        Compute the instantaneous effectivity of the guidance law over
        the next orbit as a function of the time-like variable of the state.

        Cartesian: t
        Keplerian: true anomaly
        MEE: true longitude
        """
        match self.state_type:
            case "cartesian":
                dt = var  # time from now
                propagated_state = propagate_lagrange_cart(dt, state)

            case "kep":
                theta = var  # true anomaly from now
                propagated_state = jnp.concatenate(
                    [state[:5], jnp.array([theta + state[6]])]
                )

            case "mee":
                truelong = var  # true longitude from now
                propagated_state = jnp.concatenate(
                    [state[:5], jnp.array([truelong + state[6]])]
                )

        return self.effectivity(propagated_state, target)

    def plot_effectivity_scan(
        self, state: jax.Array, target: jax.Array, num_points: int = 100
    ):
        plt.style.use("ilf.plotstyle")

        match self.state_type:
            case "cartesian":
                sma = sma_from_state(state[:3], state[3:6])
                period = 2 * jnp.pi * jnp.sqrt(sma**3)

                bounds = (0, period)

            case "kep" | "mee":
                bounds = (0, 2 * jnp.pi)

        scan_points = jnp.linspace(bounds[0], bounds[1], num_points)
        effectivity_values = jnp.array(
            [self.effectivity_scan_func(state, target, var) for var in scan_points]
        )

        best_pt = self.wait_for_max_effectivity(state, target)
        _, ax = plt.subplots(1, 1, figsize=(3.5, 2.5))
        ax.plot(scan_points, effectivity_values, label="Effectivity Scan")
        ax.axvline(best_pt, color="red", linestyle="--", label="Max Effectivity Point")
        ax.set_xlabel("Time-like Variable")
        ax.set_ylabel("Effectivity")
        ax.legend()
        plt.show()

    def wait_for_max_effectivity(self, state: jax.Array, target: jax.Array) -> float:
        """
        Compute the waiting time for maximum effectivity of the guidance law over
        the next orbit as a function of the time-like variable of the state.

        Cartesian: time from now (nondimensional)
        Keplerian: true anomaly from now
        MEE: true longitude from now
        """
        # we want to make it as NEGATIVE as possible!
        objective = lambda var: self.effectivity_scan_func(state, target, var)

        match self.state_type:
            case "cartesian":
                sma = sma_from_state(state[:3], state[3:6])
                period = 2 * jnp.pi * jnp.sqrt(sma**3)

                bounds = (0, period)

            case "kep" | "mee":
                bounds = (0, 2 * jnp.pi)

        xopt, _ = minimize_scalar_bounded(objective, bounds=bounds)
        return xopt

    def calculate_impulse(self, state: jax.Array, target: jax.Array) -> jax.Array:
        """
        Compute the impulse to apply at the current state to move towards the target state.

        Output is in inertial frame, regardless of state type.
        """
        # Target augmentation
        target = self.augment_target(state, target)

        grad_u = self.clf_gradient(state, target)
        hess_u = self.clf_hessian(state, target)

        # hessian lifting using LM parameter gamma
        clf_value = self.clf(state, target)
        hess_u_lifted = hess_u + self.gamma * clf_value * jnp.eye(3)

        # newton step
        impulse = -jnp.linalg.solve(hess_u_lifted, grad_u)

        # transform impulse to inertial frame, depending on state type
        if self.state_type == "cartesian":
            # impulse is already in inertial frame
            return impulse
        else:
            # rotate from LVLH frame (GVE) to inertial frame (dynamics)
            cart_state = (
                mee_to_cartesian(state, mu=1.0)
                if self.state_type == "mee"
                else keplerian_to_cartesian(state, mu=1.0)
            )

            C_IO = rot_inertial_lvlh(cart_state)
            return C_IO @ impulse

    def calculate_wait(self, state: jax.Array, target: jax.Array) -> float:
        """
        Compute the optimal waiting time before applying the next impulse.

        This is done by finding the point of maximum effectivity over the next orbit.
        """
        match self.state_type:
            case "cartesian":
                # variable is already dt from now
                return self.wait_for_max_effectivity(state, target)

            case "kep":
                # variable is true anomaly from now; need to convert to time using Kepler's equation
                t_now = time_since_periapsis(state)
                theta_wait = self.wait_for_max_effectivity(state, target)
                state_after_wait = state.at[6].set(state[6] + theta_wait)
                t_after_wait = time_since_periapsis(state_after_wait)
                period = 2 * jnp.pi * jnp.sqrt(state[0] ** 3)

                # modulo the wait time if it's negative
                return (t_after_wait - t_now) % period

            case "mee":
                # variable is true longitude from now; need to convert to time using Kepler's equation
                state_kep = mee_to_keplerian(state)
                t_now = time_since_periapsis(state_kep)
                truelong_wait = self.wait_for_max_effectivity(state, target)
                state_after_wait = state.at[6].set(state[6] + truelong_wait)
                state_after_wait_kep = mee_to_keplerian(state_after_wait)
                t_after_wait = time_since_periapsis(state_after_wait_kep)
                period = 2 * jnp.pi * jnp.sqrt(state_after_wait_kep[0] ** 3)

                # modulo the wait time if it's negative
                return (t_after_wait - t_now) % period


register_dataclass(
    DiscreteGuidance,
    data_fields=["params", "gamma"],
    meta_fields=["_is_dimensional"],
)
