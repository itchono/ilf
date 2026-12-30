from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

import jax
import jax.numpy as jnp
from jax.tree_util import register_dataclass

from ..gve import gve_kep, gve_mee


@dataclass
class ContinuousGuidance(ABC):
    """
    Representing continuous guidance law for a low-thrust spacecraft.

    Assumes a control-Lyapunov function based guidance law.
    """

    params: dict[str, float]
    state_type: Literal["cartesian", "kep", "mee"]

    @abstractmethod
    def clf(self, state: jax.Array, target: jax.Array) -> float:
        """
        Compute the control Lyapunov function (CLF) value for the given state and target.

        Parameters
        ----------
        state : jax.Array
            The current state of the spacecraft.
        target : jax.Array
            The target state of the spacecraft.

        Returns
        -------
        float
            The value of the control Lyapunov function.
        """

    def _A_matrix(self, state: jax.Array) -> jax.Array:
        """
        Compute the A matrix for the given state based on the state type.

        Parameters
        ----------
        state : jax.Array
            The current state of the spacecraft.

        Returns
        -------
        jax.Array
            The A matrix corresponding to the state type.
        """
        match self.state_type:
            case "cartesian":
                # Cartesian: we want A.T @ g to return g[3:6]
                return jnp.block([[jnp.zeros(3, 3), jnp.eye(3)]])
            case "kep":
                # Use Gauss variational equations
                A, _ = gve_kep(state)
                # edit last row to be all zeros to remove coupling to true anomaly
                A = A.at[-1, :].set(0)
                return A
            case "mee":
                A, _ = gve_mee(state)
                A = A.at[-1, :].set(0)  # remove coupling to true longitude
                return A

    def clf_gradient(self, state: jax.Array, target: jax.Array) -> jax.Array:
        """
        Compute the gradient of the control Lyapunov function (CLF) with respect to the **control**.

        Parameters
        ----------
        state : jax.Array
            The current state of the spacecraft.
        target : jax.Array
            The target state of the spacecraft.

        Returns
        -------
        jax.Array
            The gradient of the control Lyapunov function with respect to the control.
        """
        A = self._A_matrix(state)

        # Compute the gradient of the CLF with respect to the state
        g = jax.grad(self.clf)(state, target)

        return A.T @ g

    def clf_hessian(self, state: jax.Array, target: jax.Array) -> jax.Array:
        """
        Compute the Hessian of the control Lyapunov function (CLF) with respect to the **control**.

        Parameters
        ----------
        state : jax.Array
            The current state of the spacecraft.
        target : jax.Array
            The target state of the spacecraft.

        Returns
        -------
        jax.Array
            The Hessian of the control Lyapunov function with respect to the control.
        """

        A = self._A_matrix(state)

        # Compute the Hessian of the CLF with respect to the state
        H = jax.hessian(self.clf)(state, target)

        return A.T @ H @ A

    def effectivity(self, state: jax.Array, target: jax.Array) -> float:
        """
        Compute the instantaneous effectivity of the guidance law.

        Parameters
        ----------
        state : jax.Array
            The current state of the spacecraft.
        target : jax.Array
            The target state of the spacecraft.

        Returns
        -------
        float
            The effectivity of the guidance law.
        """
        return jnp.linalg.norm(self.clf_gradient(state, target))

    def thrust_direction(self, state: jax.Array, target: jax.Array) -> jax.Array:
        """
        Compute the thrust direction based on the gradient of the control Lyapunov function (CLF).

        Parameters
        ----------
        state : jax.Array
            The current state of the spacecraft.
        target : jax.Array
            The target state of the spacecraft.

        Returns
        -------
        jax.Array
            The thrust direction vector (unit magnitude).
        """
        grad = self.clf_gradient(state, target)
        return -grad / (jnp.linalg.norm(grad) + 1e-12)  # avoid division by zero


register_dataclass(
    ContinuousGuidance, data_fields=["params"], meta_fields=["state_type"]
)
