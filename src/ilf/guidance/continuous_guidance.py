from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

import jax
import jax.numpy as jnp

from ..converters import rot_lvlh_inertial
from ..gve import gve_kep, gve_mee


@dataclass
class ContinuousGuidance(ABC):
    """
    Representing continuous guidance law for a low-thrust spacecraft.

    Assumes a control-Lyapunov function based guidance law.

    Assume that all operations are done in nondimensional units.

    Parameters are given dimensionally, but we run a nondimensionalization step before running any sim,
    this is done in the __post_init__ method of subclasses, must set the _is_dimensional guard
    to False after nondimensionalization.
    """

    params: dict[str, float]
    _is_dimensional: bool = True

    def __post_init__(self):
        """
        Post-initialization method to nondimensionalize parameters if they are given dimensionally.
        This method should be called after the dataclass is initialized.
        """
        if self._is_dimensional:
            self.nondimensionalize_params()
            self._is_dimensional = False

    @property
    @abstractmethod
    def state_type(self) -> Literal["cartesian", "kep", "mee"]:
        """
        The type of state representation used by the guidance law.

        Returns
        -------
        Literal["cartesian", "kep", "mee"]
            The state representation type.
        """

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

    @abstractmethod
    def nondimensionalize_params(self) -> None:
        """
        Nondimensionalize the parameters of the guidance law.

        This method should be implemented by subclasses to perform the necessary
        nondimensionalization of their specific parameters.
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
                return jnp.block([[jnp.zeros((3, 3))], [jnp.eye(3)]])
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
        return -jnp.linalg.norm(self.clf_gradient(state, target))

    def augment_target(self, state: jax.Array, target: jax.Array) -> jax.Array:
        """
        Augment the target state with additional information if needed.

        By default, don't do any augmentation. Subclasses can override this
        to get functionality such as phasing.

        Parameters
        ----------
        state : jax.Array
            The current state of the spacecraft.
        target : jax.Array
            The target state of the spacecraft.

        Returns
        -------
        jax.Array
            The augmented target state.
        """
        return target  # Default implementation does nothing; override in subclasses if needed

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
            The thrust direction vector (unit magnitude) in the **LVLH** frame (for GVE dynamics).
        """
        # augmentation
        target = self.augment_target(state, target)

        grad = self.clf_gradient(state, target)
        thrust_dir = -grad / (jnp.linalg.norm(grad) + 1e-12)  # avoid division by zero

        # apply conversions if needed
        if self.state_type == "kep" or self.state_type == "mee":
            # we are already in LVLH frame for GVE dynamics, so no conversion needed
            return thrust_dir
        elif self.state_type == "cartesian":
            # rotate from inertial frame to LVLH frame for GVE dynamics
            C_OI = rot_lvlh_inertial(state)
            return C_OI @ thrust_dir
