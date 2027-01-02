from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
from matplotlib import pyplot as plt

from ..converters import (
    mee_to_keplerian,
    rot_inertial_lvlh,
    rot_lvlh_inertial,
)
from ..gve import gve_kep, gve_mee
from ..orbit import propagate_lagrange_cart, sma_from_state, time_since_periapsis
from ..plotting import FIG_SMALL, apply_style, finish_figure
from ..states import to_cartesian
from ..utils.min_scalar import minimize_scalar_bounded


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
                    [state[:5], jnp.array([theta + state[5]])]
                )

            case "mee":
                truelong = var  # true longitude from now
                propagated_state = jnp.concatenate(
                    [state[:5], jnp.array([truelong + state[5]])]
                )

        return self.effectivity(propagated_state, target)

    def plot_effectivity_scan(
        self,
        state: jax.Array,
        target: jax.Array,
        num_points: int = 100,
        save_path: str | Path | None = None,
        show: bool = False,
    ):
        """
        Plot effectivity over the next orbit and return the figure.

        Parameters
        ----------
        state : jax.Array
            Current canonical state.
        target : jax.Array
            Canonical target state.
        num_points : int, optional
            Number of scan samples. Default is 100.
        save_path : str or Path, optional
            If given, save the figure immediately (300 dpi, tight bounding
            box) and close it unless ``show=True``.
        show : bool, optional
            Show interactively when True. Default is False (headless).

        Returns
        -------
        matplotlib.figure.Figure
            The created figure.
        """
        apply_style()

        match self.state_type:
            case "cartesian":
                sma = sma_from_state(state[:3], state[3:6])
                period = 2 * jnp.pi * jnp.sqrt(sma**3)

                bounds = (0.0, period)
                varname = "Time from now (TU)"

            case "kep":
                bounds = (0.0, 2 * jnp.pi)
                varname = "True anomaly from now (rad)"

            case "mee":
                bounds = (0.0, 2 * jnp.pi)
                varname = "True longitude from now (rad)"

        scan_points = jnp.linspace(bounds[0], bounds[1], num_points)
        effectivity_values = jnp.array(
            [self.effectivity_scan_func(state, target, var) for var in scan_points]
        )

        best_pt = self.wait_for_max_effectivity(state, target)
        best_effectivity = self.effectivity_scan_func(state, target, best_pt)
        fig, ax = plt.subplots(1, 1, figsize=FIG_SMALL)
        ax.plot(scan_points, effectivity_values, label=r"$\dot{V}$")
        ax.plot(best_pt, best_effectivity, "kD", label=r"$\min_\mathrm{orbit} \dot{V}$")
        ax.axvline(best_pt, color="k", linestyle="--", alpha=0.5)
        # label line
        ax.text(
            best_pt + 0.1,
            best_effectivity
            + 0.5 * (effectivity_values.max() - effectivity_values.min()),
            rf"$\delta L = {best_pt:.2f}$ rad",
            alpha=0.5,
        )
        ax.set_xlabel(varname)
        ax.legend()
        if save_path is not None or show:
            finish_figure(fig, save_path=save_path, show=show)
        return fig

    def wait_for_max_effectivity(self, state: jax.Array, target: jax.Array) -> float:
        """
        Compute the waiting time for maximum effectivity of the guidance law over
        the next orbit as a function of the time-like variable of the state.

        Cartesian: time from now (nondimensional)
        Keplerian: true anomaly from now
        MEE: true longitude from now
        """
        # we want to make it as NEGATIVE as possible (effectivity is always negative)
        objective = lambda var: self.effectivity_scan_func(state, target, var)

        match self.state_type:
            case "cartesian":
                sma = sma_from_state(state[:3], state[3:6])
                period = 2 * jnp.pi * jnp.sqrt(sma**3)

                bounds = (0.0, period)

            case "kep" | "mee":
                bounds = (0.0, 2 * jnp.pi)

        xopt, _ = minimize_scalar_bounded(objective, bounds)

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

        # rotate from LVLH frame (GVE) to inertial frame (dynamics)
        cart_state = to_cartesian(state, self.state_type)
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
                state_after_wait = state.at[5].add(theta_wait)
                t_after_wait = time_since_periapsis(state_after_wait)
                period = 2 * jnp.pi * jnp.sqrt(state[0] ** 3)

                # modulo the wait time if it's negative
                return (t_after_wait - t_now) % period

            case "mee":
                # variable is true longitude from now; need to convert to time using Kepler's equation
                state_kep = mee_to_keplerian(state)
                t_now = time_since_periapsis(state_kep)
                truelong_wait = self.wait_for_max_effectivity(state, target)
                state_after_wait = state.at[5].add(truelong_wait)
                state_after_wait_kep = mee_to_keplerian(state_after_wait)
                t_after_wait = time_since_periapsis(state_after_wait_kep)
                period = 2 * jnp.pi * jnp.sqrt(state_after_wait_kep[0] ** 3)

                # modulo the wait time if it's negative
                return (t_after_wait - t_now) % period
