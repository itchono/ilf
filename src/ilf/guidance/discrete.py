from dataclasses import dataclass

import jax

from .continuous import ContinuousGuidance


@dataclass
class DiscreteGuidance(ContinuousGuidance):
    """
    Representing discrete guidance law for a low-thrust spacecraft.

    Assumes a control-Lyapunov function based guidance law.
    """

    def effectivity_scan_func(self, var: float) -> float:
        """
        Compute the instantaneous effectivity of the guidance law over
        the next orbit as a function of the time-like variable of the state.

        Cartesian: t
        Keplerian: true anomaly
        MEE: true longitude
        """

    def point_of_max_effectivity(self, state: jax.Array, target: jax.Array) -> float:
        """
        Compute the point of maximum effectivity of the guidance law over
        the next orbit as a function of the time-like variable of the state.

        Cartesian: t
        Keplerian: true anomaly
        MEE: true longitude
        """
