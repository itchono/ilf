"""Reusable two-body impulsive Q-law rendezvous workflow.

The workflow is split into small stages so it can be reused outside the
paper-test-case script:

- :class:`RendezvousConfig` describes the mode and simulation parameters.
- :func:`run_iqlaw_stage` runs the moving-target discrete IQLaw simulation.
- :func:`plan_terminal_stage` plans the multi-revolution Lambert terminal
  maneuver over ``n_revs`` target revolutions.
- :func:`assemble_stage` merges the terminal maneuver and computes final
  rendezvous metrics.
- :func:`run_rendezvous` composes the stages for a configuration.

All public states and results use dimensional SI units (seconds, metres,
metres per second, radians) at the boundary, matching
:mod:`ilf.sim.rendezvous_sim` and :mod:`ilf.trajectory`.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp
import numpy as np

from .guidance import IQLaw
from .guidance.framework import DiscreteGuidance
from .guidance.phasing import wrap_to_pi
from .maneuvers import (
    LambertTerminalPlan,
    apply_lambert_terminal,
    plan_lambert_rendezvous,
)
from .nondim import MU_EARTH
from .orbit import propagate_lagrange_dim
from .sequence import ImpulseSequence
from .sim.rendezvous_sim import propagate_discrete_guidance_rendezvous
from .states import (
    STATE_TYPES,
    from_cartesian,
    from_mee,
    to_cartesian,
    to_mee,
)
from .trajectory import DiscreteResult, Trajectory

KEP0_CHASER = np.array([7164040.5518, 0.0019, 1.5079, 2.8765, 0.8909, 5.3923])
KEP0_TARGET = np.array([6989199.3166, 0.0030, 1.5081, 2.6417, 2.1655, 1.8687])

_DEFAULT_CHASER = tuple(float(value) for value in KEP0_CHASER)
_DEFAULT_TARGET = tuple(float(value) for value in KEP0_TARGET)


@dataclass(frozen=True)
class RendezvousConfig:
    """
    Configuration for a two-body impulsive Q-law rendezvous run.

    The rendezvous mode is defined by two booleans:

    - ``phasing_during_iqlaw=True, lambert_terminal=True``: ``"hybrid"``.
    - ``phasing_during_iqlaw=False, lambert_terminal=True``:
      ``"traditional"`` (Naasz phasing is disabled, so the effective phasing
      gain is zero).
    - ``phasing_during_iqlaw=True, lambert_terminal=False``: ``"direct"``.

    The default configuration is the paper test case in hybrid mode.

    Attributes
    ----------
    phasing_during_iqlaw : bool
        Whether Naasz target-SMA phasing is active during the IQLaw stage.
    lambert_terminal : bool
        Whether a multi-revolution Lambert terminal maneuver is appended.
    phasing_k : float
        Naasz phasing gain (dimensionless in canonical units).
    n_revs : int
        Target revolutions spanned by the Lambert terminal.
    gamma : float
        Discrete guidance LM parameter gamma.
    max_steps : int
        Maximum number of IQLaw impulses.
    conv_tol : float
        CLF convergence tolerance for the IQLaw stage.
    woe, kp, wp : float or tuple[float, ...]
        IQLaw weighting and proportional parameters. ``woe`` is a 5-vector.
    rp_min : float
        IQLaw minimum periapsis radius in metres.
    deadband : tuple[float, ...]
        IQLaw element deadband (5-vector).
    initial_chaser_state, initial_target_state : tuple[float, ...]
        Dimensional initial states in ``initial_state_type``.
    initial_state_type : {"cartesian", "kep", "mee"}
        State representation of the initial states. Default is ``"kep"`` for
        the paper test case.
    is_low_paths : tuple[bool, ...]
        Lambert path branches to attempt.
    trajectory_samples : int
        Number of chaser and target trajectory samples.
    mu : float
        Gravitational parameter in m^3/s^2 (default is Earth).
    """

    phasing_during_iqlaw: bool = True
    lambert_terminal: bool = True
    phasing_k: float = 0.005
    n_revs: int = 3
    gamma: float = 100.0
    max_steps: int = 50
    conv_tol: float = 1e-6
    woe: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0)
    kp: float = 100.0
    wp: float = 1.0
    rp_min: float = 6878e3
    deadband: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)
    initial_chaser_state: tuple[float, ...] = _DEFAULT_CHASER
    initial_target_state: tuple[float, ...] = _DEFAULT_TARGET
    initial_state_type: str = "kep"
    is_low_paths: tuple[bool, ...] = (True, False)
    trajectory_samples: int = 500
    mu: float = MU_EARTH

    def __post_init__(self) -> None:
        if not self.phasing_during_iqlaw and not self.lambert_terminal:
            raise ValueError(
                "Unsupported rendezvous mode: phasing_during_iqlaw and "
                "lambert_terminal cannot both be False."
            )
        if self.lambert_terminal and self.n_revs < 1:
            raise ValueError("n_revs must be >= 1 when lambert_terminal is True.")
        if self.max_steps < 1:
            raise ValueError("max_steps must be >= 1.")
        if self.trajectory_samples < 2:
            raise ValueError("trajectory_samples must be >= 2.")
        if self.initial_state_type not in STATE_TYPES:
            raise ValueError(
                f"Unknown initial_state_type {self.initial_state_type!r}; "
                f"expected one of {STATE_TYPES}."
            )
        if len(self.initial_chaser_state) != 6 or len(self.initial_target_state) != 6:
            raise ValueError("Initial states must be 6-vectors.")
        if len(self.woe) != 5 or len(self.deadband) != 5:
            raise ValueError("woe and deadband must be 5-vectors.")

    @property
    def mode(self) -> str:
        """Rendezvous mode name implied by the mode booleans."""
        if self.phasing_during_iqlaw and self.lambert_terminal:
            return "hybrid"
        if not self.phasing_during_iqlaw and self.lambert_terminal:
            return "traditional"
        return "direct"

    @property
    def effective_phasing_k(self) -> float:
        """Naasz phasing gain passed to the IQLaw stage."""
        return float(self.phasing_k) if self.phasing_during_iqlaw else 0.0

    @classmethod
    def from_mode(
        cls,
        mode: str,
        *,
        phasing_k: float = 0.005,
        n_revs: int = 3,
        gamma: float = 100.0,
        max_steps: int = 50,
        conv_tol: float = 1e-6,
        **kwargs: Any,
    ) -> RendezvousConfig:
        """
        Build a configuration from a mode name.

        Parameters
        ----------
        mode : {"hybrid", "traditional", "direct"}
            Rendezvous mode.
        phasing_k : float, optional
            Naasz phasing gain. Default is 0.005.
        n_revs : int, optional
            Target revolutions for the Lambert terminal. Default is 3.
        gamma : float, optional
            Discrete guidance LM parameter. Default is 100.
        max_steps : int, optional
            Maximum IQLaw impulses. Default is 50.
        conv_tol : float, optional
            CLF convergence tolerance. Default is 1e-6.
        **kwargs
            Additional :class:`RendezvousConfig` field overrides.

        Returns
        -------
        RendezvousConfig
            Configuration for the requested mode.

        Raises
        ------
        ValueError
            If ``mode`` is not recognized.
        """
        if mode == "hybrid":
            phasing_during_iqlaw, lambert_terminal = True, True
        elif mode == "traditional":
            phasing_during_iqlaw, lambert_terminal = False, True
        elif mode == "direct":
            phasing_during_iqlaw, lambert_terminal = True, False
        else:
            raise ValueError(
                f"Unknown rendezvous mode {mode!r}; expected 'hybrid', "
                "'traditional', or 'direct'."
            )
        return cls(
            phasing_during_iqlaw=phasing_during_iqlaw,
            lambert_terminal=lambert_terminal,
            phasing_k=phasing_k,
            n_revs=n_revs,
            gamma=gamma,
            max_steps=max_steps,
            conv_tol=conv_tol,
            **kwargs,
        )


class RendezvousResult(DiscreteResult):
    """
    Result container for a completed rendezvous workflow.

    Extends :class:`ilf.trajectory.DiscreteResult` with the IQLaw-stage
    result, the terminal Lambert plan when present, and the run configuration.
    The inherited ``metrics`` property describes the final merged sequence and
    trajectories; final rendezvous errors are also stored in ``extras`` under
    ``final_separation_m``, ``final_phase_diff_rad``, and
    ``final_velocity_error`` (SI/radian units).

    Parameters
    ----------
    sequence, trajectory, target_trajectory, clf_values, extras, metadata
        Passed to :class:`ilf.trajectory.DiscreteResult`.
    lambert_plan : LambertTerminalPlan, optional
        Selected terminal Lambert plan, or ``None`` for direct mode.
    iqlaw_result : DiscreteResult, optional
        Result of the IQLaw stage before any terminal maneuver.
    config : RendezvousConfig, optional
        Configuration that produced this result.
    """

    def __init__(
        self,
        sequence,
        trajectory,
        target_trajectory=None,
        clf_values=None,
        extras=None,
        metadata=None,
        *,
        lambert_plan: LambertTerminalPlan | None = None,
        iqlaw_result: DiscreteResult | None = None,
        config: RendezvousConfig | None = None,
    ) -> None:
        super().__init__(
            sequence=sequence,
            trajectory=trajectory,
            target_trajectory=target_trajectory,
            clf_values=clf_values,
            extras=extras,
            metadata=metadata,
        )
        self.lambert_plan = lambert_plan
        self.iqlaw_result = iqlaw_result
        self.config = config

    @property
    def mode(self) -> str | None:
        """Rendezvous mode name, if known."""
        if self.config is not None:
            return self.config.mode
        return self.metadata.get("mode")

    @property
    def plan(self) -> LambertTerminalPlan | None:
        """Alias for :attr:`lambert_plan`."""
        return self.lambert_plan

    @property
    def n_iqlaw(self) -> int:
        """Number of impulses in the IQLaw stage before the terminal."""
        if self.iqlaw_result is not None:
            return len(self.iqlaw_result.sequence)
        return int(self.metadata.get("n_iqlaw", 0))

    def _compute_final_errors(self) -> tuple[float, float, float]:
        """Return final separation, phase difference, and velocity error."""
        if self.target_trajectory is None:
            raise ValueError("Rendezvous result has no target trajectory.")
        mu = float(self.metadata.get("mu", MU_EARTH))
        chaser_final = self.trajectory.states[-1]
        target_final = self.target_trajectory.states[-1]
        separation = float(
            np.linalg.norm(chaser_final[:3] - target_final[:3])
        )
        velocity_error = float(
            np.linalg.norm(chaser_final[3:] - target_final[3:])
        )
        ch_mee = np.asarray(
            to_mee(jnp.asarray(chaser_final), "cartesian", mu=mu), dtype=float
        )
        tg_mee = np.asarray(
            to_mee(jnp.asarray(target_final), "cartesian", mu=mu), dtype=float
        )
        phase = float(np.asarray(wrap_to_pi(ch_mee[5] - tg_mee[5])))
        return separation, phase, velocity_error

    @property
    def final_separation_m(self) -> float:
        """Final chaser-target position separation in metres."""
        if "final_separation_m" in self.extras:
            return float(self.extras["final_separation_m"])
        return self._compute_final_errors()[0]

    @property
    def final_phase_diff_rad(self) -> float:
        """Final wrapped true-longitude difference in radians."""
        if "final_phase_diff_rad" in self.extras:
            return float(self.extras["final_phase_diff_rad"])
        return self._compute_final_errors()[1]

    @property
    def final_velocity_error(self) -> float:
        """Final chaser-target velocity error magnitude in m/s."""
        if "final_velocity_error" in self.extras:
            return float(self.extras["final_velocity_error"])
        return self._compute_final_errors()[2]


def _build_iqlaw_guidance(config: RendezvousConfig) -> IQLaw:
    """Build the IQLaw guidance law described by ``config``."""
    return IQLaw(
        params={
            "woe": np.asarray(config.woe, dtype=float),
            "kp": float(config.kp),
            "wp": float(config.wp),
            "rp_min": float(config.rp_min),
            "deadband": np.asarray(config.deadband, dtype=float),
        },
        gamma=float(config.gamma),
    )


def _convert_state_type(
    state: Any, source_type: str, target_type: str, mu: float
) -> jnp.ndarray:
    """Convert a state between representations in the same units."""
    arr = jnp.asarray(state, dtype=float)
    if source_type == target_type:
        return arr
    if target_type == "mee":
        return to_mee(arr, source_type, mu=mu)
    if source_type == "mee":
        return from_mee(arr, target_type, mu=mu)
    cart = to_cartesian(arr, source_type, mu=mu)
    return from_cartesian(cart, target_type, mu=mu)


def run_iqlaw_stage(
    guidance: DiscreteGuidance,
    initial_state: Any,
    target_state: Any,
    *,
    phasing_k: float = 0.0,
    conv_tol: float = 1e-6,
    max_steps: int = 50,
    trajectory_samples: int = 500,
) -> DiscreteResult:
    """
    Run the moving-target IQLaw stage.

    Parameters
    ----------
    guidance : DiscreteGuidance
        Nondimensional guidance law (IQLaw).
    initial_state, target_state : jax.Array
        Dimensional chaser and target states in the guidance law's
        ``state_type``.
    phasing_k : float, optional
        Naasz phasing gain; ``0.0`` disables phasing. Default is 0.0.
    conv_tol : float, optional
        CLF convergence tolerance. Default is 1e-6.
    max_steps : int, optional
        Maximum number of impulses. Default is 50.
    trajectory_samples : int, optional
        Number of trajectory samples. Default is 500.

    Returns
    -------
    DiscreteResult
        Result of :func:`ilf.sim.rendezvous_sim.propagate_discrete_guidance_rendezvous`.
    """
    return propagate_discrete_guidance_rendezvous(
        guidance,
        initial_state=initial_state,
        target_state=target_state,
        conv_tol=conv_tol,
        max_steps=max_steps,
        phasing_k=phasing_k,
        trajectory_samples=trajectory_samples,
    )


def plan_terminal_stage(
    iqlaw_result: DiscreteResult,
    target_state: Any | None = None,
    *,
    target_state_type: str = "mee",
    n_revs: int = 3,
    mu: float = MU_EARTH,
    revs_candidates: Sequence[int] | None = None,
    is_low_paths: Sequence[bool] = (True, False),
) -> LambertTerminalPlan:
    """
    Plan the multi-revolution Lambert terminal maneuver.

    The terminal transfer starts at the final IQLaw impulse epoch and lasts
    ``n_revs`` target periods, so the target returns near its epoch position
    at the final epoch. Lambert candidates are tried for the requested
    revolution counts and both path branches, and the valid minimum-delta-v
    plan is returned.

    Parameters
    ----------
    iqlaw_result : DiscreteResult
        Result of :func:`run_iqlaw_stage`.
    target_state : array-like, optional
        Initial target state in ``target_state_type``. When omitted, the first
        Cartesian state of ``iqlaw_result.target_trajectory`` is used.
    target_state_type : {"cartesian", "kep", "mee"}, optional
        Representation of ``target_state``. Default is ``"mee"``.
    n_revs : int, optional
        Number of target revolutions spanned by the terminal transfer.
        Default is 3.
    mu : float, optional
        Gravitational parameter. Default is :data:`ilf.nondim.MU_EARTH`.
    revs_candidates : sequence of int, optional
        Lambert revolution counts to try. Defaults to
        ``(max(n_revs - 1, 0), n_revs)``.
    is_low_paths : sequence of bool, optional
        Lambert path branches to try. Default is ``(True, False)``.

    Returns
    -------
    LambertTerminalPlan
        Validated terminal Lambert plan.

    Raises
    ------
    RuntimeError
        If the IQLaw stage produced no impulses.
    ValueError
        If ``n_revs < 1`` or no valid Lambert candidate exists.
    """
    if n_revs < 1:
        raise ValueError("n_revs must be >= 1 for the Lambert terminal stage.")
    sequence = iqlaw_result.sequence
    if len(sequence) == 0:
        raise RuntimeError(
            "IQLaw produced no impulses before the Lambert terminal; "
            "cannot plan a terminal rendezvous."
        )

    t_last = float(np.asarray(sequence.impulse_times, dtype=float)[-1])
    r_chaser_last, v_chaser_last = sequence.sample_trajectory(t_last)
    r_chaser_last = np.asarray(r_chaser_last, dtype=float)
    v_chaser_last = np.asarray(v_chaser_last, dtype=float)

    if target_state is not None:
        target_arr = jnp.asarray(target_state, dtype=float)
        target_cart = np.asarray(
            to_cartesian(target_arr, target_state_type, mu=mu), dtype=float
        )
        target_sma = float(np.asarray(to_mee(target_arr, target_state_type, mu=mu))[0])
    else:
        if iqlaw_result.target_trajectory is None:
            raise ValueError(
                "target_state is required when the IQLaw result has no target "
                "trajectory."
            )
        target_traj = iqlaw_result.target_trajectory
        target_cart = np.asarray(target_traj.states[0], dtype=float)
        target_sma = float(target_traj.to_mee().states[0, 0])

    r_target_last, v_target_last = propagate_lagrange_dim(
        t_last, target_cart[:3], target_cart[3:], mu
    )
    r_target_last = np.asarray(r_target_last, dtype=float)
    v_target_last = np.asarray(v_target_last, dtype=float)

    target_period = 2.0 * np.pi * np.sqrt(target_sma**3 / mu)
    tof = float(n_revs) * target_period
    if revs_candidates is None:
        revs_list = tuple(sorted({max(int(n_revs) - 1, 0), int(n_revs)}))
    else:
        revs_list = tuple(int(revs) for revs in revs_candidates)

    return plan_lambert_rendezvous(
        r_chaser_last,
        v_chaser_last,
        r_target_last,
        v_target_last,
        tof,
        mu=mu,
        revs_candidates=revs_list,
        is_low_paths=is_low_paths,
    )


def _trajectory_times(total_tof: float, trajectory_samples: int) -> np.ndarray:
    """Return sample epochs covering ``[0, total_tof]``."""
    if total_tof > 0.0:
        if trajectory_samples < 2:
            raise ValueError("trajectory_samples must be >= 2 for positive ToF.")
        return np.linspace(0.0, total_tof, int(trajectory_samples))
    return np.array([0.0], dtype=float)


def _target_trajectory(
    target_cart: np.ndarray, times: np.ndarray, mu: float
) -> Trajectory:
    """Propagate an initial Cartesian target state over ``times``."""
    target_sequence = ImpulseSequence(
        r0=jnp.asarray(target_cart[:3]),
        v0=jnp.asarray(target_cart[3:]),
        impulse_times=jnp.zeros((0,)),
        impulse_vals=jnp.zeros((0, 3)),
        mu=float(mu),
    )
    return target_sequence.to_trajectory(times=times)


def assemble_stage(
    iqlaw_result: DiscreteResult,
    lambert_plan: LambertTerminalPlan | None = None,
    *,
    target_state: Any | None = None,
    target_state_type: str = "mee",
    mu: float = MU_EARTH,
    trajectory_samples: int = 500,
    config: RendezvousConfig | None = None,
) -> RendezvousResult:
    """
    Merge an optional terminal Lambert plan and compute final metrics.

    When ``lambert_plan`` is given, the first terminal impulse is merged with
    the last IQLaw impulse and the velocity-matching impulse is appended using
    :func:`ilf.maneuvers.apply_lambert_terminal`. The final chaser and target
    trajectories are then sampled over the full time span and the final
    separation, phase difference, and velocity error are stored in ``extras``.

    Parameters
    ----------
    iqlaw_result : DiscreteResult
        Result of the IQLaw stage.
    lambert_plan : LambertTerminalPlan, optional
        Terminal Lambert plan. If ``None``, the IQLaw sequence is used as-is.
    target_state : array-like, optional
        Initial target state in ``target_state_type``. When omitted, the first
        Cartesian state of ``iqlaw_result.target_trajectory`` is used.
    target_state_type : {"cartesian", "kep", "mee"}, optional
        Representation of ``target_state``. Default is ``"mee"``.
    mu : float, optional
        Gravitational parameter. Default is :data:`ilf.nondim.MU_EARTH`.
    trajectory_samples : int, optional
        Number of samples in the final trajectories. Default is 500.
    config : RendezvousConfig, optional
        Configuration that produced the run, stored on the result.

    Returns
    -------
    RendezvousResult
        Assembled result with final sequence, trajectories, CLF values,
        diagnostics, plan, and metrics.
    """
    if lambert_plan is not None:
        sequence, clf_values = apply_lambert_terminal(
            iqlaw_result.sequence,
            iqlaw_result.clf_values,
            lambert_plan.dv1,
            lambert_plan.dv2,
            lambert_plan.tof,
        )
    else:
        sequence = iqlaw_result.sequence
        clf_values = np.asarray(iqlaw_result.clf_values, dtype=float)

    if target_state is not None:
        target_cart = np.asarray(
            to_cartesian(
                jnp.asarray(target_state, dtype=float),
                target_state_type,
                mu=mu,
            ),
            dtype=float,
        )
    else:
        if iqlaw_result.target_trajectory is None:
            raise ValueError(
                "target_state is required when the IQLaw result has no target "
                "trajectory."
            )
        target_cart = np.asarray(iqlaw_result.target_trajectory.states[0], dtype=float)

    total_tof = float(sequence.total_tof) if len(sequence) > 0 else 0.0
    times = _trajectory_times(total_tof, trajectory_samples)
    trajectory = sequence.to_trajectory(times=times)
    target_trajectory = _target_trajectory(target_cart, times, mu)

    chaser_final = trajectory.states[-1]
    target_final = target_trajectory.states[-1]
    final_separation_m = float(
        np.linalg.norm(chaser_final[:3] - target_final[:3])
    )
    final_velocity_error = float(
        np.linalg.norm(chaser_final[3:] - target_final[3:])
    )
    ch_mee_final = np.asarray(
        to_mee(jnp.asarray(chaser_final), "cartesian", mu=mu), dtype=float
    )
    tg_mee_final = np.asarray(
        to_mee(jnp.asarray(target_final), "cartesian", mu=mu), dtype=float
    )
    final_phase_diff_rad = float(
        np.asarray(wrap_to_pi(ch_mee_final[5] - tg_mee_final[5]))
    )

    extras = dict(iqlaw_result.extras)
    extras.update(
        {
            "final_separation_m": final_separation_m,
            "final_phase_diff_rad": final_phase_diff_rad,
            "final_velocity_error": final_velocity_error,
        }
    )

    n_iqlaw = int(iqlaw_result.extras.get("steps_executed", len(iqlaw_result.sequence)))
    metadata = dict(iqlaw_result.metadata)
    metadata.update(
        {
            "mode": config.mode if config is not None else metadata.get("mode"),
            "lambert_terminal": lambert_plan is not None,
            "n_iqlaw": n_iqlaw,
            "trajectory_samples": int(trajectory_samples),
            "mu": float(mu),
        }
    )
    if config is not None:
        metadata.update(
            {
                "phasing_during_iqlaw": config.phasing_during_iqlaw,
                "phasing_k": config.effective_phasing_k,
                "n_revs": int(config.n_revs),
                "max_steps": int(config.max_steps),
                "conv_tol": float(config.conv_tol),
            }
        )
    iqlaw_clf_array = np.asarray(iqlaw_result.clf_values, dtype=float)
    if "final_clf" in iqlaw_result.extras:
        metadata["iqlaw_final_clf"] = float(iqlaw_result.extras["final_clf"])
    elif iqlaw_clf_array.size > 0:
        metadata["iqlaw_final_clf"] = float(iqlaw_clf_array[-1])

    return RendezvousResult(
        sequence=sequence,
        trajectory=trajectory,
        target_trajectory=target_trajectory,
        clf_values=clf_values,
        extras=extras,
        metadata=metadata,
        lambert_plan=lambert_plan,
        iqlaw_result=iqlaw_result,
        config=config,
    )


def run_rendezvous(config: RendezvousConfig) -> RendezvousResult:
    """
    Run the full two-body IQLaw rendezvous workflow.

    Parameters
    ----------
    config : RendezvousConfig
        Rendezvous configuration (mode, phasing, terminal, and IQLaw
        parameters).

    Returns
    -------
    RendezvousResult
        Final result including stage outputs, Lambert plan, and metrics.
    """
    if not isinstance(config, RendezvousConfig):
        raise TypeError("config must be a RendezvousConfig.")

    guidance = _build_iqlaw_guidance(config)
    initial_state = _convert_state_type(
        config.initial_chaser_state,
        config.initial_state_type,
        guidance.state_type,
        config.mu,
    )
    target_state = _convert_state_type(
        config.initial_target_state,
        config.initial_state_type,
        guidance.state_type,
        config.mu,
    )

    iqlaw_result = run_iqlaw_stage(
        guidance,
        initial_state,
        target_state,
        phasing_k=config.effective_phasing_k,
        conv_tol=config.conv_tol,
        max_steps=config.max_steps,
        trajectory_samples=config.trajectory_samples,
    )

    lambert_plan = None
    if config.lambert_terminal:
        lambert_plan = plan_terminal_stage(
            iqlaw_result,
            target_state=target_state,
            target_state_type=guidance.state_type,
            n_revs=config.n_revs,
            mu=config.mu,
            is_low_paths=config.is_low_paths,
        )

    return assemble_stage(
        iqlaw_result,
        lambert_plan,
        target_state=target_state,
        target_state_type=guidance.state_type,
        mu=config.mu,
        trajectory_samples=config.trajectory_samples,
        config=config,
    )


__all__ = [
    "KEP0_CHASER",
    "KEP0_TARGET",
    "RendezvousConfig",
    "RendezvousResult",
    "assemble_stage",
    "plan_terminal_stage",
    "run_iqlaw_stage",
    "run_rendezvous",
]
