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

from .converters import cartesian_to_mee
from .guidance import IQLaw
from .guidance.framework import DiscreteGuidance
from .guidance.phasing import wrap_to_pi
from .j2 import (
    J2_EARTH,
    R_BODY_ND,
    STATUS_MAX_STEPS,
    predict_target_state_secular_j2,
    propagate_j2,
    status_name,
)
from .maneuvers import (
    LambertTerminalPlan,
    apply_lambert_terminal,
    plan_lambert_rendezvous,
    plan_lambert_rendezvous_secular_j2,
)
from .nondim import (
    LU,
    MU_EARTH,
    TU,
    nondimensionalize_cartesian,
)
from .orbit import propagate_lagrange_cart, propagate_lagrange_dim
from .sim.rendezvous_sim import (
    _target_trajectory,
    _trajectory_times,
    propagate_discrete_guidance_rendezvous,
)
from .states import (
    STATE_TYPES,
    from_cartesian,
    from_mee,
    to_cartesian,
    to_mee,
)
from .trajectory import DiscreteResult

KEP0_CHASER = np.array([7164040.5518, 0.0019, 1.5079, 2.8765, 0.8909, 5.3923])
KEP0_TARGET = np.array([6989199.3166, 0.0030, 1.5081, 2.6417, 2.1655, 1.8687])

# Named dimensional Keplerian case presets [a(m), e, i(rad), raan(rad),
# argp(rad), nu(rad)] shared by the J2 fixed-target and J2 rendezvous study
# scripts. All cases keep periapsis safely above 6878 km.
J2_RENDEZVOUS_CASES: dict[str, dict[str, np.ndarray]] = {
    "paper": {
        "chaser": KEP0_CHASER,
        "target": KEP0_TARGET,
    },
    "strong50": {
        "chaser": np.array([7200e3, 0.02, 0.855211333, 0.9, 0.5, 5.0]),
        "target": np.array([7000e3, 0.01, 0.872664626, 0.6, 1.2, 1.5]),
    },
    "high70": {
        "chaser": np.array([7800e3, 0.03, 1.221730476, 2.0, 0.4, 3.0]),
        "target": np.array([7600e3, 0.04, 1.195550538, 2.3, 1.1, 0.8]),
    },
}

_DEFAULT_CHASER = tuple(float(value) for value in KEP0_CHASER)
_DEFAULT_TARGET = tuple(float(value) for value in KEP0_TARGET)


def get_j2_rendezvous_case(name: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Return copied dimensional Keplerian chaser and target states for a case.

    Parameters
    ----------
    name : {"paper", "strong50", "high70"}
        Named case preset from :data:`J2_RENDEZVOUS_CASES`.

    Returns
    -------
    chaser, target : numpy.ndarray
        Dimensional Keplerian states ``[a(m), e, i(rad), raan(rad),
        argp(rad), nu(rad)]``, copied so callers may mutate them safely.

    Raises
    ------
    ValueError
        If ``name`` is not a known preset.
    """
    try:
        spec = J2_RENDEZVOUS_CASES[name]
    except KeyError as exc:
        raise ValueError(
            f"Unknown J2 rendezvous case {name!r}; expected one of "
            f"{tuple(J2_RENDEZVOUS_CASES)}."
        ) from exc
    return (
        np.array(spec["chaser"], dtype=float, copy=True),
        np.array(spec["target"], dtype=float, copy=True),
    )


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
        Gravitational parameter in m^3/s^2. Earth-only: must equal
        :data:`ilf.nondim.MU_EARTH` (the IQLaw simulator and Lambert
        workflow use ILF Earth canonical scaling internally).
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
        if not np.isfinite(float(self.mu)) or not np.isclose(
            float(self.mu),
            float(MU_EARTH),
            rtol=1e-12,
            atol=0.0,
        ):
            raise ValueError(
                "RendezvousConfig.mu is Earth-only and must equal MU_EARTH."
            )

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


@dataclass(frozen=True)
class J2TerminalEvaluation:
    """
    Result of evaluating a terminal Lambert leg under two-body + J2 dynamics.

    Distances and velocities are reported in the units selected by
    ``units``: canonical (``LU``, ``LU/TU``, ``TU``) when ``"canonical"`` or
    SI Earth units (m, m/s, s) when ``"si"``. Angles are radians. All
    ``*_residual`` fields are dimensionless relative residuals.

    Attributes
    ----------
    status : str
        Aggregate status: ``"ok"`` when both propagations succeeded, else
        the most severe propagation failure name (e.g. ``"max_steps"``).
    success : bool
        True only when both chaser and target J2 propagations succeeded.
    propagation_status : str
        Alias of ``status`` for compatibility with simulator diagnostics.
    chaser_propagation_status, target_propagation_status : str
        Individual ``propagate_j2`` status names.
    units : {"canonical", "si"}
        Unit convention of the reported values.
    tof : float
        Terminal time of flight in the input units (``TU`` or s).
    j2 : float
        J2 coefficient used for propagation.
    final_separation : float
        Position separation between the actual J2 chaser arrival (after
        applying ``dv2``) and the actual J2 target final state; NaN on
        propagation failure.
    final_velocity_error : float
        Velocity error between the post-``dv2`` J2 chaser and actual target.
    final_phase_diff : float
        Wrapped true-longitude difference ``L_chaser - L_target`` at the
        final epoch in radians.
    target_prediction_error_pos, target_prediction_error_vel : float
        Absolute difference between the predicted target final state and the
        actual J2-propagated target final state.
    target_prediction_error_pos_rel, target_prediction_error_vel_rel : float
        The same prediction errors normalized by the actual target final
        state norm.
    chaser_j2_deviation_pos, chaser_j2_deviation_vel : float
        Deviation of the actual J2 chaser arrival (after ``dv1``, before
        ``dv2``) from the two-body Lambert-predicted arrival.
    chaser_j2_deviation_pos_rel, chaser_j2_deviation_vel_rel : float
        The same deviations normalized by the two-body arrival norm.
    lambert_position_residual, lambert_velocity_residual,
    lambert_final_velocity_match_residual : float
        Relative Lambert validation residuals. Taken from ``plan`` when
        supplied; otherwise computed from the two-body chaser transfer
        against the predicted target final state.
    chaser_final : np.ndarray | None
        Actual J2 chaser final Cartesian state after applying ``dv2``, or
        None on failure.
    target_final : np.ndarray | None
        Actual J2 target final Cartesian state, or None on failure.
    target_final_predicted : np.ndarray | None
        Predicted target final Cartesian state used for the prediction error.
    chaser_final_two_body : np.ndarray | None
        Two-body Lambert-predicted chaser arrival state (after ``dv1``,
        before ``dv2``).
    chaser_final_j2 : np.ndarray | None
        Actual J2 chaser arrival state before applying ``dv2``.
    chaser_n_steps, target_n_steps : int
        Solver steps taken by the chaser and target J2 propagations.
    chaser_n_rejected, target_n_rejected : int
        Rejected solver steps for each propagation.
    """

    status: str
    success: bool
    propagation_status: str
    chaser_propagation_status: str
    target_propagation_status: str
    units: str
    tof: float
    j2: float
    final_separation: float
    final_velocity_error: float
    final_phase_diff: float
    target_prediction_error_pos: float
    target_prediction_error_vel: float
    target_prediction_error_pos_rel: float
    target_prediction_error_vel_rel: float
    chaser_j2_deviation_pos: float
    chaser_j2_deviation_vel: float
    chaser_j2_deviation_pos_rel: float
    chaser_j2_deviation_vel_rel: float
    lambert_position_residual: float
    lambert_velocity_residual: float
    lambert_final_velocity_match_residual: float
    chaser_final: np.ndarray | None
    target_final: np.ndarray | None
    target_final_predicted: np.ndarray | None
    chaser_final_two_body: np.ndarray | None
    chaser_final_j2: np.ndarray | None
    chaser_n_steps: int
    target_n_steps: int
    chaser_n_rejected: int
    target_n_rejected: int


def evaluate_j2_terminal_rendezvous(
    chaser_state: np.ndarray | jnp.ndarray,
    target_state: np.ndarray | jnp.ndarray,
    dv1: np.ndarray | jnp.ndarray,
    dv2: np.ndarray | jnp.ndarray,
    tof: float,
    *,
    target_final_predicted: np.ndarray | jnp.ndarray | None = None,
    plan: LambertTerminalPlan | None = None,
    j2: float = J2_EARTH,
    r_body: float = R_BODY_ND,
    mu: float = 1.0,
    rtol: float = 1e-10,
    atol: float = 1e-10,
    max_steps: int = 8192,
    solver: str = "Tsit5",
    units: str = "canonical",
) -> J2TerminalEvaluation:
    """
    Evaluate a terminal Lambert leg with actual two-body + J2 propagation.

    Starting from the terminal-epoch chaser state, ``dv1`` is added and the
    chaser is propagated over ``tof`` with adaptive diffrax
    :func:`ilf.j2.propagate_j2`; ``dv2`` is then applied at arrival. The
    target is propagated over the same interval under two-body + J2. The
    helper reports the actual final separation/velocity error/phase
    difference, the target prediction error against a predicted final target
    state (or two-body prediction by default), the chaser's J2 deviation
    from the two-body Lambert-predicted arrival, and the Lambert validation
    residuals (from ``plan`` when supplied).

    Parameters
    ----------
    chaser_state : array-like, shape (6,)
        Chaser Cartesian state at the terminal epoch, before applying
        ``dv1``.
    target_state : array-like, shape (6,)
        Target Cartesian state at the terminal epoch.
    dv1 : array-like, shape (3,)
        First terminal impulse (applied to the chaser before propagation).
    dv2 : array-like, shape (3,)
        Final velocity-matching impulse applied at arrival.
    tof : float
        Terminal time of flight (``TU`` for canonical units, seconds for SI).
    target_final_predicted : array-like, shape (6,), optional
        Predicted target final Cartesian state for the prediction-error
        metric (e.g. from :func:`predict_target_state_secular_j2`). When
        omitted, the two-body Lagrange prediction from ``target_state`` is
        used.
    plan : LambertTerminalPlan, optional
        Planner result used to report its Lambert validation residuals.
        ``dv1``/``dv2``/``tof`` always come from the explicit arguments.
    j2 : float, optional
        J2 coefficient; ``0.0`` gives two-body propagation. Default is
        ``J2_EARTH``.
    r_body : float, optional
        Body equatorial radius in canonical length units. Default is
        ``R_EARTH / LU``.
    mu : float, optional
        Canonical gravitational parameter passed to :func:`propagate_j2`.
        Must be 1.0 for both unit conventions because the two-body reference
        propagator and ILF canonical scaling assume Earth ``mu = 1``. Default
        is 1.0.
    rtol, atol : float, optional
        Adaptive tolerances for the terminal J2 propagation. Default is
        1e-10 (intentionally tighter than the simulator default).
    max_steps : int, optional
        Maximum solver steps per propagation. Default is 8192.
    solver : {"Tsit5", "Dopri5", "Dopri8", "Bosh3"}, optional
        Diffrax explicit Runge-Kutta solver name. Default is ``"Tsit5"``.
    units : {"canonical", "si"}, optional
        Input/output unit convention. ``"canonical"`` uses ``LU``, ``LU/TU``,
        ``TU`` and ``mu=1``; ``"si"`` uses metres, metres per second, seconds
        with the ILF Earth scaling (:mod:`ilf.nondim`). Default is
        ``"canonical"``.

    Returns
    -------
    J2TerminalEvaluation
        Metrics in the selected units. On propagation failure the result is
        not silently valid: ``success`` is False, ``status`` is the failure
        name, and metric fields are NaN (state fields are None).

    Raises
    ------
    ValueError
        If inputs have invalid shapes/values, parameters are invalid, or
        ``mu != 1.0`` (both canonical and SI conventions).
    """
    if units not in ("canonical", "si"):
        raise ValueError("units must be 'canonical' or 'si'.")
    if not np.isfinite(float(tof)) or float(tof) < 0.0:
        raise ValueError(f"tof must be finite and non-negative, got {tof!r}")
    if rtol <= 0.0 or atol <= 0.0:
        raise ValueError("rtol and atol must be > 0")
    if max_steps < 1:
        raise ValueError("max_steps must be >= 1")
    if mu <= 0.0:
        raise ValueError("mu must be > 0")
    if abs(float(mu) - 1.0) > 1e-12:
        raise ValueError(
            "evaluate_j2_terminal_rendezvous uses ILF Earth canonical scaling "
            "and requires mu=1.0 (for both canonical and SI units)."
        )

    chaser_arr = np.asarray(chaser_state, dtype=float)
    target_arr = np.asarray(target_state, dtype=float)
    dv1_arr = np.asarray(dv1, dtype=float)
    dv2_arr = np.asarray(dv2, dtype=float)
    if chaser_arr.shape != (6,) or target_arr.shape != (6,):
        raise ValueError("chaser_state and target_state must be 6-vectors.")
    if dv1_arr.shape != (3,) or dv2_arr.shape != (3,):
        raise ValueError("dv1 and dv2 must be 3-vectors.")
    if not (
        np.all(np.isfinite(chaser_arr))
        and np.all(np.isfinite(target_arr))
        and np.all(np.isfinite(dv1_arr))
        and np.all(np.isfinite(dv2_arr))
    ):
        raise ValueError("States and impulses must be finite.")

    predicted_arr: np.ndarray | None = None
    if target_final_predicted is not None:
        predicted_arr = np.asarray(target_final_predicted, dtype=float)
        if predicted_arr.shape != (6,):
            raise ValueError("target_final_predicted must be a 6-vector.")
        if not np.all(np.isfinite(predicted_arr)):
            raise ValueError("target_final_predicted must be finite.")

    lu = float(LU)
    tu = float(TU)
    if units == "si":
        pos_scale = lu
        vel_scale = lu / tu
        chaser_c = np.asarray(nondimensionalize_cartesian(chaser_arr), dtype=float)
        target_c = np.asarray(nondimensionalize_cartesian(target_arr), dtype=float)
        dv1_c = dv1_arr * tu / lu
        dv2_c = dv2_arr * tu / lu
        tof_c = float(tof) / tu
        predicted_c = (
            None
            if predicted_arr is None
            else np.asarray(
                nondimensionalize_cartesian(predicted_arr), dtype=float
            )
        )
    else:
        pos_scale = 1.0
        vel_scale = 1.0
        chaser_c = chaser_arr
        target_c = target_arr
        dv1_c = dv1_arr
        dv2_c = dv2_arr
        tof_c = float(tof)
        predicted_c = predicted_arr

    chaser_post_dv1_c = chaser_c.copy()
    chaser_post_dv1_c[3:] += dv1_c

    # Two-body references for the predicted target final and Lambert chaser
    # arrival. These use analytic Lagrange propagation and are not the
    # actual J2 trajectory.
    if tof_c == 0.0:
        chaser_two_body_c = chaser_post_dv1_c.copy()
        if predicted_c is None:
            predicted_c = target_c.copy()
    else:
        chaser_two_body_c = np.asarray(
            propagate_lagrange_cart(
                tof_c, jnp.asarray(chaser_post_dv1_c)
            ),
            dtype=float,
        )
        if predicted_c is None:
            predicted_c = np.asarray(
                propagate_lagrange_cart(tof_c, jnp.asarray(target_c)),
                dtype=float,
            )

    chaser_result = propagate_j2(
        tof_c,
        jnp.asarray(chaser_post_dv1_c),
        j2=float(j2),
        mu=float(mu),
        r_body=float(r_body),
        rtol=float(rtol),
        atol=float(atol),
        max_steps=int(max_steps),
        solver=str(solver),
    )
    target_result = propagate_j2(
        tof_c,
        jnp.asarray(target_c),
        j2=float(j2),
        mu=float(mu),
        r_body=float(r_body),
        rtol=float(rtol),
        atol=float(atol),
        max_steps=int(max_steps),
        solver=str(solver),
    )
    chaser_ok = bool(chaser_result.success)
    target_ok = bool(target_result.success)
    chaser_status = chaser_result.status
    target_status = target_result.status
    chaser_n_steps = int(chaser_result.n_steps)
    target_n_steps = int(target_result.n_steps)
    chaser_n_rejected = int(chaser_result.n_rejected)
    target_n_rejected = int(target_result.n_rejected)

    if not (chaser_ok and target_ok):
        codes = [
            int(chaser_result.status_code),
            int(target_result.status_code),
        ]
        failure_codes = [code for code in codes if code >= STATUS_MAX_STEPS]
        status = (
            status_name(max(failure_codes)) if failure_codes else "solver_failed"
        )
        nan = float("nan")
        return J2TerminalEvaluation(
            status=status,
            success=False,
            propagation_status=status,
            chaser_propagation_status=chaser_status,
            target_propagation_status=target_status,
            units=units,
            tof=float(tof),
            j2=float(j2),
            final_separation=nan,
            final_velocity_error=nan,
            final_phase_diff=nan,
            target_prediction_error_pos=nan,
            target_prediction_error_vel=nan,
            target_prediction_error_pos_rel=nan,
            target_prediction_error_vel_rel=nan,
            chaser_j2_deviation_pos=nan,
            chaser_j2_deviation_vel=nan,
            chaser_j2_deviation_pos_rel=nan,
            chaser_j2_deviation_vel_rel=nan,
            lambert_position_residual=nan,
            lambert_velocity_residual=nan,
            lambert_final_velocity_match_residual=nan,
            chaser_final=None,
            target_final=None,
            target_final_predicted=None,
            chaser_final_two_body=None,
            chaser_final_j2=None,
            chaser_n_steps=chaser_n_steps,
            target_n_steps=target_n_steps,
            chaser_n_rejected=chaser_n_rejected,
            target_n_rejected=target_n_rejected,
        )

    chaser_j2_c = np.asarray(chaser_result.state, dtype=float)
    target_final_c = np.asarray(target_result.state, dtype=float)
    chaser_final_c = chaser_j2_c.copy()
    chaser_final_c[3:] += dv2_c

    final_separation_c = float(
        np.linalg.norm(chaser_final_c[:3] - target_final_c[:3])
    )
    final_velocity_error_c = float(
        np.linalg.norm(chaser_final_c[3:] - target_final_c[3:])
    )
    ch_mee = np.asarray(
        cartesian_to_mee(jnp.asarray(chaser_final_c), float(mu)), dtype=float
    )
    tg_mee = np.asarray(
        cartesian_to_mee(jnp.asarray(target_final_c), float(mu)), dtype=float
    )
    final_phase_diff = float(
        np.asarray(wrap_to_pi(ch_mee[5] - tg_mee[5]))
    )

    assert predicted_c is not None
    pred_pos_err_c = float(
        np.linalg.norm(predicted_c[:3] - target_final_c[:3])
    )
    pred_vel_err_c = float(
        np.linalg.norm(predicted_c[3:] - target_final_c[3:])
    )
    target_norm_pos = max(float(np.linalg.norm(target_final_c[:3])), 1e-30)
    target_norm_vel = max(float(np.linalg.norm(target_final_c[3:])), 1e-30)

    j2_dev_pos_c = float(
        np.linalg.norm(chaser_j2_c[:3] - chaser_two_body_c[:3])
    )
    j2_dev_vel_c = float(
        np.linalg.norm(chaser_j2_c[3:] - chaser_two_body_c[3:])
    )
    two_body_norm_pos = max(
        float(np.linalg.norm(chaser_two_body_c[:3])), 1e-30
    )
    two_body_norm_vel = max(
        float(np.linalg.norm(chaser_two_body_c[3:])), 1e-30
    )

    if plan is not None:
        lambert_pos_res = float(plan.position_residual)
        lambert_vel_res = float(plan.velocity_residual)
        lambert_final_vel_res = float(plan.final_velocity_match_residual)
    else:
        pred_norm_pos = max(float(np.linalg.norm(predicted_c[:3])), 1e-30)
        v2_implied = predicted_c[3:] - dv2_c
        v2_implied_norm = max(float(np.linalg.norm(v2_implied)), 1e-30)
        pred_norm_vel = max(float(np.linalg.norm(predicted_c[3:])), 1e-30)
        lambert_pos_res = float(
            np.linalg.norm(chaser_two_body_c[:3] - predicted_c[:3])
        ) / pred_norm_pos
        lambert_vel_res = float(
            np.linalg.norm(chaser_two_body_c[3:] - v2_implied)
        ) / v2_implied_norm
        lambert_final_vel_res = float(
            np.linalg.norm(
                (chaser_two_body_c[3:] + dv2_c) - predicted_c[3:]
            )
        ) / pred_norm_vel

    chaser_final_out = chaser_final_c.copy()
    chaser_final_out[:3] *= pos_scale
    chaser_final_out[3:] *= vel_scale
    target_final_out = target_final_c.copy()
    target_final_out[:3] *= pos_scale
    target_final_out[3:] *= vel_scale
    predicted_out = predicted_c.copy()
    predicted_out[:3] *= pos_scale
    predicted_out[3:] *= vel_scale
    chaser_two_body_out = chaser_two_body_c.copy()
    chaser_two_body_out[:3] *= pos_scale
    chaser_two_body_out[3:] *= vel_scale
    chaser_j2_out = chaser_j2_c.copy()
    chaser_j2_out[:3] *= pos_scale
    chaser_j2_out[3:] *= vel_scale

    return J2TerminalEvaluation(
        status="ok",
        success=True,
        propagation_status="ok",
        chaser_propagation_status=chaser_status,
        target_propagation_status=target_status,
        units=units,
        tof=float(tof),
        j2=float(j2),
        final_separation=final_separation_c * pos_scale,
        final_velocity_error=final_velocity_error_c * vel_scale,
        final_phase_diff=final_phase_diff,
        target_prediction_error_pos=pred_pos_err_c * pos_scale,
        target_prediction_error_vel=pred_vel_err_c * vel_scale,
        target_prediction_error_pos_rel=pred_pos_err_c / target_norm_pos,
        target_prediction_error_vel_rel=pred_vel_err_c / target_norm_vel,
        chaser_j2_deviation_pos=j2_dev_pos_c * pos_scale,
        chaser_j2_deviation_vel=j2_dev_vel_c * vel_scale,
        chaser_j2_deviation_pos_rel=j2_dev_pos_c / two_body_norm_pos,
        chaser_j2_deviation_vel_rel=j2_dev_vel_c / two_body_norm_vel,
        lambert_position_residual=lambert_pos_res,
        lambert_velocity_residual=lambert_vel_res,
        lambert_final_velocity_match_residual=lambert_final_vel_res,
        chaser_final=chaser_final_out,
        target_final=target_final_out,
        target_final_predicted=predicted_out,
        chaser_final_two_body=chaser_two_body_out,
        chaser_final_j2=chaser_j2_out,
        chaser_n_steps=chaser_n_steps,
        target_n_steps=target_n_steps,
        chaser_n_rejected=chaser_n_rejected,
        target_n_rejected=target_n_rejected,
    )


__all__ = [
    "J2_RENDEZVOUS_CASES",
    "KEP0_CHASER",
    "KEP0_TARGET",
    "J2TerminalEvaluation",
    "RendezvousConfig",
    "RendezvousResult",
    "assemble_stage",
    "evaluate_j2_terminal_rendezvous",
    "get_j2_rendezvous_case",
    "plan_lambert_rendezvous_secular_j2",
    "plan_terminal_stage",
    "predict_target_state_secular_j2",
    "run_iqlaw_stage",
    "run_rendezvous",
]
