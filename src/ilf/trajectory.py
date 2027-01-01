"""Trajectory, metrics, and discrete-simulation result containers.

Public containers are SI-backed and hold NumPy arrays (no JAX arrays) at the
boundary. Trajectory times are in seconds, Cartesian states in metres and
metres per second, element states with ``a`` in metres and angles in radians,
and control histories in metres per second squared (LVLH by convention).
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np

from .converters import (
    cartesian_to_keplerian,
    cartesian_to_mee,
    keplerian_to_cartesian,
    keplerian_to_mee,
    mee_to_cartesian,
    mee_to_keplerian,
)
from .nondim import MU_EARTH
from .states import STATE_TYPES

if TYPE_CHECKING:
    from .sequence import ImpulseSequence

_KEP_KEYS = ("a", "e", "i", "raan", "argp", "nu")
_MEE_KEYS = ("a", "f", "g", "h", "k", "L")


def _public_value(value: Any) -> Any:
    """Recursively copy arrays and convert JAX arrays to NumPy arrays."""
    if isinstance(value, jax.Array):
        return np.array(np.asarray(value), copy=True)
    if isinstance(value, np.ndarray):
        return np.array(value, copy=True)
    if isinstance(value, Mapping):
        return {key: _public_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_public_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_public_value(item) for item in value)
    return value


def _copy_mapping(mapping: Mapping[str, Any] | None, name: str) -> dict[str, Any]:
    """Validate and copy a metadata/extras mapping."""
    if mapping is None:
        return {}
    if not isinstance(mapping, Mapping):
        raise TypeError(f"{name} must be a mapping or None.")
    return {key: _public_value(value) for key, value in mapping.items()}


def _convert_state_array(
    states: np.ndarray, source: str, target: str
) -> np.ndarray:
    """Convert an array of SI states from ``source`` to ``target`` type."""
    if source == target:
        return states.copy()

    states_jax = jnp.asarray(states)
    if source == "cartesian" and target == "mee":
        out = jax.vmap(lambda s: cartesian_to_mee(s, MU_EARTH))(states_jax)
    elif source == "cartesian" and target == "kep":
        out = jax.vmap(lambda s: cartesian_to_keplerian(s, MU_EARTH))(states_jax)
    elif source == "mee" and target == "cartesian":
        out = jax.vmap(lambda s: mee_to_cartesian(s, MU_EARTH))(states_jax)
    elif source == "mee" and target == "kep":
        out = jax.vmap(mee_to_keplerian)(states_jax)
    elif source == "kep" and target == "cartesian":
        out = jax.vmap(lambda s: keplerian_to_cartesian(s, MU_EARTH))(states_jax)
    else:  # source == "kep" and target == "mee"
        out = jax.vmap(keplerian_to_mee)(states_jax)
    return np.asarray(out, dtype=float)


class Trajectory:
    """
    Time history of spacecraft states in SI units.

    Parameters
    ----------
    times : array-like, shape (N,)
        Sample epochs in seconds, finite and non-decreasing.
    states : array-like, shape (N, 6)
        State history in ``state_type``. Cartesian states are ``[x, y, z, vx,
        vy, vz]`` in m and m/s; Keplerian/MEE states have ``a`` in m and
        angles in radians.
    state_type : {"cartesian", "kep", "mee"}, optional
        Representation of ``states``. Default is ``"cartesian"``.
    controls : array-like, shape (N, 3), optional
        Control history in SI units (e.g. LVLH acceleration in m/s^2).
    control_type : str, optional
        Label describing ``controls`` (e.g. ``"accel_lvlh"``). Default is
        ``"none"``.
    metadata : mapping, optional
        Extra descriptive information (e.g. guidance parameters). Stored as a
        copied dict; JAX arrays are converted to NumPy arrays.

    Attributes
    ----------
    times : np.ndarray
        Sample epochs in seconds.
    states : np.ndarray
        State history in ``state_type`` (SI).
    state_type : str
        State representation.
    controls : np.ndarray | None
        Control history in SI units, if provided.
    control_type : str
        Control label.
    metadata : dict
        Copied metadata.
    """

    def __init__(
        self,
        times: Any,
        states: Any,
        state_type: str = "cartesian",
        controls: Any = None,
        control_type: str = "none",
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        if state_type not in STATE_TYPES:
            raise ValueError(
                f"Unknown state_type {state_type!r}; expected one of {STATE_TYPES}."
            )
        if not isinstance(control_type, str):
            raise TypeError("control_type must be a string.")

        times_arr = np.array(times, dtype=float, copy=True)
        if times_arr.ndim != 1:
            raise ValueError("times must be a 1D array.")
        if times_arr.size == 0:
            raise ValueError("Trajectory requires at least one sample.")
        if not np.all(np.isfinite(times_arr)):
            raise ValueError("times must be finite.")
        if np.any(np.diff(times_arr) < 0.0):
            raise ValueError("times must be non-decreasing.")

        states_arr = np.array(states, dtype=float, copy=True)
        if states_arr.ndim != 2 or states_arr.shape[1] != 6:
            raise ValueError("states must have shape (N, 6).")
        if states_arr.shape[0] != times_arr.shape[0]:
            raise ValueError("times and states must have the same length.")
        if not np.all(np.isfinite(states_arr)):
            raise ValueError("states must be finite.")

        controls_arr: np.ndarray | None
        if controls is None:
            controls_arr = None
        else:
            controls_arr = np.array(controls, dtype=float, copy=True)
            if controls_arr.ndim != 2 or controls_arr.shape[1] != 3:
                raise ValueError("controls must have shape (N, 3).")
            if controls_arr.shape[0] != times_arr.shape[0]:
                raise ValueError("controls must have the same length as times.")
            if not np.all(np.isfinite(controls_arr)):
                raise ValueError("controls must be finite.")

        self.times = times_arr
        self.states = states_arr
        self.state_type = state_type
        self.controls = controls_arr
        self.control_type = control_type
        self.metadata = _copy_mapping(metadata, "metadata")

    def __len__(self) -> int:
        return int(self.times.shape[0])

    @property
    def total_tof(self) -> float:
        """Total time span of the trajectory in seconds."""
        return float(self.times[-1] - self.times[0])

    def _converted(self, target: str) -> Trajectory:
        return Trajectory(
            times=self.times,
            states=_convert_state_array(self.states, self.state_type, target),
            state_type=target,
            controls=self.controls,
            control_type=self.control_type,
            metadata=self.metadata,
        )

    def to_cartesian(self) -> Trajectory:
        """Return a copy with Cartesian states (m, m/s)."""
        return self._converted("cartesian")

    def to_mee(self) -> Trajectory:
        """Return a copy with modified equinoctial elements (m, rad)."""
        return self._converted("mee")

    def to_kep(self) -> Trajectory:
        """Return a copy with Keplerian elements (m, rad)."""
        return self._converted("kep")

    def element_history(self, state_type: str | None = None) -> dict[str, np.ndarray]:
        """
        Return orbital-element time histories for plotting.

        Parameters
        ----------
        state_type : {"kep", "mee"}, optional
            Element set to return. Defaults to the trajectory's element type
            when it is Keplerian or MEE, otherwise ``"kep"``.

        Returns
        -------
        dict[str, np.ndarray]
            ``"t"`` in seconds plus six element arrays in SI/radian units.
            Keplerian keys are ``a, e, i, raan, argp, nu``; MEE keys are
            ``a, f, g, h, k, L``.
        """
        if state_type is None:
            state_type = self.state_type if self.state_type in ("kep", "mee") else "kep"
        if state_type not in ("kep", "mee"):
            raise ValueError("state_type must be 'kep' or 'mee'.")

        converted = self.to_kep() if state_type == "kep" else self.to_mee()
        keys = _KEP_KEYS if state_type == "kep" else _MEE_KEYS
        history = {"t": converted.times.copy()}
        for index, key in enumerate(keys):
            history[key] = converted.states[:, index].copy()
        return history

    def sample(self, times: Any) -> Trajectory:
        """
        Linearly interpolate the trajectory at new sample times.

        Parameters
        ----------
        times : array-like
            Query times in seconds, within ``[self.times[0], self.times[-1]]``.

        Returns
        -------
        Trajectory
            A new trajectory sampled at the requested times (same state type,
            controls interpolated if present, metadata copied).
        """
        query = np.atleast_1d(np.asarray(times, dtype=float))
        if query.ndim != 1:
            raise ValueError("times must be a 1D array.")
        if query.size == 0:
            raise ValueError("times must contain at least one sample.")
        if not np.all(np.isfinite(query)):
            raise ValueError("times must be finite.")
        if query.min() < self.times[0] or query.max() > self.times[-1]:
            raise ValueError("Sample times must lie within the trajectory time range.")

        if self.times.shape[0] == 1:
            states = np.repeat(self.states[:1], query.shape[0], axis=0)
            controls = (
                np.repeat(self.controls[:1], query.shape[0], axis=0)
                if self.controls is not None
                else None
            )
        else:
            states = np.column_stack(
                [
                    np.interp(query, self.times, self.states[:, column])
                    for column in range(6)
                ]
            )
            controls = (
                np.column_stack(
                    [
                        np.interp(query, self.times, self.controls[:, column])
                        for column in range(3)
                    ]
                )
                if self.controls is not None
                else None
            )

        return Trajectory(
            times=query,
            states=states,
            state_type=self.state_type,
            controls=controls,
            control_type=self.control_type,
            metadata=self.metadata,
        )


@dataclass(frozen=True)
class TrajectoryMetrics:
    """
    Standard scalar metrics for a trajectory or discrete simulation result.

    Element errors use the normalized MEE error convention
    ``[da/a_target, df, dg, dh, dk]`` (true longitude excluded because it is
    the phase coordinate).

    Attributes
    ----------
    total_tof : float
        Total time span in seconds.
    total_dv : float
        Sum of impulse magnitudes in m/s (0 when there are no impulses).
    n_impulses : int
        Number of impulses.
    initial_clf : float | None
        First CLF value, or ``None`` when unavailable.
    final_clf : float | None
        Final CLF value, or ``None`` when unavailable.
    converged : bool
        Convergence flag.
    final_state : np.ndarray | None
        Final chaser state in the trajectory state type and SI units.
    final_target_state : np.ndarray | None
        Final target state in the target trajectory state type and SI units.
    final_element_error : np.ndarray | None
        Final normalized MEE error vector of shape ``(5,)``.
    final_element_error_norm : float | None
        Euclidean norm of ``final_element_error``.
    max_rel_sma_error : float | None
        Maximum ``|a_chaser - a_target| / a_target`` over aligned samples.
    max_abs_element_error : float | None
        Maximum absolute error among the non-SMA MEE elements ``f, g, h, k``.
    """

    total_tof: float
    total_dv: float
    n_impulses: int
    initial_clf: float | None
    final_clf: float | None
    converged: bool
    final_state: np.ndarray | None
    final_target_state: np.ndarray | None
    final_element_error: np.ndarray | None
    final_element_error_norm: float | None
    max_rel_sma_error: float | None
    max_abs_element_error: float | None

    def as_dict(self) -> dict[str, Any]:
        """Return the metrics as a plain dict (NumPy arrays copied)."""
        return {
            field: (value.copy() if isinstance(value, np.ndarray) else value)
            for field, value in (
                ("total_tof", self.total_tof),
                ("total_dv", self.total_dv),
                ("n_impulses", self.n_impulses),
                ("initial_clf", self.initial_clf),
                ("final_clf", self.final_clf),
                ("converged", self.converged),
                ("final_state", self.final_state),
                ("final_target_state", self.final_target_state),
                ("final_element_error", self.final_element_error),
                ("final_element_error_norm", self.final_element_error_norm),
                ("max_rel_sma_error", self.max_rel_sma_error),
                ("max_abs_element_error", self.max_abs_element_error),
            )
        }


def _normalized_mee_error(chaser: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return ``[da/a_t, df, dg, dh, dk]`` for SI MEE rows."""
    error = np.empty(5, dtype=float)
    error[0] = (chaser[0] - target[0]) / target[0]
    error[1:] = chaser[1:5] - target[1:5]
    return error


def _align_mee_samples(
    chaser: Trajectory, target: Trajectory
) -> tuple[np.ndarray, np.ndarray] | None:
    """Align chaser/target MEE rows at common times (interpolating target)."""
    ch_mee = chaser.to_mee()
    tg_mee = target.to_mee()
    ch_times = ch_mee.times
    tg_times = tg_mee.times

    if ch_times.shape == tg_times.shape and np.allclose(
        ch_times, tg_times, rtol=1e-9, atol=1e-9
    ):
        return ch_mee.states, tg_mee.states

    mask = (ch_times >= tg_times[0]) & (ch_times <= tg_times[-1])
    if not np.any(mask):
        return None
    query = ch_times[mask]
    if tg_times.shape[0] == 1:
        target_states = np.repeat(tg_mee.states[:1], query.shape[0], axis=0)
    else:
        target_states = np.column_stack(
            [
                np.interp(query, tg_times, tg_mee.states[:, column])
                for column in range(6)
            ]
        )
    return ch_mee.states[mask], target_states


class DiscreteResult:
    """
    Result container for a discrete impulsive guidance simulation.

    Parameters
    ----------
    sequence : ImpulseSequence
        Dimensional impulse sequence (times in s, delta-v in m/s).
    trajectory : Trajectory
        Chaser trajectory in SI units (Cartesian by convention for discrete
        results).
    target_trajectory : Trajectory, optional
        Target trajectory in SI units, if applicable.
    clf_values : array-like, optional
        CLF history (initial value plus post-impulse values).
    extras : mapping, optional
        Branch-specific diagnostics (e.g. phase, separation, augmented target)
        in SI/radian units.
    metadata : mapping, optional
        Run metadata (e.g. guidance parameters, ``conv_tol``). A
        ``"converged"`` entry overrides the tolerance-based convergence check.

    Attributes
    ----------
    metrics : TrajectoryMetrics
        Standard metrics computed from the sequence, trajectories, and CLF.
    """

    def __init__(
        self,
        sequence: ImpulseSequence,
        trajectory: Trajectory,
        target_trajectory: Trajectory | None = None,
        clf_values: Any = None,
        extras: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        if not hasattr(sequence, "impulse_times") or not hasattr(
            sequence, "impulse_vals"
        ):
            raise TypeError("sequence must be an ImpulseSequence-like object.")
        if not isinstance(trajectory, Trajectory):
            raise TypeError("trajectory must be a Trajectory.")
        if target_trajectory is not None and not isinstance(
            target_trajectory, Trajectory
        ):
            raise TypeError("target_trajectory must be a Trajectory or None.")

        if clf_values is None:
            clf_arr = np.zeros((0,), dtype=float)
        else:
            clf_arr = np.array(clf_values, dtype=float, copy=True)
            if clf_arr.ndim != 1:
                raise ValueError("clf_values must be a 1D array.")
            if not np.all(np.isfinite(clf_arr)):
                raise ValueError("clf_values must be finite.")

        self.sequence = sequence
        self.trajectory = trajectory
        self.target_trajectory = target_trajectory
        self.clf_values = clf_arr
        self.extras = _copy_mapping(extras, "extras")
        self.metadata = _copy_mapping(metadata, "metadata")

    @property
    def metrics(self) -> TrajectoryMetrics:
        """Compute standard trajectory/impulse metrics."""
        seq_times = np.asarray(self.sequence.impulse_times, dtype=float)
        seq_vals = np.asarray(self.sequence.impulse_vals, dtype=float)
        n_impulses = int(seq_times.shape[0])
        if seq_vals.size:
            total_dv = float(np.sum(np.linalg.norm(seq_vals, axis=1)))
        else:
            total_dv = 0.0

        total_tof = float(self.trajectory.total_tof)

        if self.clf_values.size:
            initial_clf = float(self.clf_values[0])
            final_clf = float(self.clf_values[-1])
        else:
            initial_clf = None
            final_clf = None

        if "converged" in self.extras:
            converged = bool(self.extras["converged"])
        elif "converged" in self.metadata:
            converged = bool(self.metadata["converged"])
        else:
            conv_tol = self.extras.get(
                "conv_tol", self.metadata.get("conv_tol", 1e-6)
            )
            converged = final_clf is not None and final_clf <= float(conv_tol)

        final_state = self.trajectory.states[-1].copy()

        if self.target_trajectory is None:
            final_target_state = None
            final_element_error = None
            final_element_error_norm = None
            max_rel_sma_error = None
            max_abs_element_error = None
        else:
            final_target_state = self.target_trajectory.states[-1].copy()
            ch_mee = self.trajectory.to_mee().states
            tg_mee = self.target_trajectory.to_mee().states
            final_element_error = _normalized_mee_error(ch_mee[-1], tg_mee[-1])
            final_element_error_norm = float(np.linalg.norm(final_element_error))

            aligned = _align_mee_samples(
                self.trajectory, self.target_trajectory
            )
            if aligned is None:
                max_rel_sma_error = None
                max_abs_element_error = None
            else:
                ch_aligned, tg_aligned = aligned
                rel_sma = (ch_aligned[:, 0] - tg_aligned[:, 0]) / tg_aligned[:, 0]
                max_rel_sma_error = float(np.max(np.abs(rel_sma)))
                max_abs_element_error = float(
                    np.max(np.abs(ch_aligned[:, 1:5] - tg_aligned[:, 1:5]))
                )

        return TrajectoryMetrics(
            total_tof=total_tof,
            total_dv=total_dv,
            n_impulses=n_impulses,
            initial_clf=initial_clf,
            final_clf=final_clf,
            converged=converged,
            final_state=final_state,
            final_target_state=final_target_state,
            final_element_error=final_element_error,
            final_element_error_norm=final_element_error_norm,
            max_rel_sma_error=max_rel_sma_error,
            max_abs_element_error=max_abs_element_error,
        )


__all__ = ["DiscreteResult", "Trajectory", "TrajectoryMetrics"]
