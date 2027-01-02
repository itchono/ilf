from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import jax.numpy as jnp
import numpy as np

from .j2 import (
    J2_EARTH,
    R_BODY_ND,
    predict_target_state_secular_j2,
)
from .lambert import solve_lambert
from .orbit import propagate_lagrange_dim
from .sequence import ImpulseSequence


def hohmann_transfer(r1: float, r2: float, mu: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute delta-v and impulse times for a Hohmann transfer between two circular orbits.

    Parameters
    ----------
    r1 : float
        Radius of the initial circular orbit (m).
    r2 : float
        Radius of the final circular orbit (m).
    mu : float
        Gravitational parameter of the central body (m^3/s^2).

    Returns
    -------
    times : Array
        Times of the impulses (s) (shape (2,)).
    delta_vs : Array
        Delta velocities for each impulse (m/s) (shape (2,)),
        in the velocity direction of the orbit at the impulse time.
    """
    v1 = np.sqrt(mu / np.linalg.norm(r1))
    v2 = np.sqrt(mu / np.linalg.norm(r2))

    a = (r1 + r2) / 2  # semi-major axis of the transfer orbit
    vp = np.sqrt(mu * (2 / r1 - 1 / a))  # velocity at periapsis
    va = np.sqrt(mu * (2 / r2 - 1 / a))  # velocity at apoapsis

    dv1 = vp - v1  # delta-v for the first impulse
    dv2 = v2 - va  # delta-v for the second impulse

    # time of flight for the transfer orbit
    tof = np.pi * np.sqrt(a**3 / mu)

    return np.array([0, tof]), np.array([dv1, dv2])


@dataclass
class LambertTerminalPlan:
    """
    A validated two-impulse multi-revolution Lambert rendezvous plan.

    All vector and time quantities are in the same consistent units as the
    inputs to :func:`plan_lambert_rendezvous` (for example SI units with
    ``mu = MU_EARTH`` or canonical units with ``mu = 1``). ``tof`` is the
    terminal transfer time; the final epoch is ``current_time + tof``.

    Attributes
    ----------
    dv1 : np.ndarray
        First terminal impulse applied at the current chaser epoch,
        ``v1_transfer - v_chaser``.
    dv2 : np.ndarray
        Final velocity-matching impulse applied at arrival,
        ``v_target_final - v2_transfer``.
    tof : float
        Terminal transfer time of flight.
    revs : int
        Selected number of complete transfer revolutions.
    is_low_path : bool
        Selected Lambert path (``True`` = low path).
    v1_transfer : np.ndarray
        Transfer initial velocity from Lambert.
    v2_transfer : np.ndarray
        Transfer arrival velocity from Lambert.
    r_target_final : np.ndarray
        Target position at the final epoch.
    v_target_final : np.ndarray
        Target velocity at the final epoch.
    position_residual : float
        Relative position residual of propagating ``(r_chaser, v1_transfer)``
        over ``tof`` against ``r_target_final``.
    velocity_residual : float
        Relative residual between the propagated arrival velocity and
        ``v2_transfer``.
    final_velocity_match_residual : float
        Relative residual between the arrival velocity after ``dv2`` and
        ``v_target_final``.
    total_dv : float
        ``||dv1|| + ||dv2||`` in the planner's velocity units.
    candidates : list[dict]
        Diagnostics for every attempted ``(revs, is_low_path)`` candidate.
    """

    dv1: np.ndarray
    dv2: np.ndarray
    tof: float
    revs: int
    is_low_path: bool
    v1_transfer: np.ndarray
    v2_transfer: np.ndarray
    r_target_final: np.ndarray
    v_target_final: np.ndarray
    position_residual: float
    velocity_residual: float
    final_velocity_match_residual: float
    total_dv: float
    candidates: list[dict] = field(default_factory=list)


def _as_sequence(value: int | bool | Sequence) -> list:
    """Normalize a scalar or sequence argument to a list."""
    if isinstance(value, (int, bool, np.integer, np.bool_)):
        return [value]
    return list(value)


def _parse_target_final_state(
    target_final_state: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Parse ``target_final_state`` as ``[r_f, v_f]`` or ``(r_f, v_f)``."""
    arr = np.asarray(target_final_state, dtype=float)
    if arr.shape == (2, 3):
        r_final = arr[0].copy()
        v_final = arr[1].copy()
    elif arr.shape == (6,):
        r_final = arr[:3].copy()
        v_final = arr[3:].copy()
    else:
        raise ValueError(
            "target_final_state must be a 6-vector [r_f, v_f] or a "
            f"(2, 3) pair (r_f, v_f), got shape {arr.shape}"
        )
    if not (np.all(np.isfinite(r_final)) and np.all(np.isfinite(v_final))):
        raise ValueError("target_final_state must be finite.")
    if float(np.linalg.norm(r_final)) <= 0.0:
        raise ValueError("target_final_state position must be non-zero.")
    if float(np.linalg.norm(v_final)) <= 0.0:
        raise ValueError("target_final_state velocity must be non-zero.")
    return r_final, v_final


def _plan_lambert_to_final_state(
    r_chaser: np.ndarray,
    v_chaser: np.ndarray,
    r_target_final: np.ndarray,
    v_target_final: np.ndarray,
    tof: float,
    *,
    mu: float = 1.0,
    revs_candidates: int | Sequence[int] = (0,),
    is_low_paths: bool | Sequence[bool] = (True, False),
    pos_tol_rel: float = 1e-5,
    vel_tol_rel: float = 1e-5,
) -> LambertTerminalPlan:
    """
    Validate and select a Lambert transfer to a supplied final target state.

    Core candidate-validation routine shared by the baseline/override
    :func:`plan_lambert_rendezvous` and the secular-J2 aim-ahead
    :func:`plan_lambert_rendezvous_secular_j2`. Units are those of the inputs
    (consistent with ``mu``); ``r_target_final``/``v_target_final`` are the
    final target Cartesian state at ``current_time + tof``.
    """
    if not np.isfinite(float(tof)) or float(tof) <= 0.0:
        raise ValueError(f"tof must be finite and positive, got {tof!r}")

    r_c = np.asarray(r_chaser, dtype=float)
    v_c = np.asarray(v_chaser, dtype=float)
    r_tf = np.asarray(r_target_final, dtype=float)
    v_tf = np.asarray(v_target_final, dtype=float)
    for name, arr in (
        ("r_chaser", r_c),
        ("v_chaser", v_c),
        ("r_target_final", r_tf),
        ("v_target_final", v_tf),
    ):
        if arr.shape != (3,):
            raise ValueError(f"{name} must be a 3-vector.")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must be finite.")
    if float(np.linalg.norm(r_tf)) <= 0.0 or float(np.linalg.norm(v_tf)) <= 0.0:
        raise ValueError("target final state must be non-zero.")
    mu_f = float(mu)
    tof_f = float(tof)
    r_tf_norm = max(float(np.linalg.norm(r_tf)), 1e-30)
    v_tf_norm = max(float(np.linalg.norm(v_tf)), 1e-30)

    revs_list = [
        int(revs) for revs in _as_sequence(revs_candidates) if int(revs) >= 0
    ]
    if not revs_list:
        raise ValueError("revs_candidates must contain at least one non-negative int")
    low_paths = [bool(low) for low in _as_sequence(is_low_paths)]
    if not low_paths:
        raise ValueError("is_low_paths must contain at least one bool")

    candidates: list[dict] = []
    best: LambertTerminalPlan | None = None

    for revs in dict.fromkeys(revs_list):
        for is_low_path in dict.fromkeys(low_paths):
            info = {
                "revs": revs,
                "is_low_path": is_low_path,
                "valid": False,
                "position_residual": float("nan"),
                "velocity_residual": float("nan"),
                "total_dv": float("nan"),
                "reason": "",
            }
            try:
                v1_raw, v2_raw = solve_lambert(
                    r_c,
                    r_tf,
                    tof_f,
                    mu_f,
                    revs=revs,
                    is_low_path=is_low_path,
                )
                v1 = np.asarray(v1_raw, dtype=float)
                v2 = np.asarray(v2_raw, dtype=float)
            except (
                ValueError,
                TypeError,
                FloatingPointError,
                RuntimeError,
            ) as exc:  # pragma: no cover - numerical edge cases
                info["reason"] = f"solver error: {exc}"
                candidates.append(info)
                continue

            if not (np.all(np.isfinite(v1)) and np.all(np.isfinite(v2))):
                info["reason"] = "non-finite Lambert output"
                candidates.append(info)
                continue

            r_arr_raw, v_arr_raw = propagate_lagrange_dim(tof_f, r_c, v1, mu_f)
            r_arr = np.asarray(r_arr_raw, dtype=float)
            v_arr = np.asarray(v_arr_raw, dtype=float)
            if not (np.all(np.isfinite(r_arr)) and np.all(np.isfinite(v_arr))):
                info["reason"] = "non-finite propagation"
                candidates.append(info)
                continue

            pos_res = float(np.linalg.norm(r_arr - r_tf)) / r_tf_norm
            vel_res = float(np.linalg.norm(v_arr - v2)) / max(
                float(np.linalg.norm(v2)), 1e-30
            )
            dv1 = v1 - v_c
            dv2 = v_tf - v2
            total_dv = float(np.linalg.norm(dv1) + np.linalg.norm(dv2))
            valid = bool(
                np.isfinite(pos_res)
                and np.isfinite(vel_res)
                and pos_res <= pos_tol_rel
                and vel_res <= vel_tol_rel
            )

            info.update(
                valid=valid,
                position_residual=pos_res,
                velocity_residual=vel_res,
                total_dv=total_dv,
                reason="" if valid else "residual tolerance exceeded",
            )
            candidates.append(info)

            if not valid:
                continue

            final_vel_match_res = float(
                np.linalg.norm((v_arr + dv2) - v_tf)
            ) / v_tf_norm
            if (
                not np.isfinite(final_vel_match_res)
                or final_vel_match_res > vel_tol_rel
            ):
                info["valid"] = False
                info["reason"] = "final velocity match tolerance exceeded"
                continue

            plan = LambertTerminalPlan(
                dv1=dv1,
                dv2=dv2,
                tof=tof_f,
                revs=revs,
                is_low_path=is_low_path,
                v1_transfer=v1,
                v2_transfer=v2,
                r_target_final=r_tf,
                v_target_final=v_tf,
                position_residual=pos_res,
                velocity_residual=vel_res,
                final_velocity_match_residual=final_vel_match_res,
                total_dv=total_dv,
                candidates=candidates,
            )
            if best is None or plan.total_dv < best.total_dv:
                best = plan

    if best is None:
        summary = [
            {
                "revs": c["revs"],
                "is_low_path": c["is_low_path"],
                "position_residual": c["position_residual"],
                "velocity_residual": c["velocity_residual"],
                "reason": c["reason"],
            }
            for c in candidates
        ]
        raise ValueError(
            "No valid Lambert rendezvous candidate found; candidates: "
            f"{summary}"
        )

    return best


def plan_lambert_rendezvous(
    r_chaser: np.ndarray,
    v_chaser: np.ndarray,
    r_target: np.ndarray | None = None,
    v_target: np.ndarray | None = None,
    tof: float | None = None,
    mu: float = 1.0,
    revs_candidates: int | Sequence[int] = (0,),
    is_low_paths: bool | Sequence[bool] = (True, False),
    pos_tol_rel: float = 1e-5,
    vel_tol_rel: float = 1e-5,
    target_final_state: Any | None = None,
) -> LambertTerminalPlan:
    """
    Plan and validate a two-impulse multi-rev Lambert rendezvous.

    By default the target is propagated ahead under two-body motion from the
    current epoch by ``tof``. Alternatively, pass ``target_final_state`` to
    supply the final target Cartesian state directly (e.g. from an external
    J2 predictor), which bypasses the internal two-body target propagation.
    For every candidate ``(revs, is_low_path)`` pair,
    :func:`ilf.lambert.solve_lambert` is solved from the current chaser
    position to the final target position over ``tof``. Each candidate is
    validated independently by propagating ``(r_chaser, v1)`` over ``tof``:
    its arrival position and velocity must be finite and match the target
    final position and the Lambert arrival velocity within relative
    tolerances. The valid candidate with the smallest
    ``||dv1|| + ||dv2||`` is selected.

    Parameters
    ----------
    r_chaser, v_chaser : np.ndarray
        Chaser position and velocity at the current epoch.
    r_target, v_target : np.ndarray, optional
        Target position and velocity at the same current epoch. Required
        unless ``target_final_state`` is supplied.
    tof : float
        Time of flight for the terminal transfer.
    mu : float, optional
        Gravitational parameter. Default is 1.0 (canonical units).
    revs_candidates : int or Sequence[int], optional
        Complete revolution counts to try. Negative values are ignored.
        Default is ``(0,)``.
    is_low_paths : bool or Sequence[bool], optional
        Lambert path branches to try. Default is ``(True, False)``.
    pos_tol_rel : float, optional
        Relative position-residual tolerance for accepting a candidate.
        Default is 1e-5.
    vel_tol_rel : float, optional
        Relative velocity-residual tolerance for accepting a candidate.
        Default is 1e-5.
    target_final_state : array-like or tuple, optional
        Externally supplied final target Cartesian state in the same units as
        ``r_chaser``/``v_chaser`` and ``mu``, either a 6-vector
        ``[r_f, v_f]`` or a tuple ``(r_f, v_f)`` of 3-vectors. When given,
        internal two-body target propagation is bypassed.

    Returns
    -------
    LambertTerminalPlan
        Validated terminal plan with ``dv1``, ``dv2``, ``tof`` and final
        target state.

    Raises
    ------
    ValueError
        If ``tof`` is not positive, a required target state is missing,
        ``target_final_state`` has an invalid shape, no candidate is valid, or
        the selected candidate fails the final velocity-match check.
    """
    if tof is None:
        raise ValueError("tof is required")
    if not np.isfinite(float(tof)) or float(tof) <= 0.0:
        raise ValueError(f"tof must be finite and positive, got {tof!r}")
    tof_f = float(tof)

    r_c = np.asarray(r_chaser, dtype=float)
    v_c = np.asarray(v_chaser, dtype=float)
    mu_f = float(mu)

    if target_final_state is not None:
        r_tf, v_tf = _parse_target_final_state(target_final_state)
    else:
        if r_target is None or v_target is None:
            raise ValueError(
                "r_target and v_target are required when target_final_state "
                "is not supplied."
            )
        r_t = np.asarray(r_target, dtype=float)
        v_t = np.asarray(v_target, dtype=float)
        r_tf_raw, v_tf_raw = propagate_lagrange_dim(tof_f, r_t, v_t, mu_f)
        r_tf = np.asarray(r_tf_raw, dtype=float)
        v_tf = np.asarray(v_tf_raw, dtype=float)

    return _plan_lambert_to_final_state(
        r_c,
        v_c,
        r_tf,
        v_tf,
        tof_f,
        mu=mu_f,
        revs_candidates=revs_candidates,
        is_low_paths=is_low_paths,
        pos_tol_rel=pos_tol_rel,
        vel_tol_rel=vel_tol_rel,
    )


def plan_lambert_rendezvous_secular_j2(
    r_chaser: np.ndarray,
    v_chaser: np.ndarray,
    r_target: np.ndarray,
    v_target: np.ndarray,
    tof: float,
    *,
    mu: float = 1.0,
    j2: float = J2_EARTH,
    r_body: float = R_BODY_ND,
    include_mean_motion_j2: bool = False,
    revs_candidates: int | Sequence[int] = (0,),
    is_low_paths: bool | Sequence[bool] = (True, False),
    pos_tol_rel: float = 1e-5,
    vel_tol_rel: float = 1e-5,
) -> LambertTerminalPlan:
    """
    Aim a Lambert terminal transfer at a secular-J2-predicted target final.

    This is the canonical-unit aim-ahead variant of
    :func:`plan_lambert_rendezvous`: the final target state is predicted with
    :func:`ilf.j2.predict_target_state_secular_j2` and supplied through
    ``target_final_state`` so the internal two-body target propagation is
    bypassed. With ``j2=0`` the predicted final target matches two-body
    Lagrange propagation and the plan matches the baseline. With ``j2>0`` the
    predicted final target includes secular RAAN/argument-of-periapsis drift
    (and optionally the first-order J2 mean-motion term), so the Lambert aim
    shifts relative to the two-body baseline.

    Parameters
    ----------
    r_chaser, v_chaser : np.ndarray
        Canonical chaser position and velocity at the current epoch.
    r_target, v_target : np.ndarray
        Canonical target position and velocity at the same current epoch.
    tof : float
        Time of flight in canonical time units (``TU``).
    mu : float, optional
        Canonical gravitational parameter. Default is 1.0.
    j2 : float, optional
        J2 coefficient; ``0.0`` reproduces the two-body baseline. Default is
        ``J2_EARTH``.
    r_body : float, optional
        Body equatorial radius in canonical length units. Default is
        ``R_EARTH / LU``.
    include_mean_motion_j2 : bool, optional
        Include the first-order J2 secular mean-anomaly rate term in the
        target prediction. Default is False.
    revs_candidates : int or Sequence[int], optional
        Complete revolution counts to try. Default is ``(0,)``.
    is_low_paths : bool or Sequence[bool], optional
        Lambert path branches to try. Default is ``(True, False)``.
    pos_tol_rel, vel_tol_rel : float, optional
        Relative Lambert validation tolerances. Default is 1e-5.

    Returns
    -------
    LambertTerminalPlan
        Validated terminal plan aimed at the secular-J2-predicted target
        final state.
    """
    if not np.isfinite(float(tof)) or float(tof) <= 0.0:
        raise ValueError(f"tof must be finite and positive, got {tof!r}")
    r_c = np.asarray(r_chaser, dtype=float)
    v_c = np.asarray(v_chaser, dtype=float)
    target_cart = np.concatenate(
        [np.asarray(r_target, dtype=float), np.asarray(v_target, dtype=float)]
    )
    target_final = predict_target_state_secular_j2(
        target_cart,
        float(tof),
        j2=float(j2),
        r_body=float(r_body),
        mu=float(mu),
        include_mean_motion_j2=include_mean_motion_j2,
    )
    return _plan_lambert_to_final_state(
        r_c,
        v_c,
        np.asarray(target_final[:3], dtype=float),
        np.asarray(target_final[3:], dtype=float),
        float(tof),
        mu=float(mu),
        revs_candidates=revs_candidates,
        is_low_paths=is_low_paths,
        pos_tol_rel=pos_tol_rel,
        vel_tol_rel=vel_tol_rel,
    )


def apply_lambert_terminal(
    sequence: ImpulseSequence,
    clf_values: np.ndarray,
    dv1: np.ndarray,
    dv2: np.ndarray,
    tof: float,
) -> tuple[ImpulseSequence, np.ndarray]:
    """
    Merge a Lambert terminal plan into an existing impulse sequence.

    Following the legacy ``fbqlaw`` behavior, the first Lambert impulse
    ``dv1`` is vector-added to the last existing impulse (applied at the same
    epoch as the last Q-law impulse). The final velocity-matching impulse
    ``dv2`` is appended ``tof`` after that epoch. If the existing sequence is
    empty, ``dv1`` is placed at ``t = 0`` and ``dv2`` at ``t = tof``.

    The input ``clf_values`` must have length ``len(sequence) + 1``; the
    returned CLF array has length ``len(new_sequence) + 1`` with ``0.0``
    placeholders for the appended Lambert rows (the CLF of the combined row is
    kept as the Q-law post-impulse value before adding ``dv1``).

    Parameters
    ----------
    sequence : ImpulseSequence
        Existing impulse sequence (times and impulse vectors in any
        consistent units, as produced by the discrete guidance simulator).
    clf_values : np.ndarray
        CLF values for the existing sequence, length ``len(sequence) + 1``.
    dv1 : np.ndarray
        First Lambert impulse in the same velocity units as
        ``sequence.impulse_vals``.
    dv2 : np.ndarray
        Final Lambert velocity-matching impulse in the same units.
    tof : float
        Terminal time of flight in the same time units as
        ``sequence.impulse_times``.

    Returns
    -------
    tuple[ImpulseSequence, np.ndarray]
        The merged impulse sequence and extended CLF array.
    """
    clf_arr = np.asarray(clf_values, dtype=float)
    n_old = len(sequence)
    if clf_arr.shape != (n_old + 1,):
        raise ValueError(
            "clf_values must have length len(sequence) + 1 "
            f"({n_old + 1}), got shape {clf_arr.shape}"
        )
    if not np.isfinite(tof) or tof <= 0:
        raise ValueError(f"tof must be finite and positive, got {tof!r}")

    dv1_arr = np.asarray(dv1, dtype=float)
    dv2_arr = np.asarray(dv2, dtype=float)
    if dv1_arr.shape != (3,) or dv2_arr.shape != (3,):
        raise ValueError("dv1 and dv2 must be 3-vectors")

    old_times = np.asarray(sequence.impulse_times, dtype=float)
    old_vals = np.asarray(sequence.impulse_vals, dtype=float)

    if n_old == 0:
        times = np.array([0.0, float(tof)])
        vals = np.vstack([dv1_arr, dv2_arr])
        new_clf = np.concatenate([clf_arr, [0.0, 0.0]])
    else:
        t_last = float(old_times[-1])
        vals_with_combined = old_vals.copy()
        vals_with_combined[-1] = vals_with_combined[-1] + dv1_arr
        times = np.concatenate([old_times, [t_last + float(tof)]])
        vals = np.vstack([vals_with_combined, dv2_arr])
        new_clf = np.concatenate([clf_arr, [0.0]])

    new_sequence = ImpulseSequence(
        r0=sequence.r0,
        v0=sequence.v0,
        impulse_times=jnp.asarray(times),
        impulse_vals=jnp.asarray(vals),
        mu=sequence.mu,
    )
    return new_sequence, new_clf
