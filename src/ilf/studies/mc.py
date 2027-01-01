"""Generalized Monte Carlo campaign runner for wide cases and gamma sweeps.

This module builds any of the discrete guidance laws (ICCM, IQLaw, ImpIlgen)
with the repository's standard parameters, converts dimensional Keplerian
case elements to the law's state type, runs one case at a time sequentially
through :func:`ilf.sim.propagate_discrete_guidance`, and records the wide CSV
schema.

The wide CSV starts with the legacy 16 state/metric columns in their exact
order, followed by ``converged, final_clf, case_id, law, gamma, status,
failure_reason, max_impulse_dv, final_rp``. ``total_dv`` is in m/s,
``total_tof`` in seconds, and ``final_rp`` is the final post-impulse chaser
periapsis radius in **metres** (``rp = a * (1 - e)`` computed from the final
Cartesian state; NaN when it cannot be computed).

Status values are ``converged``, ``max_steps``, ``nonfinite``, and
``exception``. ``nonfinite`` covers solver outputs containing non-finite
values and runs where the simulator excluded a non-finite step and stopped
before ``max_steps`` without converging (fewer executed steps than
``max_steps``). Exceptions and non-finite solver outputs are recorded as rows
with NaN metrics and a failure reason without aborting the campaign.
"""

from __future__ import annotations

import csv
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from ilf.converters import (
    cartesian_to_keplerian,
    keplerian_to_cartesian,
    keplerian_to_mee,
)
from ilf.guidance import ICCM, ImpIlgen, IQLaw
from ilf.guidance.framework import DiscreteGuidance
from ilf.nondim import MU_EARTH
from ilf.orbit import propagate_lagrange_dim
from ilf.sequence import ImpulseSequence
from ilf.sim import propagate_discrete_guidance

from .cases import load_cases
from .legacy import LEGACY_CSV_COLUMNS

RP_MIN = 6878e3

LAW_NAMES = ("iccm", "iqlaw", "impilgen")
LAW_DEFAULTS = {
    "iccm": 200.0,
    "iqlaw": 100.0,
    "impilgen": 50.0,
}
LAW_STATE_TYPES = {
    "iccm": "cartesian",
    "iqlaw": "mee",
    "impilgen": "mee",
}

WIDE_CSV_COLUMNS = [
    *LEGACY_CSV_COLUMNS,
    "converged",
    "final_clf",
    "case_id",
    "law",
    "gamma",
    "status",
    "failure_reason",
    "max_impulse_dv",
    "final_rp",
]
CSV_COLUMNS = WIDE_CSV_COLUMNS

STATUSES = ("converged", "max_steps", "nonfinite", "exception")

STATE_COLUMNS = LEGACY_CSV_COLUMNS[:12]
METRIC_COLUMNS = LEGACY_CSV_COLUMNS[12:]


def normalize_law(law: str) -> str:
    """Normalize and validate a guidance-law name."""
    if not isinstance(law, str):
        raise TypeError("law must be a string")
    key = law.strip().lower()
    if key not in LAW_DEFAULTS:
        raise ValueError(f"Unknown law {law!r}; expected one of {LAW_NAMES}.")
    return key


def resolve_gamma(law: str, gamma: float | None = None) -> float:
    """Resolve and validate the damping multiplier for a guidance law."""
    law_key = normalize_law(law)
    if gamma is None:
        return float(LAW_DEFAULTS[law_key])
    gamma_value = float(gamma)
    if not np.isfinite(gamma_value) or gamma_value <= 0.0:
        raise ValueError("gamma must be positive and finite")
    return gamma_value


def build_guidance(
    law: str,
    gamma: float | None = None,
) -> DiscreteGuidance:
    """
    Build a nondimensionalized discrete guidance law with standard params.

    Parameters
    ----------
    law : {"iccm", "iqlaw", "impilgen"}
        Guidance law name (case-insensitive).
    gamma : float, optional
        Discrete damping multiplier; defaults to 200 (ICCM), 100 (IQLaw), or
        50 (ImpIlgen).

    Returns
    -------
    DiscreteGuidance
        Constructed guidance law with canonical ``rp_min`` and state type
        matching :data:`LAW_STATE_TYPES`.
    """
    law_key = normalize_law(law)
    gamma_value = resolve_gamma(law_key, gamma)

    if law_key == "iccm":
        guidance: DiscreteGuidance = ICCM(
            params={"k": 10, "kp": 100, "wp": 1, "rp_min": RP_MIN},
            gamma=gamma_value,
        )
    elif law_key == "iqlaw":
        guidance = IQLaw(
            params={
                "woe": np.ones(5, dtype=float),
                "kp": 100,
                "wp": 1,
                "rp_min": RP_MIN,
                "deadband": np.zeros(5, dtype=float),
            },
            gamma=gamma_value,
        )
    else:
        guidance = ImpIlgen(
            params={
                "W": np.eye(5, dtype=float),
                "kp": 100,
                "wp": 1,
                "rp_min": RP_MIN,
            },
            gamma=gamma_value,
        )

    expected_state_type = LAW_STATE_TYPES[law_key]
    if guidance.state_type != expected_state_type:
        raise RuntimeError(
            f"guidance law {law_key!r} has state_type {guidance.state_type!r}; "
            f"expected {expected_state_type!r}"
        )
    return guidance


def keplerian_to_law_state(
    kep: np.ndarray | Sequence[float],
    state_type: str,
) -> jnp.ndarray:
    """
    Convert dimensional Keplerian elements to a law's dimensional state.

    Parameters
    ----------
    kep : array-like
        Keplerian elements ``[a(m), e, i(rad), raan(rad), argp(rad), nu(rad)]``.
    state_type : {"cartesian", "kep", "mee"}
        Target representation. Cartesian conversion uses ``MU_EARTH``;
        ``keplerian_to_mee`` preserves the metre length unit.

    Returns
    -------
    jax.Array
        Dimensional state in ``state_type`` (``a`` in metres, angles in rad).
    """
    arr = jnp.asarray(kep, dtype=float)
    if arr.shape != (6,):
        raise ValueError(f"Keplerian element vector must have shape (6,); got {arr.shape}")
    if state_type == "cartesian":
        return keplerian_to_cartesian(arr, MU_EARTH)
    if state_type == "mee":
        return keplerian_to_mee(arr)
    if state_type == "kep":
        return arr
    raise ValueError(
        f"Unknown state_type {state_type!r}; expected 'cartesian', 'kep', or 'mee'."
    )


@dataclass
class CaseResult:
    """Per-case scalar metrics and status recorded in a wide CSV row."""

    total_dv: float = math.nan
    total_tof: float = math.nan
    num_steps: int | float = math.nan
    initial_lyapunov_value: float = math.nan
    converged: bool = False
    final_clf: float = math.nan
    status: str = "exception"
    failure_reason: str = ""
    max_impulse_dv: float = math.nan
    final_rp: float = math.nan

    @property
    def is_failure(self) -> bool:
        """Whether the row records an exception or non-finite outcome."""
        return self.status in ("exception", "nonfinite")


@dataclass
class CaseSimulation:
    """Per-case result plus raw simulation history for detailed plotting."""

    result: CaseResult
    impulses: ImpulseSequence | None = None
    clf_values: np.ndarray | None = None


def _exception_result(exc: BaseException) -> CaseResult:
    """Build an exception-status result from a raised exception."""
    message = " ".join(str(exc).split())
    reason = f"{type(exc).__name__}: {message}" if message else type(exc).__name__
    return CaseResult(status="exception", failure_reason=reason)


def _nonfinite_reason(
    clf_values: np.ndarray,
    impulse_times: np.ndarray,
    impulse_vals: np.ndarray,
) -> str:
    """Return a diagnostic if any core simulation output is non-finite."""
    if clf_values.size == 0:
        return "empty clf_values"
    if not np.all(np.isfinite(clf_values)):
        return "non-finite clf_values"
    if impulse_times.ndim != 1:
        return "invalid impulse_times shape"
    if not np.all(np.isfinite(impulse_times)):
        return "non-finite impulse_times"
    if impulse_vals.ndim != 2 or impulse_vals.shape[1] != 3:
        return "invalid impulse_vals shape"
    if impulse_vals.shape[0] != impulse_times.shape[0]:
        return "impulse_times/impulse_vals length mismatch"
    if not np.all(np.isfinite(impulse_vals)):
        return "non-finite impulse_vals"
    if impulse_times.size > 1 and np.any(np.diff(impulse_times) < 0.0):
        return "non-monotonic impulse_times"
    return ""


def _safe_final_rp(
    impulses: ImpulseSequence,
    kep_ch: np.ndarray,
) -> float:
    """Compute final post-impulse chaser periapsis radius in metres safely.

    Propagates the final state through the impulse sequence with the cached
    dimensional Lagrange propagator. This avoids the per-sequence-length JIT
    compilation that ``ImpulseSequence.pos_vel_at_impulses`` incurs when a
    campaign or gamma sweep encounters many distinct impulse counts.
    """
    try:
        if len(impulses) == 0:
            a0 = float(kep_ch[0])
            e0 = float(kep_ch[1])
            rp = a0 * (1.0 - e0)
            return rp if np.isfinite(rp) else math.nan
        times = np.asarray(impulses.impulse_times, dtype=float).reshape(-1)
        vals = np.asarray(impulses.impulse_vals, dtype=float).reshape(-1, 3)
        if times.size == 0:
            return math.nan
        if not (np.all(np.isfinite(times)) and np.all(np.isfinite(vals))):
            return math.nan
        waits = np.diff(times, prepend=0.0)
        mu = float(impulses.mu)
        r = jnp.asarray(impulses.r0, dtype=float)
        v = jnp.asarray(impulses.v0, dtype=float)
        for dt, dv in zip(waits, vals, strict=True):
            r, v = propagate_lagrange_dim(
                jnp.asarray(float(dt)), r, v, mu
            )
            v = v + jnp.asarray(dv, dtype=float)
        if not (
            np.all(np.isfinite(np.asarray(r)))
            and np.all(np.isfinite(np.asarray(v)))
        ):
            return math.nan
        cart = jnp.concatenate([r, v])
        kep_final = np.asarray(
            cartesian_to_keplerian(cart, MU_EARTH), dtype=float
        )
        rp = float(kep_final[0] * (1.0 - kep_final[1]))
        return rp if np.isfinite(rp) else math.nan
    except Exception:  # noqa: BLE001 - diagnostic must not fail a case
        return math.nan


def run_case_detailed(
    guidance: DiscreteGuidance,
    kep_ch: np.ndarray | Sequence[float],
    kep_tg: np.ndarray | Sequence[float],
    conv_tol: float = 1e-6,
    max_steps: int = 50,
) -> CaseSimulation:
    """
    Run one case and retain the impulse sequence and CLF history.

    Parameters
    ----------
    guidance : DiscreteGuidance
        Configured guidance law.
    kep_ch, kep_tg : array-like
        Dimensional chaser and target Keplerian elements (metres/radians).
    conv_tol : float, optional
        CLF convergence tolerance. Default is ``1e-6``.
    max_steps : int, optional
        Maximum number of impulses. Default is 50.

    Returns
    -------
    CaseSimulation
        Result plus raw ``ImpulseSequence`` and CLF values when the run
        produced finite output; a run that stopped early after excluding a
        non-finite step retains its finite prefix history. History is ``None``
        on exceptions or raw non-finite arrays.
    """
    if max_steps < 1:
        raise ValueError("max_steps must be >= 1")
    if not np.isfinite(conv_tol) or conv_tol <= 0.0:
        raise ValueError("conv_tol must be positive and finite")

    try:
        kep_ch_arr = np.asarray(kep_ch, dtype=float).reshape(-1)
        kep_tg_arr = np.asarray(kep_tg, dtype=float).reshape(-1)
        if kep_ch_arr.shape != (6,) or kep_tg_arr.shape != (6,):
            raise ValueError("Keplerian state vectors must each have shape (6,)")
        state_type = guidance.state_type
        initial_state = keplerian_to_law_state(kep_ch_arr, state_type)
        target_state = keplerian_to_law_state(kep_tg_arr, state_type)
        impulses, clf_values = propagate_discrete_guidance(
            guidance=guidance,
            initial_state=initial_state,
            target_state=target_state,
            conv_tol=conv_tol,
            max_steps=max_steps,
        )
    except Exception as exc:  # noqa: BLE001 - one case must not abort campaign
        return CaseSimulation(result=_exception_result(exc))

    try:
        clf_arr = np.asarray(clf_values, dtype=float).reshape(-1)
        times = np.asarray(impulses.impulse_times, dtype=float).reshape(-1)
        vals = np.asarray(impulses.impulse_vals, dtype=float)
    except Exception as exc:  # noqa: BLE001 - malformed solver output
        return CaseSimulation(result=_exception_result(exc))

    nonfinite_reason = _nonfinite_reason(clf_arr, times, vals)
    if nonfinite_reason:
        return CaseSimulation(
            result=CaseResult(status="nonfinite", failure_reason=nonfinite_reason)
        )

    n_steps = int(times.size)
    initial_clf = float(clf_arr[0])
    final_clf = float(clf_arr[-1])
    converged = bool(np.isfinite(final_clf) and final_clf <= conv_tol)
    if not converged and n_steps < max_steps:
        # The simulator scan pads to max_steps, so a non-converged run with
        # fewer steps stopped after excluding a non-finite step.
        return CaseSimulation(
            result=CaseResult(
                status="nonfinite",
                failure_reason=(
                    f"non-finite step at index {n_steps} excluded; "
                    f"final_clf {final_clf:.3e} >= conv_tol {conv_tol:.3e}"
                ),
            ),
            impulses=impulses,
            clf_values=clf_arr,
        )

    if n_steps > 0:
        dvs = np.linalg.norm(vals, axis=1)
        total_dv = float(np.sum(dvs))
        total_tof = float(times[-1])
        max_impulse_dv = float(np.max(dvs))
    else:
        total_dv = 0.0
        total_tof = 0.0
        max_impulse_dv = 0.0

    status = "converged" if converged else "max_steps"
    if converged:
        failure_reason = ""
    else:
        failure_reason = (
            f"final_clf {final_clf:.3e} >= conv_tol {conv_tol:.3e}"
        )
    final_rp = _safe_final_rp(impulses, kep_ch_arr)

    result = CaseResult(
        total_dv=total_dv,
        total_tof=total_tof,
        num_steps=n_steps,
        initial_lyapunov_value=initial_clf,
        converged=converged,
        final_clf=final_clf,
        status=status,
        failure_reason=failure_reason,
        max_impulse_dv=max_impulse_dv,
        final_rp=final_rp,
    )
    return CaseSimulation(result=result, impulses=impulses, clf_values=clf_arr)


def run_case(
    guidance: DiscreteGuidance,
    kep_ch: np.ndarray | Sequence[float],
    kep_tg: np.ndarray | Sequence[float],
    conv_tol: float = 1e-6,
    max_steps: int = 50,
) -> CaseResult:
    """Run one case through ``guidance`` and return scalar metrics/status."""
    return run_case_detailed(
        guidance, kep_ch, kep_tg, conv_tol=conv_tol, max_steps=max_steps
    ).result


def build_row(
    kep_ch: np.ndarray | Sequence[float],
    kep_tg: np.ndarray | Sequence[float],
    result: CaseResult | None,
    *,
    case_id: int,
    law: str,
    gamma: float,
) -> list[float | int | str]:
    """
    Build a wide CSV row from states, result, and identifying metadata.

    Failure rows (``exception``/``nonfinite`` or ``None``) write NaN for all
    metric columns, ``converged=0``, and retain the status/reason strings.
    """
    ch = np.asarray(kep_ch, dtype=float).reshape(-1)
    tg = np.asarray(kep_tg, dtype=float).reshape(-1)
    if ch.shape != (6,) or tg.shape != (6,):
        raise ValueError("Keplerian state vectors must each have shape (6,)")
    state_values = [float(x) for x in ch] + [float(x) for x in tg]

    if result is None or result.is_failure:
        status = "exception" if result is None else result.status
        reason = "missing result" if result is None else result.failure_reason
        return [
            *state_values,
            math.nan,
            math.nan,
            math.nan,
            math.nan,
            0,
            math.nan,
            int(case_id),
            str(law),
            float(gamma),
            status,
            str(reason),
            math.nan,
            math.nan,
        ]

    metrics = [
        result.total_dv,
        result.total_tof,
        result.num_steps,
        result.initial_lyapunov_value,
    ]
    if not all(math.isfinite(float(value)) for value in metrics):
        # Defensive: treat NaN metrics from a non-failure result as nonfinite.
        return [
            *state_values,
            math.nan,
            math.nan,
            math.nan,
            math.nan,
            0,
            math.nan,
            int(case_id),
            str(law),
            float(gamma),
            "nonfinite",
            result.failure_reason or "non-finite metrics",
            math.nan,
            math.nan,
        ]

    num_steps = int(result.num_steps)
    return [
        *state_values,
        float(result.total_dv),
        float(result.total_tof),
        num_steps,
        float(result.initial_lyapunov_value),
        int(bool(result.converged)),
        float(result.final_clf),
        int(case_id),
        str(law),
        float(gamma),
        str(result.status),
        str(result.failure_reason),
        float(result.max_impulse_dv),
        float(result.final_rp),
    ]


def parse_case_ids(text: str | None) -> list[int] | None:
    """
    Parse a CLI ``--case-ids`` value (comma/space separated) into integers.

    Parameters
    ----------
    text : str or None
        Selection text, e.g. ``"1,3,5"`` or ``"1 3 5"``. ``None`` means no
        selection filter.

    Returns
    -------
    list[int] or None
        Parsed case IDs, or ``None`` when ``text`` is ``None``.
    """
    if text is None:
        return None
    stripped = text.strip()
    if not stripped:
        raise ValueError("case-ids selection is empty")
    tokens = [
        token for token in stripped.replace(",", " ").split() if token
    ]
    try:
        case_ids = [int(token) for token in tokens]
    except ValueError as exc:
        raise ValueError(f"invalid case-ids value: {text!r}") from exc
    if any(case_id < 1 for case_id in case_ids):
        raise ValueError("case IDs must be positive integers")
    return case_ids


def _coerce_cases(cases: np.ndarray | str | Path) -> np.ndarray:
    """Load cases from a CSV path or coerce an existing array."""
    if isinstance(cases, (str, Path)):
        return load_cases(cases)
    arr = np.asarray(cases, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 13:
        raise ValueError(
            f"cases array must have shape (N, 13); got {arr.shape}"
        )
    return arr


def _select_cases(
    cases_data: np.ndarray,
    *,
    limit: int | None,
    case_ids: Sequence[int] | None,
) -> np.ndarray:
    """Apply optional case-id and limit selection while preserving order."""
    rows = cases_data
    if case_ids is not None:
        requested = [int(case_id) for case_id in case_ids]
        available = {round(value) for value in rows[:, 0]}
        missing = [case_id for case_id in requested if case_id not in available]
        if missing:
            raise ValueError(f"case IDs not found in cases: {missing}")
        id_set = set(requested)
        mask = np.array(
            [round(value) in id_set for value in rows[:, 0]], dtype=bool
        )
        rows = rows[mask]
    if limit is not None:
        if limit < 0:
            raise ValueError("limit must be >= 0")
        rows = rows[: int(limit)]
    return rows


def _load_completed_keys(path: Path) -> set[tuple[int, str, float]]:
    """Read completed ``(case_id, law, gamma)`` keys from an existing CSV."""
    completed: set[tuple[int, str, float]] = set()
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            return completed
        if header != WIDE_CSV_COLUMNS:
            raise ValueError(
                f"Cannot resume {path}: header does not match wide CSV schema"
            )
        idx = {name: i for i, name in enumerate(header)}
        for line_number, row in enumerate(reader, start=2):
            if not row:
                continue
            try:
                case_id = round(float(row[idx["case_id"]]))
                law = row[idx["law"]].strip().lower()
                gamma = float(row[idx["gamma"]])
            except (IndexError, ValueError) as exc:
                raise ValueError(
                    f"{path}: malformed resume row on line {line_number}"
                ) from exc
            completed.add((case_id, law, gamma))
    return completed


@dataclass
class CampaignSummary:
    """Summary of one campaign invocation."""

    output_path: Path
    law: str
    gamma: float
    n_total_cases: int
    n_selected: int
    n_skipped: int
    n_written: int
    status_counts: dict[str, int] = field(default_factory=dict)
    elapsed_s: float = 0.0


class CampaignEngine:
    """Reusable law/gamma engine for campaigns and gamma sweeps."""

    def __init__(
        self,
        law: str = "iccm",
        gamma: float | None = None,
        *,
        max_steps: int = 50,
        conv_tol: float = 1e-6,
    ) -> None:
        self.law = normalize_law(law)
        self.gamma = resolve_gamma(self.law, gamma)
        if isinstance(max_steps, bool) or int(max_steps) < 1:
            raise ValueError("max_steps must be an integer >= 1")
        self.max_steps = int(max_steps)
        if not np.isfinite(conv_tol) or float(conv_tol) <= 0.0:
            raise ValueError("conv_tol must be positive and finite")
        self.conv_tol = float(conv_tol)
        self.guidance = build_guidance(self.law, self.gamma)
        self.state_type = self.guidance.state_type

    def run_case(
        self,
        kep_ch: np.ndarray | Sequence[float],
        kep_tg: np.ndarray | Sequence[float],
    ) -> CaseResult:
        """Run one case with this engine's guidance configuration."""
        return run_case(
            self.guidance,
            kep_ch,
            kep_tg,
            conv_tol=self.conv_tol,
            max_steps=self.max_steps,
        )

    def run_case_detailed(
        self,
        kep_ch: np.ndarray | Sequence[float],
        kep_tg: np.ndarray | Sequence[float],
    ) -> CaseSimulation:
        """Run one case and retain the raw sequence/CLF history."""
        return run_case_detailed(
            self.guidance,
            kep_ch,
            kep_tg,
            conv_tol=self.conv_tol,
            max_steps=self.max_steps,
        )

    def run_campaign(
        self,
        cases: np.ndarray | str | Path,
        output_path: str | Path,
        *,
        resume: bool = False,
        limit: int | None = None,
        case_ids: Sequence[int] | None = None,
        verbose: bool = True,
    ) -> CampaignSummary:
        """Run a campaign using this engine (see :func:`run_campaign`)."""
        return run_campaign(
            cases,
            output_path,
            engine=self,
            resume=resume,
            limit=limit,
            case_ids=case_ids,
            verbose=verbose,
        )


def run_campaign(
    cases: np.ndarray | str | Path,
    output_path: str | Path,
    *,
    law: str = "iccm",
    gamma: float | None = None,
    resume: bool = False,
    max_steps: int = 50,
    conv_tol: float = 1e-6,
    limit: int | None = None,
    case_ids: Sequence[int] | None = None,
    engine: CampaignEngine | None = None,
    verbose: bool = True,
) -> CampaignSummary:
    """
    Run a deterministic sequential Monte Carlo campaign and write wide CSV.

    Parameters
    ----------
    cases : numpy.ndarray, str, or Path
        Wide cases array (shape ``(N, 13)``) or path to a cases CSV.
    output_path : str or Path
        Wide results CSV path; parent directories are created. Rows are
        flushed after every case.
    law : {"iccm", "iqlaw", "impilgen"}, optional
        Guidance law when ``engine`` is not supplied. Default is ``iccm``.
    gamma : float, optional
        Damping multiplier; default depends on ``law``.
    resume : bool, optional
        Skip rows already present in ``output_path`` for the same
        ``(case_id, law, gamma)`` key and append new rows.
    max_steps, conv_tol : int, float, optional
        Simulator limits passed to :func:`run_case`.
    limit : int, optional
        Run only the first ``limit`` selected cases.
    case_ids : sequence of int, optional
        Restrict to cases whose ``case_id`` is in this set (file order kept).
    engine : CampaignEngine, optional
        Prebuilt engine (used by gamma sweeps); overrides law/gamma/limits.
    verbose : bool, optional
        Print progress and a completion line.

    Returns
    -------
    CampaignSummary
        Counts, status histogram, and elapsed wall time.
    """
    if engine is None:
        engine = CampaignEngine(
            law=law,
            gamma=gamma,
            max_steps=max_steps,
            conv_tol=conv_tol,
        )

    cases_data = _coerce_cases(cases)
    selected = _select_cases(cases_data, limit=limit, case_ids=case_ids)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    completed: set[tuple[int, str, float]] = set()
    file_has_content = output_path.exists() and output_path.stat().st_size > 0
    if resume and file_has_content:
        completed = _load_completed_keys(output_path)
        mode = "a"
        write_header = False
    else:
        mode = "w"
        write_header = True

    if verbose:
        print(
            f"Starting campaign: law={engine.law} gamma={engine.gamma:g} "
            f"selected={len(selected)}/{len(cases_data)} resume={resume} "
            f"max_steps={engine.max_steps} conv_tol={engine.conv_tol} "
            f"-> {output_path}",
            flush=True,
        )

    start = time.perf_counter()
    skipped = 0
    written = 0
    status_counts: dict[str, int] = {}
    progress_every = max(1, len(selected) // 10)

    with output_path.open(mode, newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(WIDE_CSV_COLUMNS)
            f.flush()

        for position, row in enumerate(selected, start=1):
            case_id = round(float(row[0]))
            kep_ch = row[1:7]
            kep_tg = row[7:13]
            key = (case_id, engine.law, engine.gamma)
            if resume and key in completed:
                skipped += 1
                continue
            try:
                result = engine.run_case(kep_ch, kep_tg)
            except Exception as exc:  # noqa: BLE001 - never abort campaign
                result = _exception_result(exc)
            writer.writerow(
                build_row(
                    kep_ch,
                    kep_tg,
                    result,
                    case_id=case_id,
                    law=engine.law,
                    gamma=engine.gamma,
                )
            )
            f.flush()
            completed.add(key)
            written += 1
            status_counts[result.status] = status_counts.get(result.status, 0) + 1
            if verbose and (
                position % progress_every == 0 or position == len(selected)
            ):
                print(
                    f"  processed {position}/{len(selected)} "
                    f"(written={written}, skipped={skipped})",
                    flush=True,
                )

    elapsed = time.perf_counter() - start
    summary = CampaignSummary(
        output_path=output_path,
        law=engine.law,
        gamma=engine.gamma,
        n_total_cases=int(cases_data.shape[0]),
        n_selected=int(selected.shape[0]),
        n_skipped=skipped,
        n_written=written,
        status_counts=status_counts,
        elapsed_s=elapsed,
    )
    if verbose:
        print(
            f"Finished campaign in {elapsed:.2f}s: written={written} "
            f"skipped={skipped} statuses={status_counts} -> {output_path}",
            flush=True,
        )
    return summary


__all__ = [
    "CSV_COLUMNS",
    "LAW_DEFAULTS",
    "LAW_NAMES",
    "LAW_STATE_TYPES",
    "STATUSES",
    "WIDE_CSV_COLUMNS",
    "CampaignEngine",
    "CampaignSummary",
    "CaseResult",
    "CaseSimulation",
    "build_guidance",
    "build_row",
    "keplerian_to_law_state",
    "normalize_law",
    "parse_case_ids",
    "resolve_gamma",
    "run_campaign",
    "run_case",
    "run_case_detailed",
]
