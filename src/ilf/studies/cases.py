"""Wide Monte Carlo case generation (spec D15).

Generates random chaser/target Keplerian element pairs over the wide
low-Earth-orbit envelope used by the reinterpreted Monte Carlo campaign.
All lengths are in metres and all angles in radians. The draw order is
fixed so a given ``numpy`` seed reproduces the same cases exactly.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

CASE_SEED_DEFAULT = 20261231
CASE_METADATA_VERSION = "1.0"

CASE_COLUMNS = [
    "case_id",
    "ch_a",
    "ch_e",
    "ch_i",
    "ch_raan",
    "ch_argp",
    "ch_nu",
    "tg_a",
    "tg_e",
    "tg_i",
    "tg_raan",
    "tg_argp",
    "tg_nu",
]

A_MIN = 7000e3
A_MAX = 12000e3
E_MIN = 0.0
E_MAX = 0.05
I_MIN = 0.0
I_MAX = float(np.pi)
ANGLE_MIN = 0.0
ANGLE_MAX = float(2.0 * np.pi)
RP_MIN = 6878e3

MAX_DELTA_I = float(np.pi / 12.0)
MAX_DELTA_RAAN = float(np.pi / 4.0)
MAX_DELTA_ARGP = float(np.pi / 4.0)

# Draw order per case: target anchor first, then chaser (spec D15).
DRAW_ORDER = [
    "tg_e",
    "tg_a",
    "tg_i",
    "tg_raan",
    "tg_argp",
    "tg_nu",
    "ch_e",
    "ch_a",
    "ch_di",
    "ch_draan",
    "ch_dargp",
    "ch_nu",
]

_TOL_A_M = 1e-6
_TOL_E = 1e-12
_TOL_RP_M = 1e-6
_TOL_ANGLE_RAD = 1e-12


def wrap_to_pi(angle: np.ndarray | float) -> float | np.ndarray:
    """
    Wrap angle(s) to the interval ``[-pi, pi)``.

    Parameters
    ----------
    angle : float or numpy.ndarray
        Angle(s) in radians.

    Returns
    -------
    float or numpy.ndarray
        Equivalent angle(s) in ``[-pi, pi)``.
    """
    arr = np.asarray(angle, dtype=float)
    wrapped = (arr + np.pi) % (2.0 * np.pi) - np.pi
    if arr.ndim == 0:
        return float(wrapped)
    return wrapped


def reflect_inclination(inclination: np.ndarray | float) -> float | np.ndarray:
    """
    Reflect raw inclination(s) into ``[0, pi]`` without clipping.

    Values below zero are negated; values above ``pi`` are reflected as
    ``2*pi - i``. The wide-case generator applies this after adding a
    bounded inclination offset to the target inclination.

    Parameters
    ----------
    inclination : float or numpy.ndarray
        Raw inclination(s) in radians.

    Returns
    -------
    float or numpy.ndarray
        Reflected inclination(s) in ``[0, pi]``.
    """
    arr = np.asarray(inclination, dtype=float)
    reflected = np.where(arr < 0.0, -arr, arr)
    reflected = np.where(reflected > np.pi, 2.0 * np.pi - reflected, reflected)
    if arr.ndim == 0:
        return float(reflected)
    return reflected


def spawn_inclination(
    target_inclination: np.ndarray | float,
    delta_inclination: np.ndarray | float,
) -> float | np.ndarray:
    """Return reflected chaser inclination from anchor plus offset."""
    arr = np.asarray(target_inclination, dtype=float) + np.asarray(
        delta_inclination, dtype=float
    )
    return reflect_inclination(arr)


def circular_offset(
    anchor: np.ndarray | float,
    offset: np.ndarray | float,
) -> float | np.ndarray:
    """Add an offset and wrap the result into ``[0, 2*pi)``.

    Floating-point modulo can return exactly ``2*pi`` (for example a tiny
    negative sum); those values are clamped to ``0.0`` so results always
    satisfy ``0 <= value < 2*pi``.
    """
    two_pi = 2.0 * np.pi
    arr = (np.asarray(anchor, dtype=float) + np.asarray(offset, dtype=float)) % (
        two_pi
    )
    arr = np.where(arr >= two_pi, 0.0, arr)
    if arr.ndim == 0:
        return float(arr)
    return arr


def default_ranges() -> dict[str, list[float]]:
    """Return the sampling ranges recorded in the sidecar metadata."""
    return {
        "a_m": [float(A_MIN), float(A_MAX)],
        "e": [float(E_MIN), float(E_MAX)],
        "i_rad": [float(I_MIN), float(I_MAX)],
        "raan_rad": [float(ANGLE_MIN), float(ANGLE_MAX)],
        "argp_rad": [float(ANGLE_MIN), float(ANGLE_MAX)],
        "nu_rad": [float(ANGLE_MIN), float(ANGLE_MAX)],
    }


def default_bounds() -> dict[str, float]:
    """Return the periapsis and spawn-offset bounds for metadata."""
    return {
        "rp_min_m": float(RP_MIN),
        "delta_i_max_rad": float(MAX_DELTA_I),
        "delta_raan_max_rad": float(MAX_DELTA_RAAN),
        "delta_argp_max_rad": float(MAX_DELTA_ARGP),
    }


def _min_sma(eccentricity: float) -> float:
    """Smallest semi-major axis satisfying both the a and rp floors."""
    return max(A_MIN, RP_MIN / (1.0 - eccentricity))


def generate_cases(n: int, seed: int = CASE_SEED_DEFAULT) -> np.ndarray:
    """
    Generate ``n`` wide campaign cases with a deterministic draw order.

    Parameters
    ----------
    n : int
        Number of cases to generate (must be >= 1).
    seed : int, optional
        Seed passed to ``numpy.random.default_rng``. Default is
        ``20261231``.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(n, 13)`` whose columns match :data:`CASE_COLUMNS`.
        Case IDs are one-based; ``a`` is in metres and angles are radians.
    """
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
        raise TypeError("n must be an integer")
    n_int = int(n)
    if n_int < 1:
        raise ValueError("n must be >= 1")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError("seed must be an integer")

    rng = np.random.default_rng(int(seed))
    data = np.empty((n_int, len(CASE_COLUMNS)), dtype=float)

    for i in range(n_int):
        # Target anchor draw order.
        e_tg = rng.uniform(E_MIN, E_MAX)
        a_tg = rng.uniform(_min_sma(e_tg), A_MAX)
        i_tg = rng.uniform(I_MIN, I_MAX)
        raan_tg = rng.uniform(ANGLE_MIN, ANGLE_MAX)
        argp_tg = rng.uniform(ANGLE_MIN, ANGLE_MAX)
        nu_tg = rng.uniform(ANGLE_MIN, ANGLE_MAX)

        # Chaser draw order around the target anchor.
        e_ch = rng.uniform(E_MIN, E_MAX)
        a_ch = rng.uniform(_min_sma(e_ch), A_MAX)
        delta_i = rng.uniform(-MAX_DELTA_I, MAX_DELTA_I)
        i_ch = spawn_inclination(i_tg, delta_i)
        delta_raan = rng.uniform(-MAX_DELTA_RAAN, MAX_DELTA_RAAN)
        raan_ch = circular_offset(raan_tg, delta_raan)
        delta_argp = rng.uniform(-MAX_DELTA_ARGP, MAX_DELTA_ARGP)
        argp_ch = circular_offset(argp_tg, delta_argp)
        nu_ch = rng.uniform(ANGLE_MIN, ANGLE_MAX)

        data[i] = [
            i + 1,
            a_ch,
            e_ch,
            i_ch,
            raan_ch,
            argp_ch,
            nu_ch,
            a_tg,
            e_tg,
            i_tg,
            raan_tg,
            argp_tg,
            nu_tg,
        ]

    validate_cases(data, require_sequential_ids=True)
    return data


def _raise_first(mask: np.ndarray, message: str) -> None:
    """Raise ``ValueError`` naming the first failing row if any mask is true."""
    bad = np.flatnonzero(mask)
    if bad.size:
        row_index = int(bad[0])
        raise ValueError(f"row {row_index + 1}: {message}")


def validate_cases(
    data: np.ndarray,
    *,
    require_sequential_ids: bool = False,
) -> None:
    """
    Validate all invariants of a wide case array.

    Parameters
    ----------
    data : numpy.ndarray
        Case array with shape ``(N, 13)`` in :data:`CASE_COLUMNS` order.
    require_sequential_ids : bool, optional
        When True, require ``case_id`` to be exactly ``1..N``. Default is
        False (positive unique integer IDs are accepted).

    Raises
    ------
    ValueError
        If the shape, finiteness, ranges, periapsis floor, inclination
        reflection, or spawn-offset bounds are violated.
    """
    arr = np.asarray(data, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != len(CASE_COLUMNS):
        raise ValueError(
            f"cases array must have shape (N, {len(CASE_COLUMNS)}); "
            f"got {arr.shape}"
        )
    if arr.shape[0] == 0:
        return
    if not np.all(np.isfinite(arr)):
        bad_rows = np.flatnonzero(~np.all(np.isfinite(arr), axis=1))
        raise ValueError(f"row {int(bad_rows[0]) + 1}: non-finite value")

    case_ids = arr[:, 0]
    if np.any(case_ids < 1.0) or np.any(case_ids != np.floor(case_ids)):
        _raise_first(
            (case_ids < 1.0) | (case_ids != np.floor(case_ids)),
            "case_id must be a positive integer",
        )
    if np.unique(case_ids).size != case_ids.size:
        _, counts = np.unique(case_ids, return_counts=True)
        if np.any(counts > 1):
            raise ValueError("case_id values must be unique")
    if require_sequential_ids and not np.array_equal(
        case_ids.astype(int), np.arange(1, case_ids.size + 1)
    ):
        raise ValueError("case_id must be sequential 1..N")

    ch_a = arr[:, 1]
    ch_e = arr[:, 2]
    ch_i = arr[:, 3]
    ch_raan = arr[:, 4]
    ch_argp = arr[:, 5]
    ch_nu = arr[:, 6]
    tg_a = arr[:, 7]
    tg_e = arr[:, 8]
    tg_i = arr[:, 9]
    tg_raan = arr[:, 10]
    tg_argp = arr[:, 11]
    tg_nu = arr[:, 12]

    for label, a, e in (("chaser", ch_a, ch_e), ("target", tg_a, tg_e)):
        _raise_first(
            (a < A_MIN - _TOL_A_M) | (a > A_MAX + _TOL_A_M),
            f"{label} semi-major axis outside [{A_MIN}, {A_MAX}] m",
        )
        _raise_first(
            (e < E_MIN - _TOL_E) | (e > E_MAX + _TOL_E),
            f"{label} eccentricity outside [{E_MIN}, {E_MAX}]",
        )
        rp = a * (1.0 - e)
        _raise_first(
            rp < RP_MIN - _TOL_RP_M,
            f"{label} periapsis radius below {RP_MIN} m",
        )

    for label, inc in (("chaser", ch_i), ("target", tg_i)):
        _raise_first(
            (inc < I_MIN - _TOL_ANGLE_RAD) | (inc > I_MAX + _TOL_ANGLE_RAD),
            f"{label} inclination outside [0, pi] rad",
        )

    for label, angle in (
        ("chaser raan", ch_raan),
        ("chaser argp", ch_argp),
        ("chaser nu", ch_nu),
        ("target raan", tg_raan),
        ("target argp", tg_argp),
        ("target nu", tg_nu),
    ):
        _raise_first(
            (angle < ANGLE_MIN - _TOL_ANGLE_RAD) | (angle >= ANGLE_MAX),
            f"{label} outside [0, 2*pi) rad",
        )

    delta_i = np.abs(ch_i - tg_i)
    _raise_first(
        delta_i > MAX_DELTA_I + _TOL_ANGLE_RAD,
        f"|delta i| exceeds {MAX_DELTA_I} rad",
    )
    delta_raan = np.abs(wrap_to_pi(ch_raan - tg_raan))
    _raise_first(
        delta_raan > MAX_DELTA_RAAN + _TOL_ANGLE_RAD,
        f"|wrap(delta raan)| exceeds {MAX_DELTA_RAAN} rad",
    )
    delta_argp = np.abs(wrap_to_pi(ch_argp - tg_argp))
    _raise_first(
        delta_argp > MAX_DELTA_ARGP + _TOL_ANGLE_RAD,
        f"|wrap(delta argp)| exceeds {MAX_DELTA_ARGP} rad",
    )


def metadata_path_for(csv_path: str | Path) -> Path:
    """Return the sidecar metadata path for a cases CSV path."""
    path = Path(csv_path)
    if path.suffix:
        return path.with_suffix(".meta.json")
    return path.with_name(path.name + ".meta.json")


def build_metadata(n: int, seed: int) -> dict[str, Any]:
    """Build the sidecar metadata dictionary for a generated case set."""
    return {
        "version": CASE_METADATA_VERSION,
        "seed": int(seed),
        "count": int(n),
        "ranges": default_ranges(),
        "bounds": default_bounds(),
        "draw_order": list(DRAW_ORDER),
        "columns": list(CASE_COLUMNS),
    }


def write_cases_csv(path: str | Path, data: np.ndarray) -> Path:
    """
    Validate and write a wide cases CSV.

    Parameters
    ----------
    path : str or Path
        Output CSV path; parent directories are created.
    data : numpy.ndarray
        Array with shape ``(N, 13)`` in :data:`CASE_COLUMNS` order.

    Returns
    -------
    Path
        The written CSV path.
    """
    validate_cases(data)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(data, dtype=float)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CASE_COLUMNS)
        for row in arr:
            writer.writerow([int(row[0]), *(float(value) for value in row[1:])])
    return path


def write_cases_metadata(
    csv_path: str | Path,
    *,
    n: int,
    seed: int,
) -> Path:
    """Write the sidecar JSON metadata next to ``csv_path``."""
    meta_path = metadata_path_for(csv_path)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(build_metadata(n, seed), f, indent=2)
        f.write("\n")
    return meta_path


def write_cases(
    path: str | Path,
    n: int,
    seed: int = CASE_SEED_DEFAULT,
) -> tuple[Path, Path]:
    """Generate, validate, and write cases plus sidecar metadata."""
    data = generate_cases(n, seed)
    csv_path = write_cases_csv(path, data)
    meta_path = write_cases_metadata(path, n=n, seed=seed)
    return csv_path, meta_path


def load_cases(
    path: str | Path,
    *,
    validate: bool = True,
) -> np.ndarray:
    """
    Load a wide cases CSV into a numeric array.

    Parameters
    ----------
    path : str or Path
        Cases CSV path.
    validate : bool, optional
        Validate row invariants after loading. Default is True.

    Returns
    -------
    numpy.ndarray
        Array with shape ``(N, 13)`` in :data:`CASE_COLUMNS` order.
    """
    path = Path(path)
    rows: list[list[float]] = []
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError(f"empty cases CSV: {path}") from exc
        if header != CASE_COLUMNS:
            raise ValueError(
                f"unexpected cases CSV header in {path}: expected "
                f"{CASE_COLUMNS}, got {header}"
            )
        for line_number, raw in enumerate(reader, start=2):
            if not raw:
                continue
            if len(raw) != len(CASE_COLUMNS):
                raise ValueError(
                    f"{path}: line {line_number} has {len(raw)} fields; "
                    f"expected {len(CASE_COLUMNS)}"
                )
            try:
                rows.append([float(token) for token in raw])
            except ValueError as exc:
                raise ValueError(
                    f"{path}: line {line_number} contains a non-numeric value"
                ) from exc
    data = np.asarray(rows, dtype=float).reshape(-1, len(CASE_COLUMNS))
    if validate:
        validate_cases(data)
    return data


def load_cases_metadata(csv_path: str | Path) -> dict[str, Any]:
    """Read the sidecar JSON metadata next to a cases CSV."""
    meta_path = metadata_path_for(csv_path)
    with meta_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)
    if not isinstance(metadata, dict):
        raise TypeError(f"metadata in {meta_path} must be a JSON object")
    return metadata
