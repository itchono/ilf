"""Canonical J2 perturbation and secular rates.

All internal quantities use the ILF canonical units defined in
:mod:`ilf.nondim`: length unit ``LU = 6378.137 km`` (Earth equatorial
radius), time unit ``TU = sqrt(LU**3 / MU_EARTH)``, and gravitational
parameter ``mu = 1``. Earth's J2 oblateness coefficient and body radius are
kept as explicit constants so the formulas can be reused with another body or
scaling if desired.

The MEE/LVLH acceleration and secular Keplerian rates are adapted from
``hindsight/dynamics/j2.py`` (same author). Cartesian two-body+J2 states are
propagated with diffrax adaptive integration (:func:`propagate_j2`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np

from .converters import cartesian_to_keplerian, keplerian_to_cartesian
from .nondim import LU, TU

if TYPE_CHECKING:
    from .trajectory import Trajectory

J2_EARTH = 1.08262668e-3
R_EARTH = 6378.137e3  # m, Earth equatorial radius
R_BODY_ND = R_EARTH / LU  # 1.0 in ILF canonical units

# Integer propagation status codes. Ordered so that larger failure codes are
# more severe when aggregating over several propagations.
STATUS_OK = 0
STATUS_DT_ZERO = 1
STATUS_MAX_STEPS = 2
STATUS_SOLVER_FAILED = 3
STATUS_NONFINITE = 4
STATUS_INVALID_DT = 5

_STATUS_NAMES = {
    STATUS_OK: "ok",
    STATUS_DT_ZERO: "dt_zero",
    STATUS_MAX_STEPS: "max_steps",
    STATUS_SOLVER_FAILED: "solver_failed",
    STATUS_NONFINITE: "nonfinite",
    STATUS_INVALID_DT: "invalid_dt",
}

_SOLVERS = {
    "Tsit5": dfx.Tsit5,
    "Dopri5": dfx.Dopri5,
    "Dopri8": dfx.Dopri8,
    "Bosh3": dfx.Bosh3,
}


def status_name(status_code: int | jax.Array) -> str:
    """
    Return the human-readable name for a propagation status code.

    Parameters
    ----------
    status_code : int or jax.Array
        Integer status code produced by :func:`propagate_j2` (concrete; not a
        traced value).

    Returns
    -------
    str
        Status name, e.g. ``"ok"``, ``"dt_zero"``, ``"max_steps"``,
        ``"nonfinite"``.
    """
    return _STATUS_NAMES[int(status_code)]


class J2PropagationResult(NamedTuple):
    """
    Result of :func:`propagate_j2`.

    Attributes
    ----------
    state : jax.Array
        Final canonical Cartesian state ``[x, y, z, vx, vy, vz]``. On failure
        this is the unchanged input state, never an unreported NaN state.
    success : jax.Array
        Boolean scalar; true only when the solve reached ``dt`` with a finite
        state (status ``"ok"`` or ``"dt_zero"``).
    status_code : jax.Array
        Integer status code (``STATUS_*`` constants). JAX-traceable, so it
        can be carried through jitted ``lax.scan``/``lax.cond`` code.
    n_steps : jax.Array
        Number of solver steps taken (accepted plus rejected).
    n_rejected : jax.Array
        Number of rejected solver steps.

    Notes
    -----
    ``status`` is a property that maps ``status_code`` to a human-readable
    string (``"ok"``, ``"dt_zero"``, ``"max_steps"``, ``"solver_failed"``,
    ``"nonfinite"``, ``"invalid_dt"``) for concrete results. Inside traced
    code use ``status_code`` instead.
    """

    state: jax.Array
    success: jax.Array
    status_code: jax.Array
    n_steps: jax.Array
    n_rejected: jax.Array

    @property
    def status(self) -> str:
        """Human-readable status name for a concrete result."""
        return status_name(self.status_code)


def j2_accel_cart(
    state_cart: jax.Array,
    mu: float = 1.0,
    j2: float = J2_EARTH,
    r_body: float = R_EARTH / LU,
) -> jax.Array:
    """
    J2 oblateness acceleration in canonical inertial Cartesian coordinates.

    Parameters
    ----------
    state_cart : jax.Array
        Canonical Cartesian state ``[x, y, z, vx, vy, vz]`` (position in
        ``LU``, velocity in ``LU/TU``; velocity is not used).
    mu : float, optional
        Canonical gravitational parameter. Default is 1.0.
    j2 : float, optional
        J2 coefficient; ``0.0`` disables the perturbation. Default is
        ``J2_EARTH``.
    r_body : float, optional
        Body equatorial radius in canonical length units. Default is
        ``R_EARTH / LU`` (= 1.0 for Earth with ILF units).

    Returns
    -------
    jax.Array
        Perturbing acceleration in canonical inertial coordinates
        (``LU/TU**2``).
    """
    r = state_cart[:3]
    r_vec = jnp.asarray(r)
    r_norm = jnp.linalg.norm(r_vec)
    z2_over_r2 = r_vec[2] ** 2 / r_norm**2
    factor = -1.5 * j2 * mu * r_body**2 / r_norm**5
    return factor * jnp.array(
        [
            r_vec[0] * (1.0 - 5.0 * z2_over_r2),
            r_vec[1] * (1.0 - 5.0 * z2_over_r2),
            r_vec[2] * (3.0 - 5.0 * z2_over_r2),
        ]
    )


def mee_j2_lvlh(
    state_mee: jax.Array,
    mu: float = 1.0,
    j2: float = J2_EARTH,
    r_body: float = R_EARTH / LU,
) -> jax.Array:
    """
    J2 perturbing acceleration in the LVLH frame from MEE.

    The components are ordered ``[radial, transverse, out-of-plane]``, matching
    ``ilf.converters.rot_inertial_lvlh`` columns ``(e_r, e_theta, e_h)``.

    Parameters
    ----------
    state_mee : jax.Array
        Canonical modified equinoctial elements ``[a, f, g, h, k, L]`` with
        semi-major axis in ``LU`` and angles in radians.
    mu : float, optional
        Canonical gravitational parameter. Default is 1.0.
    j2 : float, optional
        J2 coefficient; ``0.0`` disables the perturbation. Default is
        ``J2_EARTH``.
    r_body : float, optional
        Body equatorial radius in canonical length units. Default is
        ``R_EARTH / LU``.

    Returns
    -------
    jax.Array
        Perturbing acceleration in the LVLH frame (``LU/TU**2``).
    """
    a, f, g, h, k, L = state_mee

    p = a * (1.0 - f**2 - g**2)
    q = 1.0 + f * jnp.cos(L) + g * jnp.sin(L)
    r = p / q

    denominator = (1.0 + h**2 + k**2) ** 2
    prefactor = -mu * j2 * r_body**2 / r**4

    h_sin_k_cos = h * jnp.sin(L) - k * jnp.cos(L)
    h_cos_k_sin = h * jnp.cos(L) + k * jnp.sin(L)

    return prefactor * jnp.array(
        [
            1.5 * (1.0 - 12.0 * h_sin_k_cos**2 / denominator),
            12.0 * h_sin_k_cos * h_cos_k_sin / denominator,
            6.0 * (1.0 - h**2 - k**2) * h_sin_k_cos / denominator,
        ]
    )


def kep_secular_j2(
    state_kep: jax.Array,
    mu: float = 1.0,
    j2: float = J2_EARTH,
    r_body: float = R_EARTH / LU,
) -> jax.Array:
    """
    Secular J2 rates in Keplerian elements.

    Only the node (RAAN) and argument of periapsis rates are non-zero; the
    semi-major axis, eccentricity, inclination, and anomaly components are
    returned as zero. This is the standard doubly-averaged first-order J2
    secular model.

    Parameters
    ----------
    state_kep : jax.Array
        Canonical Keplerian elements ``[a, e, i, raan, argp, nu]`` with
        semi-major axis in ``LU`` and angles in radians.
    mu : float, optional
        Canonical gravitational parameter. Default is 1.0.
    j2 : float, optional
        J2 coefficient; ``0.0`` disables the perturbation. Default is
        ``J2_EARTH``.
    r_body : float, optional
        Body equatorial radius in canonical length units. Default is
        ``R_EARTH / LU``.

    Returns
    -------
    jax.Array
        Time derivatives ``[0, 0, 0, d_raan, d_argp, 0]`` in canonical
        element units (``1/TU`` for angles).
    """
    a, e, i = state_kep[:3]

    fac = j2 * r_body**2
    one_minus_e2_sq = (1.0 - e**2) ** 2

    d_raan = (
        -1.5 * fac * jnp.cos(i) / one_minus_e2_sq * jnp.sqrt(mu / a**7)
    )
    d_argp = (
        0.75
        * fac
        * (5.0 * jnp.cos(i) ** 2 - 1.0)
        / one_minus_e2_sq
        * jnp.sqrt(mu / a**7)
    )

    return jnp.array([0.0, 0.0, 0.0, d_raan, d_argp, 0.0])


def predict_target_state_secular_j2(
    target_cart: jax.Array | np.ndarray | Sequence[float],
    tof: float,
    *,
    j2: float = J2_EARTH,
    r_body: float = R_EARTH / LU,
    mu: float = 1.0,
    include_mean_motion_j2: bool = False,
    return_diagnostics: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """
    Predict a target Cartesian state after ``tof`` using secular J2 rates.

    The canonical Cartesian target state is converted to Keplerian elements,
    the node and argument-of-periapsis rates from :func:`kep_secular_j2` are
    applied linearly, and the mean anomaly is advanced by the two-body mean
    motion. With ``include_mean_motion_j2=True`` the first-order secular J2
    mean-anomaly rate correction

    .. math::

        \\dot{M}_{J2} = \\frac{3}{4} n J_2
        \\left(\\frac{R_{body}}{p}\\right)^2 \\sqrt{1 - e^2}
        \\left(3 \\cos^2 i - 1\\right)

    is added to the two-body mean motion ``n`` (same sign convention as the
    standard doubly-averaged first-order J2 secular model; ``p = a(1-e^2)``).
    The correction is disabled by default because this predictor evolves
    osculating elements as if they were mean elements, so the extra
    mean-motion term inherits osculating/mean-mixing caveats.

    Parameters
    ----------
    target_cart : array-like, shape (6,)
        Canonical Cartesian target state ``[x, y, z, vx, vy, vz]`` in
        ``LU`` and ``LU/TU``.
    tof : float
        Propagation time in canonical time units (``TU``). May be negative.
    j2 : float, optional
        J2 coefficient; ``0.0`` reduces to two-body propagation. Default is
        ``J2_EARTH``.
    r_body : float, optional
        Body equatorial radius in canonical length units. Default is
        ``R_EARTH / LU``.
    mu : float, optional
        Canonical gravitational parameter. Default is 1.0.
    include_mean_motion_j2 : bool, optional
        Include the first-order J2 secular mean-anomaly rate term. Default is
        False.
    return_diagnostics : bool, optional
        If True, return ``(predicted_cart, diagnostics)`` where diagnostics
        is a dict with initial/final Keplerian elements, secular rates,
        mean motions, and mean anomalies. Default is False.

    Returns
    -------
    np.ndarray
        Predicted canonical Cartesian state shape ``(6,)``; or a tuple
        ``(predicted_cart, diagnostics)`` when ``return_diagnostics`` is
        True.

    Raises
    ------
    ValueError
        If ``target_cart`` is not a finite 6-vector, parameters are invalid,
        the target orbit is not elliptic (``a <= 0`` or ``e >= 1``), or the
        Kepler equation fails to converge.

    Notes
    -----
    Angles are wrapped to ``[-pi, pi]`` in the returned elements and
    diagnostics. With ``j2=0`` this function matches two-body Lagrange
    propagation of the target to numerical tolerance. This is a first-order
    secular (doubly-averaged) predictor, not a replacement for the numerical
    two-body+J2 propagation in :func:`propagate_j2`; short-period J2
    oscillations are not modeled.
    """
    cart_arr = np.asarray(target_cart, dtype=float)
    if cart_arr.shape != (6,):
        raise ValueError("target_cart must have shape (6,).")
    if not np.all(np.isfinite(cart_arr)):
        raise ValueError("target_cart must be finite.")
    if float(np.linalg.norm(cart_arr[:3])) <= 0.0:
        raise ValueError("target_cart position must be non-zero.")
    if not np.isfinite(float(tof)):
        raise ValueError("tof must be finite.")
    if mu <= 0.0:
        raise ValueError("mu must be > 0")
    if r_body <= 0.0:
        raise ValueError("r_body must be > 0")
    if not np.isfinite(float(j2)):
        raise ValueError("j2 must be finite")

    kep = np.asarray(
        cartesian_to_keplerian(jnp.asarray(cart_arr), float(mu)), dtype=float
    )
    if not np.all(np.isfinite(kep)):
        raise ValueError("target_cart failed Keplerian conversion.")
    a, e, inc, raan, argp, nu = (float(value) for value in kep)
    if a <= 0.0 or e >= 1.0:
        raise ValueError(
            "secular-J2 predictor requires an elliptic target orbit "
            f"(got a={a!r}, e={e!r})."
        )

    rates = np.asarray(
        kep_secular_j2(
            jnp.asarray(kep), mu=float(mu), j2=float(j2), r_body=float(r_body)
        ),
        dtype=float,
    )
    d_raan = float(rates[3])
    d_argp = float(rates[4])

    n = float(np.sqrt(mu / a**3))
    p = a * (1.0 - e**2)
    d_mean_motion_j2 = float(
        0.75
        * n
        * float(j2)
        * (float(r_body) / p) ** 2
        * np.sqrt(1.0 - e**2)
        * (3.0 * np.cos(inc) ** 2 - 1.0)
    )
    n_effective = n + d_mean_motion_j2 if include_mean_motion_j2 else n

    # True anomaly -> mean anomaly at the initial epoch.
    ecc_anomaly0 = 2.0 * np.arctan2(
        np.sqrt(1.0 - e) * np.sin(0.5 * nu),
        np.sqrt(1.0 + e) * np.cos(0.5 * nu),
    )
    mean_anomaly0 = float(ecc_anomaly0 - e * np.sin(ecc_anomaly0))
    mean_anomaly_final = mean_anomaly0 + n_effective * float(tof)

    # Solve Kepler's equation for the final eccentric anomaly (elliptic).
    mean_wrapped = float(
        (mean_anomaly_final + np.pi) % (2.0 * np.pi) - np.pi
    )
    ecc_anomaly = (
        mean_wrapped
        if e < 0.8
        else np.pi * np.sign(mean_wrapped)
    )
    converged = False
    for _ in range(100):
        residual = ecc_anomaly - e * np.sin(ecc_anomaly) - mean_wrapped
        derivative = 1.0 - e * np.cos(ecc_anomaly)
        if derivative == 0.0:
            break
        step = -residual / derivative
        ecc_anomaly += step
        if abs(step) < 1e-14:
            converged = True
            break
    if not converged:
        raise ValueError(
            "Kepler equation did not converge for secular-J2 prediction "
            f"(M={mean_anomaly_final!r}, e={e!r})."
        )

    true_anomaly_final = 2.0 * np.arctan2(
        np.sqrt(1.0 + e) * np.sin(0.5 * ecc_anomaly),
        np.sqrt(1.0 - e) * np.cos(0.5 * ecc_anomaly),
    )
    raan_final = float((raan + d_raan * float(tof) + np.pi) % (2.0 * np.pi) - np.pi)
    argp_final = float((argp + d_argp * float(tof) + np.pi) % (2.0 * np.pi) - np.pi)
    nu_final = float(
        (true_anomaly_final + np.pi) % (2.0 * np.pi) - np.pi
    )
    kep_final = np.array(
        [a, e, inc, raan_final, argp_final, nu_final], dtype=float
    )
    predicted = np.asarray(
        keplerian_to_cartesian(jnp.asarray(kep_final), float(mu)), dtype=float
    )

    if not return_diagnostics:
        return predicted
    diagnostics = {
        "initial_kep": kep,
        "final_kep": kep_final,
        "rates": rates,
        "d_raan": d_raan,
        "d_argp": d_argp,
        "mean_motion": n,
        "d_mean_motion_j2": d_mean_motion_j2,
        "mean_motion_effective": float(n_effective),
        "initial_mean_anomaly": mean_anomaly0,
        "final_mean_anomaly": float(mean_anomaly_final),
        "semi_latus_rectum": float(p),
        "tof": float(tof),
        "j2": float(j2),
        "r_body": float(r_body),
        "mu": float(mu),
        "include_mean_motion_j2": bool(include_mean_motion_j2),
    }
    return predicted, diagnostics


def cartesian_j2_rhs(
    state_cart: jax.Array,
    mu: float = 1.0,
    j2: float = J2_EARTH,
    r_body: float = R_BODY_ND,
) -> jax.Array:
    """
    Two-body plus J2 Cartesian equations of motion (canonical units).

    Parameters
    ----------
    state_cart : jax.Array
        Canonical Cartesian state ``[x, y, z, vx, vy, vz]``.
    mu : float, optional
        Canonical gravitational parameter. Default is 1.0.
    j2 : float, optional
        J2 coefficient; ``0.0`` disables the perturbation. Default is
        ``J2_EARTH``.
    r_body : float, optional
        Body equatorial radius in canonical length units. Default is
        ``R_EARTH / LU``.

    Returns
    -------
    jax.Array
        Time derivative ``[vx, vy, vz, ax, ay, az]`` in canonical units.
    """
    r = state_cart[:3]
    v = state_cart[3:]
    r_norm = jnp.linalg.norm(r)
    accel = -mu * r / r_norm**3 + j2_accel_cart(
        state_cart, mu=mu, j2=j2, r_body=r_body
    )
    return jnp.concatenate([v, accel])


@jax.jit(
    static_argnames=(
        "mu",
        "r_body",
        "rtol",
        "atol",
        "max_steps",
        "solver",
    )
)
def propagate_j2(
    dt: float,
    cart0: jax.Array,
    *,
    j2: float = J2_EARTH,
    mu: float = 1.0,
    r_body: float = R_EARTH / LU,
    rtol: float = 1e-8,
    atol: float = 1e-8,
    max_steps: int = 4096,
    solver: str = "Tsit5",
) -> J2PropagationResult:
    """
    Propagate a canonical Cartesian state under two-body + J2 adaptively.

    Uses diffrax with ``ODETerm``, an explicit Runge-Kutta solver (``Tsit5``
    by default), a ``PIDController(rtol=rtol, atol=atol, pcoeff=0.2,
    icoeff=0.4)``, ``SaveAt(t1=True)``, and ``throw=False``. The initial step
    size is ``sign(dt) * min(|dt|, T / 10)``, where ``T`` is the osculating
    two-body period (falling back to the radius time scale for unbound states).

    Parameters
    ----------
    dt : float
        Propagation interval in canonical time units (``TU``). May be
        negative for backward integration; zero returns the input state.
    cart0 : jax.Array
        Canonical Cartesian state ``[x, y, z, vx, vy, vz]``.
    j2 : float, optional
        J2 coefficient; ``0.0`` disables the perturbation. Treated as a
        traced scalar so J2-on and J2-off calls share one compiled solve.
        Default is ``J2_EARTH``.
    mu : float, optional
        Canonical gravitational parameter. Static for JIT. Default is 1.0.
    r_body : float, optional
        Body equatorial radius in canonical length units. Static for JIT.
        Default is ``R_EARTH / LU``.
    rtol : float, optional
        Relative tolerance of the adaptive step-size controller. Static for
        JIT. Default is 1e-8.
    atol : float, optional
        Absolute tolerance of the adaptive step-size controller. Static for
        JIT. Default is 1e-8.
    max_steps : int, optional
        Maximum number of solver steps before reporting a ``"max_steps"``
        failure. Static for JIT. Default is 4096.
    solver : {"Tsit5", "Dopri5", "Dopri8", "Bosh3"}, optional
        Diffrax explicit Runge-Kutta solver name. Static for JIT. Default is
        ``"Tsit5"``.

    Returns
    -------
    J2PropagationResult
        Namedtuple ``(state, success, status_code, n_steps, n_rejected)``;
        ``status`` is a human-readable property (``"ok"``, ``"dt_zero"``,
        ``"max_steps"``, ``"solver_failed"``, ``"nonfinite"``,
        ``"invalid_dt"``).

    Notes
    -----
    Failures are explicit and never silently propagate NaN or a partial
    trajectory: on any failure the returned ``state`` is the unchanged input
    ``cart0`` and ``success`` is false. ``dt == 0`` returns ``cart0`` with
    ``success=True`` and status ``"dt_zero"``.

    ``mu``, ``r_body``, ``rtol``, ``atol``, ``max_steps``, and ``solver`` are
    static for JIT while ``dt``, ``cart0``, and ``j2`` are traced. The result
    is a JAX pytree, so this function can be called inside jitted
    ``lax.scan``/``lax.cond`` bodies. Inside traced code use
    ``result.status_code`` (integer array), not the string ``result.status``.
    """
    if solver not in _SOLVERS:
        raise ValueError(
            f"Unknown solver {solver!r}; expected one of {tuple(_SOLVERS)}."
        )
    if max_steps < 1:
        raise ValueError("max_steps must be >= 1")
    if rtol <= 0.0 or atol <= 0.0:
        raise ValueError("rtol and atol must be > 0")
    if mu <= 0.0:
        raise ValueError("mu must be > 0")

    dt = jnp.asarray(dt)
    cart0 = jnp.asarray(cart0)
    finite_dt = jnp.isfinite(dt)
    r0 = jnp.linalg.norm(cart0[:3])
    finite_state = jnp.all(jnp.isfinite(cart0)) & (r0 > 0.0)
    valid = finite_dt & finite_state

    def invalid_branch(y0: jax.Array) -> J2PropagationResult:
        code = jnp.where(
            finite_dt,
            jnp.int32(STATUS_NONFINITE),
            jnp.int32(STATUS_INVALID_DT),
        )
        return J2PropagationResult(
            state=y0,
            success=jnp.asarray(False, dtype=jnp.bool_),
            status_code=code,
            n_steps=jnp.asarray(0, dtype=jnp.int32),
            n_rejected=jnp.asarray(0, dtype=jnp.int32),
        )

    def valid_branch(y0: jax.Array) -> J2PropagationResult:
        r_mag = jnp.linalg.norm(y0[:3])
        v2 = jnp.dot(y0[3:], y0[3:])
        energy = 0.5 * v2 - mu / r_mag
        a = jnp.where(energy < 0.0, -mu / (2.0 * energy), r_mag)
        period = 2.0 * jnp.pi * jnp.sqrt(jnp.maximum(a, 1e-12) ** 3 / mu)
        dt_abs = jnp.abs(dt)
        dt0_mag = jnp.minimum(dt_abs, period / 10.0)
        dt0_mag = jnp.where(dt0_mag > 0.0, dt0_mag, dt_abs)
        dt0 = jnp.sign(dt) * dt0_mag

        def zero_branch(y: jax.Array) -> J2PropagationResult:
            return J2PropagationResult(
                state=y,
                success=jnp.asarray(True, dtype=jnp.bool_),
                status_code=jnp.int32(STATUS_DT_ZERO),
                n_steps=jnp.asarray(0, dtype=jnp.int32),
                n_rejected=jnp.asarray(0, dtype=jnp.int32),
            )

        def solve_branch(y: jax.Array) -> J2PropagationResult:
            def rhs(t, y_, args):
                return cartesian_j2_rhs(y_, mu=mu, j2=args, r_body=r_body)

            term = dfx.ODETerm(rhs)
            controller = dfx.PIDController(
                rtol=rtol, atol=atol, pcoeff=0.2, icoeff=0.4
            )
            sol = dfx.diffeqsolve(
                term,
                _SOLVERS[solver](),
                jnp.asarray(0.0),
                dt,
                dt0,
                y,
                args=jnp.asarray(j2),
                saveat=dfx.SaveAt(t1=True),
                stepsize_controller=controller,
                max_steps=max_steps,
                throw=False,
            )
            y_final = sol.ys[0]
            reached = sol.result == dfx.RESULTS.successful
            finite_out = jnp.all(jnp.isfinite(y_final))
            is_max_steps = sol.result == dfx.RESULTS.max_steps_reached
            is_nonfinite = sol.result == dfx.RESULTS.nonfinite
            code = jnp.where(
                reached,
                jnp.where(
                    finite_out,
                    jnp.int32(STATUS_OK),
                    jnp.int32(STATUS_NONFINITE),
                ),
                jnp.where(
                    is_max_steps,
                    jnp.int32(STATUS_MAX_STEPS),
                    jnp.where(
                        is_nonfinite,
                        jnp.int32(STATUS_NONFINITE),
                        jnp.int32(STATUS_SOLVER_FAILED),
                    ),
                ),
            )
            ok = reached & finite_out
            return J2PropagationResult(
                state=jnp.where(ok, y_final, y),
                success=ok,
                status_code=code,
                n_steps=jnp.asarray(sol.stats["num_steps"], dtype=jnp.int32),
                n_rejected=jnp.asarray(
                    sol.stats["num_rejected_steps"], dtype=jnp.int32
                ),
            )

        return jax.lax.cond(dt == 0.0, zero_branch, solve_branch, y0)

    return jax.lax.cond(valid, valid_branch, invalid_branch, cart0)


def sample_j2_trajectory(
    cart0: jax.Array | np.ndarray | Sequence[float],
    times: jax.Array | np.ndarray | Sequence[float],
    *,
    impulse_times: jax.Array | np.ndarray | Sequence[float] | None = None,
    impulse_vals: jax.Array | np.ndarray | None = None,
    j2: float = J2_EARTH,
    mu: float = 1.0,
    r_body: float = R_EARTH / LU,
    rtol: float = 1e-8,
    atol: float = 1e-8,
    max_steps: int = 4096,
    solver: str = "Tsit5",
    metadata: Mapping[str, Any] | None = None,
) -> Trajectory:
    """
    Sample a J2-propagated trajectory at requested times in SI units.

    This is the J2-aware trajectory sampler for plotting and verification.
    It propagates the Cartesian state sequentially between requested sample
    epochs with :func:`propagate_j2` (adaptive diffrax integration) rather
    than using the analytic two-body
    :meth:`ilf.sequence.ImpulseSequence.sample_trajectory`; no two-body
    interpolation is used when J2 is enabled. Impulses are applied
    instantaneously in the inertial frame at their epochs. At an exact
    impulse epoch the returned state is the post-impulse state, matching
    :meth:`ImpulseSequence.sample_trajectory`.

    Parameters
    ----------
    cart0 : array-like, shape (6,)
        Initial Cartesian state ``[x, y, z, vx, vy, vz]`` in metres and
        metres per second.
    times : array-like, shape (N,)
        Non-negative, non-decreasing sample epochs in seconds.
    impulse_times : array-like, shape (n,), optional
        Non-negative, non-decreasing impulse epochs in seconds. Must be
        provided together with ``impulse_vals`` when non-empty.
    impulse_vals : array-like, shape (n, 3), optional
        Inertial delta-v vectors in metres per second.
    j2 : float, optional
        J2 coefficient; ``0.0`` propagates pure two-body motion through the
        same adaptive provider. Default is ``J2_EARTH``.
    mu : float, optional
        Canonical gravitational parameter passed to :func:`propagate_j2`.
        Default is 1.0.
    r_body : float, optional
        Body equatorial radius in canonical length units. Default is
        ``R_EARTH / LU``.
    rtol, atol : float, optional
        Adaptive relative and absolute tolerances. Default is 1e-8.
    max_steps : int, optional
        Maximum solver steps per propagated sample interval. Default is
        4096.
    solver : {"Tsit5", "Dopri5", "Dopri8", "Bosh3"}, optional
        Diffrax explicit Runge-Kutta solver name. Default is ``"Tsit5"``.
    metadata : mapping, optional
        Extra metadata merged into the returned trajectory metadata.

    Returns
    -------
    ilf.trajectory.Trajectory
        Cartesian SI trajectory at ``times`` (seconds, metres, metres per
        second). ``metadata["trajectory_source"]`` is
        ``"j2_propagated_cartesian"`` and includes propagation statistics.

    Raises
    ------
    ValueError
        If inputs have invalid shapes, are non-finite, have negative or
        decreasing times, or use an unknown solver.
    RuntimeError
        If any :func:`propagate_j2` call fails; the failing status is
        reported explicitly rather than silently emitting an unpropagated
        or NaN state.
    """
    from .trajectory import Trajectory

    if solver not in _SOLVERS:
        raise ValueError(
            f"Unknown solver {solver!r}; expected one of {tuple(_SOLVERS)}."
        )
    if max_steps < 1:
        raise ValueError("max_steps must be >= 1")
    if rtol <= 0.0 or atol <= 0.0:
        raise ValueError("rtol and atol must be > 0")
    if mu <= 0.0:
        raise ValueError("mu must be > 0")
    if r_body <= 0.0:
        raise ValueError("r_body must be > 0")
    if not np.isfinite(float(j2)):
        raise ValueError("j2 must be finite")

    cart0_arr = np.asarray(cart0, dtype=float)
    if cart0_arr.shape != (6,):
        raise ValueError("cart0 must have shape (6,).")
    if not np.all(np.isfinite(cart0_arr)):
        raise ValueError("cart0 must be finite.")
    if float(np.linalg.norm(cart0_arr[:3])) <= 0.0:
        raise ValueError("cart0 position must be non-zero.")

    times_arr = np.atleast_1d(np.asarray(times, dtype=float))
    if times_arr.ndim != 1 or times_arr.size == 0:
        raise ValueError("times must be a non-empty 1D array.")
    if not np.all(np.isfinite(times_arr)):
        raise ValueError("times must be finite.")
    if np.any(times_arr < 0.0):
        raise ValueError("times must be non-negative.")
    if np.any(np.diff(times_arr) < 0.0):
        raise ValueError("times must be non-decreasing.")

    if impulse_times is None:
        impulse_times_arr = np.zeros((0,), dtype=float)
    else:
        impulse_times_arr = np.atleast_1d(
            np.asarray(impulse_times, dtype=float)
        )
    if impulse_vals is None:
        impulse_vals_arr = np.zeros((0, 3), dtype=float)
    else:
        impulse_vals_arr = np.asarray(impulse_vals, dtype=float)

    if impulse_times_arr.ndim != 1:
        raise ValueError("impulse_times must be a 1D array.")
    if impulse_times_arr.size == 0:
        if impulse_vals_arr.size != 0:
            raise ValueError(
                "impulse_vals must be empty when impulse_times is empty."
            )
        impulse_vals_arr = np.zeros((0, 3), dtype=float)
    else:
        if impulse_vals_arr.shape != (impulse_times_arr.size, 3):
            raise ValueError(
                "impulse_vals must have shape (n, 3) matching impulse_times."
            )
        if not (
            np.all(np.isfinite(impulse_times_arr))
            and np.all(np.isfinite(impulse_vals_arr))
        ):
            raise ValueError("impulse_times and impulse_vals must be finite.")
        if np.any(impulse_times_arr < 0.0):
            raise ValueError("impulse_times must be non-negative.")
        if np.any(np.diff(impulse_times_arr) < 0.0):
            raise ValueError("impulse_times must be non-decreasing.")

    lu = float(LU)
    tu = float(TU)
    cart0_nd = jnp.asarray(
        np.concatenate(
            [cart0_arr[:3] / lu, cart0_arr[3:] * tu / lu]
        )
    )
    times_nd = times_arr / tu
    impulse_times_nd = impulse_times_arr / tu
    impulse_vals_nd = impulse_vals_arr * tu / lu

    stats = {
        "n_propagations": 0,
        "total_solver_steps": 0,
        "max_solver_steps": 0,
        "total_rejected_steps": 0,
    }

    def _propagate(dt_nd: float, state_nd: jax.Array) -> jax.Array:
        result = propagate_j2(
            dt_nd,
            state_nd,
            j2=float(j2),
            mu=float(mu),
            r_body=float(r_body),
            rtol=float(rtol),
            atol=float(atol),
            max_steps=int(max_steps),
            solver=str(solver),
        )
        n_steps = int(result.n_steps)
        n_rejected = int(result.n_rejected)
        stats["n_propagations"] += 1
        stats["total_solver_steps"] += n_steps
        stats["max_solver_steps"] = max(stats["max_solver_steps"], n_steps)
        stats["total_rejected_steps"] += n_rejected
        if not bool(result.success):
            raise RuntimeError(
                "J2 trajectory propagation failed with status "
                f"{result.status!r} (dt={dt_nd}, solver={solver}, "
                f"rtol={rtol:g}, atol={atol:g}, max_steps={max_steps})."
            )
        return result.state

    states_nd = np.empty((times_arr.size, 6), dtype=float)
    current_t = 0.0
    current_state = cart0_nd
    impulse_idx = 0
    n_impulses = impulse_times_nd.size

    for idx, sample_t in enumerate(times_nd):
        sample_t = float(sample_t)
        while (
            impulse_idx < n_impulses
            and float(impulse_times_nd[impulse_idx]) <= sample_t
        ):
            impulse_t = float(impulse_times_nd[impulse_idx])
            if impulse_t > current_t:
                current_state = _propagate(impulse_t - current_t, current_state)
                current_t = impulse_t
            current_state = current_state.at[3:6].add(
                jnp.asarray(impulse_vals_nd[impulse_idx])
            )
            impulse_idx += 1
        if sample_t > current_t:
            current_state = _propagate(sample_t - current_t, current_state)
            current_t = sample_t
        states_nd[idx] = np.asarray(current_state, dtype=float)

    states_si = np.empty_like(states_nd)
    states_si[:, :3] = states_nd[:, :3] * lu
    states_si[:, 3:] = states_nd[:, 3:] * lu / tu
    out_metadata: dict[str, Any] = {
        "trajectory_source": "j2_propagated_cartesian",
        "j2": float(j2),
        "j2_active": bool(float(j2) != 0.0),
        "solver": str(solver),
        "rtol": float(rtol),
        "atol": float(atol),
        "max_steps": int(max_steps),
        "n_propagations": int(stats["n_propagations"]),
        "total_solver_steps": int(stats["total_solver_steps"]),
        "max_solver_steps": int(stats["max_solver_steps"]),
        "total_rejected_steps": int(stats["total_rejected_steps"]),
    }
    if metadata is not None:
        out_metadata.update(dict(metadata))
    return Trajectory(
        times=times_arr,
        states=states_si,
        state_type="cartesian",
        metadata=out_metadata,
    )
