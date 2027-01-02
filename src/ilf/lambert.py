# direct copy of solver from https://github.com/jorgepiloto/lamberthub, modified for JAX

import jax
import jax.numpy as jnp


@jax.jit(static_argnames=["revs", "is_low_path"])
def solve_lambert(
    r1, r2, tof, mu, revs: int = 0, is_low_path: bool = True
):
    """
    Solve Lambert's problem with a simple interface to :func:`izzo2015`.

    Parameters
    ----------
    r1, r2 : jax.Array
        Initial and final position vectors.
    tof : float
        Time of flight.
    mu : float
        Gravitational parameter.
    revs : int, optional
        Number of complete revolutions. Default is 0.
    is_low_path : bool, optional
        Select the low-path solution when two multi-rev paths exist.
        Default is ``True`` (the original behavior).

    Returns
    -------
    v1, v2 : jax.Array
        Initial and final velocity vectors.

    Notes
    -----
    Infeasible multi-revolution inputs are not rejected by the solver and may
    produce non-finite or incorrect branches. Callers should validate the
    solution by propagating ``(r1, v1)`` for ``tof``.
    """
    # simpler interface to izzo2015
    v1, v2 = izzo2015(
        mu,
        r1,
        r2,
        tof,
        M=revs,
        is_prograde=True,
        is_low_path=is_low_path,
    )
    return v1, v2


def izzo2015(
    mu,
    r1,
    r2,
    tof,
    M=0,
    is_prograde=True,
    is_low_path=True,
    maxiter=35,
    atol=1e-5,
    rtol=1e-7,
):
    r"""
    Solves Lambert problem using Izzo's devised algorithm.

    Parameters
    ----------
    mu: float
        Gravitational parameter, equivalent to :math:`GM` of attractor body.
    r1: numpy.array
        Initial position vector.
    r2: numpy.array
        Final position vector.
    M: int
        Number of revolutions. Must be equal or greater than 0 value.
    is_prograde: bool
        If `True`, specifies prograde motion. Otherwise, retrograde motion is imposed.
    is_low_path: bool
        If two solutions are available, it selects between high or low path.
    maxiter: int
        Maximum number of iterations.
    atol: float
        Absolute tolerance.
    rtol: float
        Relative tolerance.

    Returns
    -------
    v1: numpy.array
        Initial velocity vector.
    v2: numpy.array
        Final velocity vector.
    numiter: list
        Number of iterations.

    Notes
    -----
    This is the algorithm devised by Dario Izzo[1] in 2015. It inherits from
    the one developed by Lancaster[2] during the 60s, following the universal
    formulae approach. It is one of the most modern solvers, being a complete
    Lambert's problem solver (zero and Multiple-revolution solutions). It shows
    high performance and robustness while requiring no more than four iterations
    to reach a solution.

    JIT-compatible value-dependent control flow cannot raise ordinary Python
    exceptions. Callers must provide feasible inputs and choose iteration
    limits and tolerances that allow the solver to converge.

    All credits of the implementation go to Juan Luis Cano Rodríguez and the
    poliastro development team, from which this routine inherits. Some changes
    were made to adapt it to `lamberthub` API. In addition, the hypergeometric
    function is the one from SciPy.

    Copyright (c) 2012-2021 Juan Luis Cano Rodríguez and the poliastro development team

    References
    ----------
    [1] Izzo, D. (2015). Revisiting Lambert’s problem. Celestial Mechanics
           and Dynamical Astronomy, 121(1), 1-15.

    [2] Lancaster, E. R., & Blanchard, R. C. (1969). A unified form of
           Lambert's theorem (Vol. 5368). National Aeronautics and Space
           Administration.

    """
    # Check that input parameters are safe
    # assert_parameters_are_valid(mu, r1, r2, tof, M)

    # Chord
    c = r2 - r1
    c_norm, r1_norm, r2_norm = (
        jnp.linalg.norm(c),
        jnp.linalg.norm(r1),
        jnp.linalg.norm(r2),
    )

    # Semiperimeter
    s = (r1_norm + r2_norm + c_norm) * 0.5

    # Versors
    i_r1, i_r2 = r1 / r1_norm, r2 / r2_norm
    i_h = jnp.cross(i_r1, i_r2)
    i_h = i_h / jnp.linalg.norm(i_h)

    # Geometry of the problem
    ll = jnp.sqrt(1 - jnp.minimum(1.0, c_norm / s))

    # Compute the fundamental tangential directions
    def retrograde_geometry(ll):
        return -ll, jnp.cross(i_r1, i_h), jnp.cross(i_r2, i_h)

    def prograde_geometry(ll):
        return ll, jnp.cross(i_h, i_r1), jnp.cross(i_h, i_r2)

    ll, i_t1, i_t2 = jax.lax.cond(
        i_h[2] < 0, retrograde_geometry, prograde_geometry, ll
    )

    def retrograde_transfer(geometry):
        ll, i_t1, i_t2 = geometry
        return -ll, -i_t1, -i_t2

    ll, i_t1, i_t2 = jax.lax.cond(
        is_prograde,
        lambda geometry: geometry,
        retrograde_transfer,
        (ll, i_t1, i_t2),
    )

    # Non dimensional time of flight
    T = jnp.sqrt(2 * mu / s**3) * tof

    # Find solutions and filter them
    x, y = _find_xy(ll, T, M, maxiter, atol, rtol, is_low_path)

    # Reconstruct
    gamma = jnp.sqrt(mu * s / 2)
    rho = (r1_norm - r2_norm) / c_norm
    sigma = jnp.sqrt(1 - rho**2)

    # Compute the radial and tangential components at initial and final
    # position vectors
    V_r1, V_r2, V_t1, V_t2 = _reconstruct(x, y, r1_norm, r2_norm, ll, gamma, rho, sigma)

    # Solve for the initial and final velocity
    v1 = V_r1 * (r1 / r1_norm) + V_t1 * i_t1
    v2 = V_r2 * (r2 / r2_norm) + V_t2 * i_t2
    return v1, v2


def _reconstruct(x, y, r1, r2, ll, gamma, rho, sigma):
    """Reconstruct solution velocity vectors."""
    V_r1 = gamma * ((ll * y - x) - rho * (ll * y + x)) / r1
    V_r2 = -gamma * ((ll * y - x) + rho * (ll * y + x)) / r2
    V_t1 = gamma * sigma * (y + ll * x) / r1
    V_t2 = gamma * sigma * (y + ll * x) / r2
    return [V_r1, V_r2, V_t1, V_t2]


def _find_xy(ll, T, M, maxiter, atol, rtol, is_low_path):
    """Computes all x, y for given number of revolutions."""

    M_max = jnp.floor(T / jnp.pi)
    T_00 = jnp.arccos(ll) + ll * jnp.sqrt(1 - ll**2)  # T_xM

    # Refine maximum number of revolutions if necessary
    def refine_maximum_revolutions(M_max):
        _, T_min = _compute_T_min(ll, M_max, maxiter, atol, rtol)
        return jax.lax.cond(
            T < T_min, lambda value: value - 1, lambda value: value, M_max
        )

    M_max = jax.lax.cond(
        jnp.logical_and(T < T_00 + M_max * jnp.pi, M_max > 0),
        refine_maximum_revolutions,
        lambda value: value,
        M_max,
    )

    # Initial guess
    x_0 = _initial_guess(T, ll, M, is_low_path)

    # Start Householder iterations from x_0 and find x, y
    x = _householder(x_0, T, ll, M, atol, rtol, maxiter)
    y = _compute_y(x, ll)

    return x, y


def _compute_y(x, ll):
    """Computes y."""
    return jnp.sqrt(1 - ll**2 * (1 - x**2))


def _compute_psi(x, y, ll):
    """Computes psi.

    "The auxiliary angle psi is computed using Eq.(17) by the appropriate
    inverse function"

    """

    def elliptic(_):
        # Elliptic motion
        # Use arc cosine to avoid numerical errors
        return jnp.arccos(x * y + ll * (1 - x**2))

    def hyperbolic(_):
        # Hyperbolic motion
        # The hyperbolic sine is bijective
        return jnp.arcsinh((y - x * ll) * jnp.sqrt(x**2 - 1))

    return jax.lax.cond(
        jnp.logical_and(x >= -1, x < 1),
        elliptic,
        lambda _: jax.lax.cond(x > 1, hyperbolic, lambda __: jnp.zeros_like(x), None),
        None,
    )


def _tof_equation(x, T0, ll, M):
    """Time of flight equation."""
    return _tof_equation_y(x, _compute_y(x, ll), T0, ll, M)


def _tof_equation_y(x, y, T0, ll, M):
    """Time of flight equation with externally computated y."""

    def near_parabolic(_):
        eta = y - ll * x
        S_1 = (1 - ll - x * eta) * 0.5
        Q = 4 / 3 * hyp2f1b(S_1)

        return (eta**3 * Q + 4 * ll * eta) * 0.5

    def general(_):
        psi = _compute_psi(x, y, ll)
        return ((psi + M * jnp.pi) / jnp.sqrt(jnp.abs(1 - x**2)) - x + ll * y) / (
            1 - x**2
        )

    use_near_parabolic = jnp.logical_and(
        M == 0, jnp.logical_and(x > jnp.sqrt(0.6), x < jnp.sqrt(1.4))
    )
    return jax.lax.cond(use_near_parabolic, near_parabolic, general, None) - T0


def _tof_equation_p(x, y, T, ll):
    """First derivative of Izzo's time-of-flight equation."""
    return (3 * T * x - 2 + 2 * ll**3 * x / y) / (1 - x**2)


def _tof_equation_p2(x, y, T, dT, ll):
    """Second derivative of Izzo's time-of-flight equation."""
    return (3 * T + 5 * x * dT + 2 * (1 - ll**2) * ll**3 / y**3) / (1 - x**2)


def _tof_equation_p3(x, y, _, dT, ddT, ll):
    """Third derivative of Izzo's time-of-flight equation."""
    return (7 * x * ddT + 8 * dT - 6 * (1 - ll**2) * ll**5 * x / y**5) / (1 - x**2)


def _compute_T_min(ll, M, maxiter, atol, rtol):
    """Compute minimum T."""

    def at_unit_ll(_):
        x_T_min = jnp.zeros_like(ll)
        return x_T_min, _tof_equation(x_T_min, 0.0, ll, M)

    def below_unit_ll(_):
        def zero_revolutions(__):
            return jnp.full_like(ll, jnp.inf), jnp.zeros_like(ll)

        def multiple_revolutions(__):
            # Set x_i > 0 to avoid problems at ll = -1
            x_i = 0.1
            T_i = _tof_equation(x_i, 0.0, ll, M)
            x_T_min = _halley(x_i, T_i, ll, atol, rtol, maxiter)
            return x_T_min, _tof_equation(x_T_min, 0.0, ll, M)

        return jax.lax.cond(M == 0, zero_revolutions, multiple_revolutions, None)

    return jax.lax.cond(ll == 1, at_unit_ll, below_unit_ll, None)


def _initial_guess(T, ll, M, is_low_path):
    """Initial guess."""

    def single_revolution(_):
        # Single revolution
        T_0 = jnp.arccos(ll) + ll * jnp.sqrt(1 - ll**2) + M * jnp.pi  # Equation 19
        T_1 = 2 * (1 - ll**3) / 3  # Equation 21

        def long_time(__):
            return (T_0 / T) ** (2 / 3) - 1

        def shorter_time(__):
            def short_time(___):
                return 5 / 2 * T_1 / T * (T_1 - T) / (1 - ll**5) + 1

            def intermediate_time(___):
                # This is the condition T_1 < T < T_0
                # Corrected initial guess for piecewise equation right after
                # expression (30) in the original paper is incorrect.
                # See https://github.com/poliastro/poliastro/issues/1362
                return jnp.exp(jnp.log(2) * jnp.log(T / T_0) / jnp.log(T_1 / T_0)) - 1

            return jax.lax.cond(T < T_1, short_time, intermediate_time, None)

        return jax.lax.cond(T >= T_0, long_time, shorter_time, None)

    def multiple_revolutions(_):
        # Multiple revolution
        x_0l = (((M * jnp.pi + jnp.pi) / (8 * T)) ** (2 / 3) - 1) / (
            ((M * jnp.pi + jnp.pi) / (8 * T)) ** (2 / 3) + 1
        )
        x_0r = (((8 * T) / (M * jnp.pi)) ** (2 / 3) - 1) / (
            ((8 * T) / (M * jnp.pi)) ** (2 / 3) + 1
        )

        # Filter out the solution
        return jax.lax.cond(
            is_low_path,
            lambda _: jnp.maximum(x_0l, x_0r),
            lambda _: jnp.minimum(x_0l, x_0r),
            None,
        )

    return jax.lax.cond(M == 0, single_revolution, multiple_revolutions, None)


def _halley(p0, T0, ll, atol, rtol, maxiter):
    """Find a minimum of time of flight equation using the Halley method.

    Note
    ----
    This function is private because it assumes a calling convention specific to
    this module and is not really reusable.

    """

    def condition(carry):
        iteration, _, converged = carry
        return jnp.logical_and(iteration < maxiter, jnp.logical_not(converged))

    def step(carry):
        iteration, p0, _ = carry
        y = _compute_y(p0, ll)
        fder = _tof_equation_p(p0, y, T0, ll)
        fder2 = _tof_equation_p2(p0, y, T0, fder, ll)
        fder3 = _tof_equation_p3(p0, y, T0, fder, fder2, ll)

        # Halley step (cubic)
        p = p0 - 2 * fder * fder2 / (2 * fder2**2 - fder * fder3)

        converged = jnp.abs(p - p0) < rtol * jnp.abs(p0) + atol
        return iteration + 1, p, converged

    _, p, _ = jax.lax.while_loop(
        condition, step, (jnp.asarray(0), p0, jnp.asarray(False))
    )
    return p


def _householder(p0, T0, ll, M, atol, rtol, maxiter):
    """Find a zero of time of flight equation using the Householder method.

    Note
    ----
    This function is private because it assumes a calling convention specific to
    this module and is not really reusable.

    """

    def condition(carry):
        iteration, _, converged = carry
        return jnp.logical_and(iteration < maxiter, jnp.logical_not(converged))

    def step(carry):
        iteration, p0, _ = carry
        y = _compute_y(p0, ll)
        fval = _tof_equation_y(p0, y, T0, ll, M)
        T = fval + T0
        fder = _tof_equation_p(p0, y, T, ll)
        fder2 = _tof_equation_p2(p0, y, T, fder, ll)
        fder3 = _tof_equation_p3(p0, y, T, fder, fder2, ll)

        # Householder step (quartic)
        p = p0 - fval * (
            (fder**2 - fval * fder2 / 2)
            / (fder * (fder**2 - fval * fder2) + fder3 * fval**2 / 6)
        )

        converged = jnp.abs(p - p0) < rtol * jnp.abs(p0) + atol
        return iteration + 1, p, converged

    _, p, _ = jax.lax.while_loop(
        condition, step, (jnp.asarray(0), p0, jnp.asarray(False))
    )
    return p


def hyp2f1b(x):
    """Hypergeometric function 2F1(3, 1, 5/2, x), see [Battin].

    Notes
    -----
    More information about hypergeometric function can be checked at
    https://en.wikipedia.org/wiki/Hypergeometric_function

    """

    def series(_):
        one = jnp.ones_like(x)

        def condition(carry):
            _, res, _, res_old = carry
            return res_old != res

        def step(carry):
            ii, res, term, _ = carry
            term = term * (3 + ii) * (1 + ii) / (5 / 2 + ii) * x / (ii + 1)
            return ii + 1, res + term, term, res

        _, res, _, _ = jax.lax.while_loop(
            condition,
            step,
            (jnp.asarray(0), one, one, jnp.zeros_like(x)),
        )
        return res

    return jax.lax.cond(x < 1.0, series, lambda _: jnp.asarray(jnp.inf), None)
