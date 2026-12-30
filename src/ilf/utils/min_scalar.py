from collections.abc import Callable

import jax
import jax.numpy as jnp


def minimize_scalar_bounded(
    func: Callable[[jax.Array], float | jax.Array],
    bounds: tuple[float | jax.Array, float | jax.Array],
    xatol: float = 1e-5,
    maxiter: int = 500,
) -> tuple[jax.Array, jax.Array]:
    """
    Minimize a scalar function over a bounded interval using Brent's method.

    Parameters
    ----------
    func : callable
        The objective function. It must accept and return a scalar JAX value.
    bounds : tuple
        The lower and upper bounds of the search interval, in ascending order.
    xatol : float, optional
        Absolute tolerance in the solution between iterations.
    maxiter : int, optional
        Maximum number of function evaluations.

    Returns
    -------
    xopt, fopt : jax.Array
        The minimizing point and the objective value at that point.
    """
    bounds_dtype = jnp.result_type(bounds[0], bounds[1], jnp.float32)
    a = jnp.asarray(bounds[0], dtype=bounds_dtype)
    b = jnp.asarray(bounds[1], dtype=bounds_dtype)
    sqrt_eps = jnp.sqrt(jnp.asarray(2.2e-16, dtype=bounds_dtype))
    golden_mean = 0.5 * (3.0 - jnp.sqrt(5.0))
    xatol = jnp.asarray(xatol, dtype=bounds_dtype)

    xf = a + golden_mean * (b - a)
    fx = func(xf)
    fulc = nfc = xf
    ffulc = fnfc = fx
    rat = e = jnp.zeros_like(xf)
    num = jnp.asarray(1)

    def tolerance(x):
        tol1 = sqrt_eps * jnp.abs(x) + xatol / 3.0
        return tol1, 2.0 * tol1

    def condition(state):
        a, b, xf, _, _, _, _, _, _, _, num = state
        xm = 0.5 * (a + b)
        _, tol2 = tolerance(xf)
        return jnp.logical_and(
            num < maxiter, jnp.abs(xf - xm) > tol2 - 0.5 * (b - a)
        )

    def body(state):
        a, b, xf, fx, fulc, ffulc, nfc, fnfc, rat, e, num = state
        xm = 0.5 * (a + b)
        tol1, _ = tolerance(xf)

        def golden_step(_):
            e_next = jnp.where(xf >= xm, a - xf, b - xf)
            return golden_mean * e_next, e_next

        def parabolic_step(_):
            r = (xf - nfc) * (fx - ffulc)
            q = (xf - fulc) * (fx - fnfc)
            p = (xf - fulc) * q - (xf - nfc) * r
            q = 2.0 * (q - r)
            p = jnp.where(q > 0.0, -p, p)
            q = jnp.abs(q)
            e_next = rat
            acceptable = jnp.logical_and(
                jnp.abs(p) < jnp.abs(0.5 * q * e),
                jnp.logical_and(p > q * (a - xf), p < q * (b - xf)),
            )

            def accepted(_):
                rat_next = p / q
                x = xf + rat_next
                si = jnp.sign(xm - xf) + (xm == xf)
                rat_next = jnp.where(
                    jnp.logical_or((x - a) < 2.0 * tol1, (b - x) < 2.0 * tol1),
                    tol1 * si,
                    rat_next,
                )
                return rat_next, e_next

            return jax.lax.cond(acceptable, accepted, golden_step, operand=None)

        rat, e = jax.lax.cond(
            jnp.abs(e) > tol1, parabolic_step, golden_step, operand=None
        )
        si = jnp.sign(rat) + (rat == 0)
        x = xf + si * jnp.maximum(jnp.abs(rat), tol1)
        fu = func(x)

        def improved(_):
            a_next = jnp.where(x >= xf, xf, a)
            b_next = jnp.where(x >= xf, b, xf)
            return (
                a_next,
                b_next,
                x,
                fu,
                nfc,
                fnfc,
                xf,
                fx,
            )

        def not_improved(_):
            a_next = jnp.where(x < xf, x, a)
            b_next = jnp.where(x < xf, b, x)
            move_nfc = jnp.logical_or(fu <= fnfc, nfc == xf)
            move_fulc = jnp.logical_or(
                fu <= ffulc, jnp.logical_or(fulc == xf, fulc == nfc)
            )
            fulc_next = jnp.where(move_nfc, nfc, jnp.where(move_fulc, x, fulc))
            ffulc_next = jnp.where(
                move_nfc, fnfc, jnp.where(move_fulc, fu, ffulc)
            )
            nfc_next = jnp.where(move_nfc, x, nfc)
            fnfc_next = jnp.where(move_nfc, fu, fnfc)
            return (
                a_next,
                b_next,
                xf,
                fx,
                fulc_next,
                ffulc_next,
                nfc_next,
                fnfc_next,
            )

        next_values = jax.lax.cond(fu <= fx, improved, not_improved, operand=None)
        return (*next_values, rat, e, num + 1)

    result = jax.lax.while_loop(
        condition,
        body,
        (a, b, xf, fx, fulc, ffulc, nfc, fnfc, rat, e, num),
    )
    return result[2], result[3]
