import jax
import jax.numpy as jnp

from ilf.utils.min_scalar import minimize_scalar_bounded


def test_minimize_scalar_bounded_finds_minimum_with_mixed_bound_dtypes():
    xopt, fopt = minimize_scalar_bounded(
        lambda x: (x - 1.25) ** 2,
        bounds=(jnp.asarray(0, dtype=jnp.int32), jnp.asarray(3.0, dtype=jnp.float32)),
    )

    assert jnp.isclose(xopt, 1.25, atol=1e-4)
    assert jnp.isclose(fopt, 0.0, atol=1e-8)


def test_minimize_scalar_bounded_is_jittable():
    @jax.jit
    def minimize(shift):
        xopt, _ = minimize_scalar_bounded(
            lambda x: (x - shift) ** 2,
            bounds=(-2.0, 4.0),
        )
        return xopt

    assert jnp.isclose(minimize(1.5), 1.5, atol=1e-4)


def test_minimize_scalar_bounded_respects_maxiter():
    xopt, _ = minimize_scalar_bounded(
        lambda x: (x - 1.25) ** 2,
        bounds=(0.0, 3.0),
        maxiter=1,
    )

    initial_point = 0.5 * (3.0 - jnp.sqrt(5.0)) * 3.0
    assert jnp.isclose(xopt, initial_point)
