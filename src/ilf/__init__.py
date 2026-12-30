import jax

from .logging import init_logging

init_logging()

jax.config.update("jax_enable_x64", True)
