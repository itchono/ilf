import logging
import logging.config
import os


# filter out jax._src.xla_bridge messages
class JaxXlaBridgeFilter(logging.Filter):
    """Filter to exclude jax._src.xla_bridge messages."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Return True if the record is not from jax._src.xla_bridge."""
        return record.name != "jax._src.xla_bridge"


FILTER_PATH = f"{__name__}.JaxXlaBridgeFilter"


def init_logging() -> None:
    """
    Configuration can be adjusted using environment variables:
    - LOGLEVEL: Set the logging level (default: INFO)
    - LOGFILE: If set, logs will also be written to the specified file.
    """
    loglevel = os.getenv("LOGLEVEL", "INFO").upper()
    logfile = os.getenv("LOGFILE", None)

    # define config using dict
    logging_config = {
        "version": 1,
        "disable_existing_loggers": False,
        "filters": {
            "jax_xla_bridge": {"()": FILTER_PATH},
        },
        "formatters": {
            "default": {
                "format": "%(asctime)s [%(name)s/%(levelname)s]: %(message)s",
                "datefmt": "%Y-%m-%d %H:%M:%S",
            },
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "formatter": "default",
                "level": loglevel,
                "filters": ["jax_xla_bridge"],
            },
        },
        "loggers": {
            # configure root logger
            "": {
                "handlers": ["console"],
                "level": loglevel,
            },
            # remove default STDERR handles from jax and jaxlib
            "jax": {"handlers": []},
            "jaxlib": {"handlers": []},
        },
    }

    if logfile:
        # add file handler if LOGFILE is set
        logging_config["handlers"]["file"] = {
            "class": "logging.FileHandler",
            "formatter": "default",
            "level": loglevel,
            "filename": logfile,
            "filters": ["jax_xla_bridge"],
        }
        # add file handler to root logger
        logging_config["loggers"][""]["handlers"].append("file")

    logging.config.dictConfig(logging_config)


logger = logging.getLogger(__package__)
