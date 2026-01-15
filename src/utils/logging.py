import logging
import sys
import structlog
from src.config import get_settings


def setup_logging():
    """Set up structured logging based on application settings."""
    settings = get_settings()
    log_level = settings.log_level
    log_format = settings.log_format

    timestamper = structlog.processors.TimeStamper(fmt="iso")

    if log_format == "json":
        pre_chain = [
            structlog.stdlib.add_log_level,
            timestamper,
        ]

        processors = pre_chain + [
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ]
    else:  # console
        pre_chain = [
            structlog.stdlib.add_log_level,
            timestamper,
        ]

        processors = pre_chain + [
            structlog.dev.ConsoleRenderer(colors=True),
        ]

    structlog.configure(
        processors=processors,
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, log_level),
    )

def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Get a structured logger."""
    return structlog.get_logger(name)


