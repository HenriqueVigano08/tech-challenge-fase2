"""Logger padronizado do projeto."""

import logging
import os

_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def get_logger(name: str) -> logging.Logger:
    """Retorna um logger com formato padrão e nível vindo de ``LOG_LEVEL``."""
    logging.basicConfig(format=_FORMAT, level=os.getenv("LOG_LEVEL", "INFO"))
    return logging.getLogger(name)
