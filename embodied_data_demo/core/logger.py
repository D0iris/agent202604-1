"""Centralized logger configuration used across the demo."""

from __future__ import annotations

import logging
import sys


def get_logger(name: str = "embodied_data_demo") -> logging.Logger:
    """Return a consistently configured logger instance."""

    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.propagate = False
    return logger
