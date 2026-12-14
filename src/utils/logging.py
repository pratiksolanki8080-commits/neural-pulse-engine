from __future__ import annotations

import logging
import sys
from typing import Optional

from src.utils.config import load_config


def setup_logging(name: Optional[str] = None, level: Optional[str] = None) -> logging.Logger:
    cfg = load_config()
    log_level = level or cfg.logging.level
    log_format = cfg.logging.format

    logger = logging.getLogger(name or "neural_pulse")
    if logger.handlers:
        return logger

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(log_format))
    logger.addHandler(handler)
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    logger.propagate = False
    return logger
