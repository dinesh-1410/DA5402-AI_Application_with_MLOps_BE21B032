"""Central logging setup."""

from __future__ import annotations

import logging
import os


def get_logger(name: str) -> logging.Logger:
    # Check if there's a LOG_LEVEL in environment, use "INFO" if not
    level = os.environ.get("LOG_LEVEL", "INFO").upper()
    # Set up how logs look and how much detail they show
    logging.basicConfig(
        level=getattr(logging, level, logging.INFO), # Set the log level to the level specified in the environment variables or "INFO" if not specified
        format="%(asctime)s %(levelname)s %(name)s %(message)s", # Format the log messages with timestamp, level, name, and message
    )
    # Give back a logger object that you can write log messages with
    return logging.getLogger(name)
