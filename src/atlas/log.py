"""Loguru setup shared by the Atlas parent process and worker lifecycle code.

Import the configured logger as ``from atlas.log import logger`` everywhere
else in the package.
"""

import sys
from collections.abc import Callable
from pathlib import Path
from typing import TextIO

from loguru import logger

_FORMAT = (
    "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>{extra[worker]}</cyan> | "
    "<level>{message}</level>"
)

DEFAULT_LOG_FILE = Path("atlas.log")


def configure_logging(
    level: str = "INFO",
    log_file: str | Path | None = DEFAULT_LOG_FILE,
    console: TextIO | Callable[[str], object] | None = None,
) -> None:
    """Configure the shared loguru sinks.

    Parameters
    ----------
    level : str, optional
        Minimum log level to emit, by default "INFO".
    log_file : str | pathlib.Path, optional
        Path to append logs to, in addition to the console, by default
        `atlas.log` in the current working directory. Pass None to
        disable file logging.
    console : typing.TextIO | collections.abc.Callable, optional
        Console sink, by default None, meaning ``sys.stderr`` as looked
        up at call time (so test harnesses that swap it are honoured).
        Pass a callable such as
        ``lambda message: tqdm.write(message, end="")`` to print log
        lines without corrupting active tqdm progress bars.

    Returns
    -------
    None
        Replaces every existing loguru sink as a side effect.
    """
    logger.remove()
    logger.configure(extra={"worker": "main"})
    logger.add(
        sys.stderr if console is None else console,
        format=_FORMAT,
        level=level,
        colorize=True,
    )
    if log_file is not None:
        logger.add(log_file, format=_FORMAT, level=level, colorize=False)


__all__ = ["configure_logging", "logger"]
