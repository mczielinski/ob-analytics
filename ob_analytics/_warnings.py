"""Warnings that name the caller's line, not a line inside the package.

A warning is most useful when it points at the code the user wrote.  Counting
the stack frames between the warning and that code by hand breaks whenever a
helper is added or removed in between.  :func:`warn_at_caller` finds the first
frame outside ``ob_analytics`` instead.  Nothing in this module is part of the
public API.
"""

from __future__ import annotations

import os
import sys
import warnings

_PACKAGE_PREFIX = os.path.dirname(os.path.abspath(__file__)) + os.sep


def warn_at_caller(message: str, category: type[Warning] = UserWarning) -> None:
    """Warn with *message*, attributed to the first frame outside ``ob_analytics``."""
    if sys.version_info >= (3, 12):
        _warn_by_prefix(message, category)
    else:
        _warn_by_walking(message, category)


def _warn_by_prefix(message: str, category: type[Warning]) -> None:
    """Skip the package's files with ``skip_file_prefixes`` (Python 3.12+)."""
    warnings.warn(  # ty: ignore[no-matching-overload]
        message, category, skip_file_prefixes=(_PACKAGE_PREFIX,)
    )


def _warn_by_walking(message: str, category: type[Warning]) -> None:
    """Count the frames inside the package, then warn past them."""
    frame = sys._getframe()
    level = 1
    while frame is not None and _in_package(frame.f_code.co_filename):
        frame = frame.f_back
        level += 1
    warnings.warn(message, category, stacklevel=level)


def _in_package(filename: str) -> bool:
    return filename.startswith(_PACKAGE_PREFIX)
