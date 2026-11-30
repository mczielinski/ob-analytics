"""How the engine compiles its loops with numba.

The depth replay and the queue replay both compile their loops through
:func:`compiled`, so both follow the same rule for the disk cache.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from numba import njit


def compiled(func: Callable[..., Any]) -> Any:
    """Compile *func* with numba, caching the machine code on disk if it can.

    numba keeps its cache next to the file that defines *func*, or in a cache
    folder in the user's home when that folder is read-only.  When neither can
    be written, as in some containers, caching raises at import.  The function
    is then compiled again in each process instead.
    """
    try:
        return njit(cache=True)(func)
    except RuntimeError:
        return njit(func)
