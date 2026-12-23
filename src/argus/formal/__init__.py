"""Formal confirmation: can the condition behind an alert ever hold?

:func:`check_cover` answers it for one :class:`Condition`; :func:`confirm_alerts` starts from
the ``(file, line)`` alerts of a scan. See ``docs/formal.md`` for the method and its limits.
"""

from argus.formal.conditions import conditions_at, expr_text, guards_at
from argus.formal.confirm import check_cover, check_covers, confirm_alerts
from argus.formal.tools import Toolchain, ToolsNotFoundError, find_toolchain
from argus.formal.types import (
    FORMAL_VERSION,
    STATUSES,
    Condition,
    CoverResult,
    FormalConfig,
    Witness,
)

__all__ = [
    "FORMAL_VERSION",
    "STATUSES",
    "Condition",
    "CoverResult",
    "FormalConfig",
    "Toolchain",
    "ToolsNotFoundError",
    "Witness",
    "check_cover",
    "check_covers",
    "conditions_at",
    "confirm_alerts",
    "expr_text",
    "find_toolchain",
    "guards_at",
]
