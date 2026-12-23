"""Data types of the formal confirmation stage."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["FORMAL_VERSION", "STATUSES", "Condition", "CoverResult", "FormalConfig", "Witness"]

#: Changes whenever a check can return another result for the same input and settings. Part of
#: the key of every stored result.
FORMAL_VERSION = "2"

#: Every status a check can return, strongest evidence of an alert first.
STATUSES: tuple[str, ...] = (
    "reachable_from_reset",
    "reachable_under_abstraction",
    "unknown",
    "unreachable",
)


@dataclass(frozen=True)
class Condition:
    """A condition to reach.

    Attributes:
        file: original source file, as named in the ``files`` mapping.
        line: 1-based line in that file.
        module: module whose scope ``expr`` is evaluated in.
        expr: Verilog expression text; it may use the module's parameters and macros.
    """

    file: str
    line: int
    module: str
    expr: str


@dataclass(frozen=True)
class FormalConfig:
    """Settings of the formal stage.

    Attributes:
        depth: clock cycles after reset that the concrete run explores.
        reset_cycles: cycles the detected resets are held active before that.
        timeout: wall-clock limit of the concrete run in seconds.
        abstract_timeout: wall-clock limit of the cut-point run in seconds.
        elaborate_timeout: wall-clock limit of reading and flattening the design in seconds.
        solver: SMT solver of the concrete run, or ``None`` for the fastest one found.
        concrete: whether to run the concrete check when the cut-point run finds a hit.
        include_dirs: directories searched for ``include`` files.
        witness_dir: where VCD witnesses are kept; default ``<cache>/formal``.
        keep_dir: keep all work files in this directory (for debugging).
        oss_cad_suite: folder of the OSS CAD Suite; default ``$ARGUS_OSS_CAD_SUITE``.
        max_conditions: conditions checked per alert line by ``confirm_alerts``.
    """

    depth: int = 30
    reset_cycles: int = 1
    timeout: float = 120.0
    abstract_timeout: float = 60.0
    elaborate_timeout: float = 120.0
    solver: str | None = None
    concrete: bool = True
    include_dirs: tuple[str, ...] = ()
    witness_dir: str | Path | None = None
    keep_dir: str | Path | None = None
    oss_cad_suite: str | Path | None = None
    max_conditions: int = 4

    def __post_init__(self) -> None:
        if self.depth < 1 or self.reset_cycles < 0 or self.max_conditions < 1:
            raise ValueError("depth and max_conditions must be >= 1, reset_cycles >= 0")
        if min(self.timeout, self.abstract_timeout, self.elaborate_timeout) <= 0:
            raise ValueError("timeouts must be positive")


@dataclass(frozen=True)
class Witness:
    """A trace from reset in which the condition holds.

    Attributes:
        vcd: path of the VCD file.
        cycle: clock cycle after reset in which the condition first holds (0-based).
        values: value of each signal of the condition in that cycle, as a Verilog literal.
            In a design with several instances of the module, the instance that hit.
        instance: hierarchical path of that instance (empty for the top module).
    """

    vcd: str
    cycle: int
    values: Mapping[str, str] = field(default_factory=dict)
    instance: str = ""


@dataclass(frozen=True)
class CoverResult:
    """Outcome of one check.

    Attributes:
        status: one of :data:`STATUSES`.
        seconds: wall-clock time of the check.
        depth: cycles after reset that were fully explored or, for a hit, the hit's cycle
            plus one; 0 if the concrete run did not complete a step or was not needed.
        witness: the trace, only for ``reachable_from_reset``.
        detail: what the status rests on (resets, assumptions) or what went wrong.
    """

    status: str
    seconds: float
    depth: int = 0
    witness: Witness | None = None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form."""
        return asdict(self)
