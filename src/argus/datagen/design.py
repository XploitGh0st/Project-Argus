"""What the generator must know about a design: ports, widths, clock, resets, registers."""

from __future__ import annotations

import math
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from pyverilog.vparser import ast as vast

from argus.frontend.artifact import ASTArtifact
from argus.frontend.parser import parse_sources

__all__ = [
    "DesignError",
    "DesignInfo",
    "Port",
    "Reset",
    "analyze",
    "evaluate",
    "parse_design",
    "walk",
]

_RESET_NAME = re.compile(
    r"^(i_|sys_|s_|a|n)?_?(rst|reset|clr|clear)(_?(n|b|l|i|ni|in|low|sync|async))*$", re.I
)
_LOW_NAME = re.compile(r"(^n_?(rst|reset|clr))|(_?(n|b|l|ni|low))$", re.I)
_BINARY = {
    "Plus": lambda a, b: a + b,
    "Minus": lambda a, b: a - b,
    "Times": lambda a, b: a * b,
    "Divide": lambda a, b: a // b,
    "Mod": lambda a, b: a % b,
    "Power": lambda a, b: a**b,
    "Sll": lambda a, b: a << b,
    "Srl": lambda a, b: a >> b,
    "LessThan": lambda a, b: int(a < b),
    "GreaterThan": lambda a, b: int(a > b),
    "LessEq": lambda a, b: int(a <= b),
    "GreaterEq": lambda a, b: int(a >= b),
    "Eq": lambda a, b: int(a == b),
    "NotEq": lambda a, b: int(a != b),
    "And": lambda a, b: a & b,
    "Or": lambda a, b: a | b,
}


class DesignError(ValueError):
    """The design cannot be driven by the generated testbench; ``reason`` is a short code."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


@dataclass(frozen=True)
class Port:
    """A port of the top module."""

    name: str
    direction: str  # "input" or "output"
    width: int


@dataclass(frozen=True)
class Reset:
    """A reset input and the level that activates it."""

    name: str
    active_high: bool


@dataclass(frozen=True)
class DesignInfo:
    """Interface and signals of the top module.

    Attributes:
        top: module name.
        ports: all ports in header order.
        clock: the only clock input.
        clock_edge: ``posedge`` or ``negedge``.
        resets: reset inputs (empty if none was found).
        widths: declared signals (not memories) to width in bits.
        registers: signals assigned in clocked blocks.
        memories: names of arrays.
    """

    top: str
    ports: tuple[Port, ...]
    clock: str
    clock_edge: str
    resets: tuple[Reset, ...]
    widths: Mapping[str, int]
    registers: frozenset[str]
    memories: frozenset[str]

    @property
    def data_inputs(self) -> tuple[Port, ...]:
        """Inputs other than the clock and the resets."""
        special = {self.clock, *(r.name for r in self.resets)}
        return tuple(p for p in self.ports if p.direction == "input" and p.name not in special)

    @property
    def outputs(self) -> tuple[Port, ...]:
        """Output ports."""
        return tuple(p for p in self.ports if p.direction == "output")


def parse_design(files: Mapping[str, str], top: str | None = None) -> ASTArtifact:
    """Parse a design given as ``{path: text}``."""
    return parse_sources(files, top)


def walk(node: Any) -> Iterator[Any]:
    """All nodes of a pyverilog subtree, parents first."""
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(reversed(current.children()))


def _literal(text: str) -> int:
    text = text.replace("_", "").lower()
    if "'" not in text:
        return int(text)
    digits = text.split("'", 1)[1].lstrip("s")
    return int(digits[1:], {"h": 16, "d": 10, "b": 2, "o": 8}[digits[0]])


def evaluate(node: Any, constants: Mapping[str, int]) -> int:
    """Value of a constant expression.

    Raises:
        DesignError: the expression is not constant or uses an unsupported operator.
    """
    kind = type(node).__name__
    try:
        if kind in ("Rvalue", "Lvalue"):
            return evaluate(node.var, constants)
        if kind == "IntConst":
            return _literal(node.value)
        if kind == "Identifier":
            return constants[node.name]
        if kind in _BINARY:
            left, right = evaluate(node.left, constants), evaluate(node.right, constants)
            if kind in ("Power", "Sll") and abs(right) > 64:
                raise DesignError("constant_expression", "exponent too large")
            return _BINARY[kind](left, right)
        if kind == "Uminus":
            return -evaluate(node.right, constants)
        if kind == "Uplus":
            return evaluate(node.right, constants)
        if kind == "Cond":
            chosen = node.true_value if evaluate(node.cond, constants) else node.false_value
            return evaluate(chosen, constants)
        if kind == "SystemCall" and node.syscall == "clog2":
            return math.ceil(math.log2(max(1, evaluate(node.args[0], constants))))
    except (KeyError, ValueError, ZeroDivisionError) as exc:
        if isinstance(exc, DesignError):
            raise
        raise DesignError("constant_expression", str(exc)) from exc
    raise DesignError("constant_expression", kind)


def _width(node: Any, constants: Mapping[str, int]) -> int:
    if node.width is None:
        return 32 if type(node).__name__ == "Integer" else 1
    msb = evaluate(node.width.msb, constants)
    lsb = evaluate(node.width.lsb, constants)
    return abs(msb - lsb) + 1


def _names(node: Any) -> set[str]:
    return {n.name for n in walk(node) if isinstance(n, vast.Identifier)}


def _tested_signal(cond: Any) -> tuple[str, bool] | None:
    """``(signal, active high)`` if a condition tests exactly one signal's level."""
    kind = type(cond).__name__
    if kind == "Identifier":
        return cond.name, True
    if kind in ("Ulnot", "Unot"):
        inner = _tested_signal(cond.right)
        return (inner[0], not inner[1]) if inner else None
    if kind in ("Eq", "Eql", "NotEq", "NotEql"):
        for a, b in ((cond.left, cond.right), (cond.right, cond.left)):
            if type(a).__name__ == "Identifier" and type(b).__name__ == "IntConst":
                try:
                    value = _literal(b.value)
                except ValueError:
                    return None
                if value in (0, 1):
                    return a.name, bool(value) == kind.startswith("Eq")
    return None


def _first_statement(node: Any) -> Any:
    while isinstance(node, vast.Block):
        if not node.statements:
            return None
        node = node.statements[0]
    return node


def _assigns_only_constants(node: Any, constants: Mapping[str, int]) -> bool:
    assignments = [n for n in walk(node) if isinstance(n, vast.Substitution)]
    return bool(assignments) and all(_names(a.right) <= set(constants) for a in assignments)


def analyze(artifact: ASTArtifact) -> DesignInfo:
    """Read the interface of the top module from its AST.

    Raises:
        DesignError: reasons ``no_clock``, ``multi_clock``, ``derived_clock``, ``inout_port``,
            ``no_output``, ``constant_expression``, ``port_width``.
    """
    module = next(
        d
        for d in artifact.ast.description.definitions
        if isinstance(d, vast.ModuleDef) and d.name == artifact.top_module
    )
    constants: dict[str, int] = {}
    directions: dict[str, str] = {}
    widths: dict[str, int] = {}
    memories: set[str] = set()
    order: list[str] = []

    # Parameters first: a header port may use a parameter that the body declares.
    declarations = [i for i in module.items if isinstance(i, vast.Decl)]
    for scope in (module.paramlist, *declarations):
        for node in walk(scope) if scope is not None else ():
            if isinstance(node, (vast.Parameter, vast.Localparam)):
                try:
                    constants[node.name] = evaluate(node.value, constants)
                except DesignError:
                    continue  # only matters if a width uses it; that raises there

    def declare(node: Any) -> None:
        if not isinstance(node, vast.Variable):
            return
        if isinstance(node, vast.Inout):
            raise DesignError("inout_port", node.name)
        if isinstance(node, (vast.Input, vast.Output)):
            directions[node.name] = "input" if isinstance(node, vast.Input) else "output"
        if getattr(node, "dimensions", None) is not None:
            memories.add(node.name)
            return
        if isinstance(node, vast.Genvar):
            return
        width = _width(node, constants)
        widths[node.name] = max(width, widths.get(node.name, 1))

    for port in module.portlist.ports if module.portlist is not None else ():
        if isinstance(port, vast.Ioport):
            order.append(port.first.name)
            declare(port.first)
            if port.second is not None:
                declare(port.second)
        else:
            order.append(port.name)
    clocked: list[Any] = []
    for item in module.items:
        if isinstance(item, vast.Decl):
            for node in item.list:
                declare(node)
        elif isinstance(item, vast.Always):
            edges = [s for s in item.sens_list.list if s.type in ("posedge", "negedge")]
            if edges:
                clocked.append((item, edges))
    if not clocked:
        raise DesignError("no_clock")

    clocks: set[tuple[str, str]] = set()
    resets: dict[str, bool] = {}
    registers: set[str] = set()
    for item, edges in clocked:
        first = _first_statement(item.statement)
        tested = None
        if isinstance(first, vast.IfStatement):
            tested = _tested_signal(first.cond)
        named = {s.sig.name: s.type for s in edges if isinstance(s.sig, vast.Identifier)}
        if len(named) != len(edges):
            raise DesignError("derived_clock")
        if len(named) > 1:
            if tested is None or tested[0] not in named or len(named) > 2:
                raise DesignError(
                    "multi_clock",
                    "an always block with an asynchronous reset must test the reset first",
                )
            resets[tested[0]] = tested[1]
            named.pop(tested[0])
        elif (
            tested is not None
            and directions.get(tested[0]) == "input"
            and widths.get(tested[0]) == 1
            and tested[0] not in named
            and isinstance(first, vast.IfStatement)
            and (
                _RESET_NAME.match(tested[0])
                or (
                    first.false_statement is not None
                    and _assigns_only_constants(first.true_statement, constants)
                    and re.search(r"rst|reset|clr|clear", tested[0], re.I)
                )
            )
        ):
            resets[tested[0]] = tested[1]
        clocks.update(named.items())
        for node in walk(item.statement):
            if isinstance(node, vast.Substitution):
                target = node.left.var
                for lhs in target.list if isinstance(target, vast.LConcat) else [target]:
                    base = lhs
                    while not isinstance(base, vast.Identifier) and hasattr(base, "var"):
                        base = base.var
                    if isinstance(base, vast.Identifier):
                        registers.add(base.name)
    if len(clocks) != 1:
        raise DesignError("multi_clock", ", ".join(sorted(f"{e} {n}" for n, e in clocks)))
    ((clock, edge),) = clocks
    if directions.get(clock) != "input":
        raise DesignError("derived_clock", clock)

    ports = []
    for name in order:
        if name not in directions:
            raise DesignError("port_width", f"port {name} has no direction")
        if name in memories:
            raise DesignError("port_width", f"port {name} is an array")
        ports.append(Port(name, directions[name], widths[name]))
        if (
            directions[name] == "input"
            and widths[name] == 1
            and name != clock
            and name not in resets
            and _RESET_NAME.match(name)
        ):
            resets[name] = not _LOW_NAME.search(name)
    if not any(p.direction == "output" for p in ports):
        raise DesignError("no_output")
    if any(r not in {p.name for p in ports} for r in resets):
        raise DesignError("derived_reset", ", ".join(sorted(resets)))
    return DesignInfo(
        top=module.name,
        ports=tuple(ports),
        clock=clock,
        clock_edge=edge,
        resets=tuple(Reset(n, high) for n, high in resets.items()),
        widths=widths,
        registers=frozenset(r for r in registers if r in widths),
        memories=frozenset(memories),
    )
