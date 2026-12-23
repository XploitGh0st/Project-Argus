"""Turn a source line into the conditions that guard it.

A *condition* is the test of an ``if`` or ``?:``, the match of one ``case`` item, or a 1-bit
expression assigned to a signal (``assign trigger = count == 16'hBEEF;``). Text is generated
from the AST, so it is valid at module scope in the normalized design.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from pyverilog.ast_code_generator.codegen import ASTCodeGenerator
from pyverilog.vparser import ast as vast

from argus.formal.types import Condition
from argus.frontend.artifact import ASTArtifact

__all__ = [
    "ConditionFinder",
    "LineConditions",
    "blocking_hazard",
    "conditions_at",
    "declared_signals",
    "expr_text",
    "guards_at",
    "missing_modules",
]

_COMPARISONS = (
    vast.Eq,
    vast.NotEq,
    vast.Eql,
    vast.NotEql,
    vast.LessThan,
    vast.GreaterThan,
    vast.LessEq,
    vast.GreaterEq,
    vast.Land,
    vast.Lor,
    vast.Ulnot,
    vast.Uand,
    vast.Unand,
    vast.Uor,
    vast.Unor,
    vast.Uxor,
    vast.Uxnor,
)
_BITWISE = (vast.And, vast.Or, vast.Xor, vast.Xnor)
_ASSIGNMENTS = (vast.Assign, vast.Substitution)
# Expressions whose own width does not depend on what they are compared with.
_OPERANDS = (
    vast.IntConst,
    vast.Identifier,
    vast.Pointer,
    vast.Partselect,
    vast.Concat,
    vast.Repeat,
    *_COMPARISONS,
)
# Nodes that only hold other nodes.
_CONTAINERS = (
    vast.GenerateStatement,
    vast.InstanceList,
    vast.Initial,
    vast.Lvalue,
    vast.ParallelBlock,
    vast.Rvalue,
    vast.SingleStatement,
)
_LITERAL = re.compile(r"(\d*)'([sS]?)([bBoOhH])([0-9a-fA-FxXzZ?_]+)")
_BITS_PER_DIGIT = {"b": 1, "o": 3, "h": 4}
_GATES = frozenset(
    """and nand or nor xor xnor buf not bufif0 bufif1 notif0 notif1 nmos pmos cmos rnmos rpmos
    rcmos tran rtran tranif0 tranif1 rtranif0 rtranif1 pullup pulldown""".split()
)


@lru_cache(maxsize=1)
def _generator() -> ASTCodeGenerator:
    return ASTCodeGenerator()  # loads its templates, which is slow


def expr_text(node: Any) -> str:
    """Verilog text of a pyverilog expression node, on one line."""
    if isinstance(node, (vast.Rvalue, vast.Lvalue)):
        node = node.var
    return " ".join(str(_generator().visit(node)).split())


def _walk(node: Any) -> Iterator[Any]:
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(current.children())


def _span(*nodes: Any) -> tuple[int, int] | None:
    lines = [n.lineno for root in nodes if root is not None for n in _walk(root) if n.lineno]
    return (min(lines), max(lines)) if lines else None


def _names(node: Any) -> set[str]:
    return {n.name for n in _walk(node) if isinstance(n, vast.Identifier)}


# ---------------------------------------------------------------------------- declarations
def _module(artifact: ASTArtifact, name: str) -> Any | None:
    for definition in artifact.ast.description.definitions:
        if isinstance(definition, vast.ModuleDef) and definition.name == name:
            return definition
    return None


def _declarations(module: Any) -> Iterator[Any]:
    """Variables declared at module scope (ports, nets, registers)."""
    for port in module.portlist.ports if module.portlist else ():
        if isinstance(port, vast.Ioport):
            yield port.first
            if port.second is not None:
                yield port.second
    for item in module.items or ():
        if isinstance(item, vast.Decl):
            yield from item.list
        elif isinstance(item, vast.Variable):
            yield item


def declared_signals(artifact: ASTArtifact, module: str) -> dict[str, bool]:
    """Signals declared at module scope, mapped to whether they are one bit wide.

    Memories, parameters and genvars are left out.
    """
    definition = _module(artifact, module)
    if definition is None:
        return {}
    found: dict[str, bool] = {}
    arrays: set[str] = set()
    for decl in _declarations(definition):
        if not isinstance(decl, vast.Variable) or isinstance(decl, vast.Genvar):
            continue
        if decl.dimensions is not None:
            arrays.add(decl.name)
        one_bit = decl.width is None and not isinstance(decl, vast.Integer)
        # `input [7:0] a; wire a;`: any declaration with a range makes it a vector.
        found[decl.name] = one_bit and found.get(decl.name, True)
    return {name: one_bit for name, one_bit in found.items() if name not in arrays}


def missing_modules(artifact: ASTArtifact) -> list[str]:
    """Module types that are instantiated but not defined in the sources."""
    return sorted(
        {
            n.module
            for n in _walk(artifact.ast)
            if isinstance(n, vast.InstanceList)
            and n.module not in artifact.module_spans
            and n.module not in _GATES
        }
    )


# ------------------------------------------------------------------------------- collection
@dataclass(frozen=True)
class _Site:
    """One condition: its text, the lines of its test and the lines it guards.

    ``negated`` marks the condition of an ``else`` branch, which has the test of the ``if``.
    """

    text: str
    test: tuple[int, int]
    body: tuple[int, int] | None
    depth: int
    negated: bool = False


@dataclass
class _Collector:
    """Walks a module and records its conditions and what each line does under which guard.

    A *guard* is the text of the innermost condition around a node that can be written at
    module scope, or ``None`` if there is none.
    """

    signals: _Signals
    hidden: set[str]  # names that do not exist at module scope
    indexed: frozenset[int]  # lines with an indexed part select
    sites: list[_Site] = field(default_factory=list)
    # Line to the guards of the code on it. Parts of a statement that only lead to its tests
    # (`case (x)`, the target of `y = c ? a : b`) are kept apart.
    code: dict[int, dict[str | None, None]] = field(default_factory=dict)
    headers: dict[int, dict[str | None, None]] = field(default_factory=dict)

    def add(
        self,
        used: Sequence[Any],
        text: str,
        test: tuple[int, int] | None,
        body: Any,
        depth: int,
        negated: bool = False,
    ) -> bool:
        """Record a condition whose text uses the nodes ``used``, if it can be written."""
        if test is None or any(_names(node) & self.hidden for node in used):
            return False
        for node in used:
            # pyverilog reads `a[i +: w]` as `a[i : i + w]`, so regenerated text would be wrong.
            span = _span(node) or test
            if any(line in self.indexed for line in range(span[0], span[1] + 1)):
                return False
        self.sites.append(_Site(text, test, _span(body), depth, negated))
        return True

    def _mark(self, node: Any, guard: str | None, live: bool) -> None:
        if node.lineno:
            (self.code if live else self.headers).setdefault(node.lineno, {})[guard] = None

    # ---- statements and expressions
    def visit(self, node: Any, depth: int, guard: str | None, live: bool = True) -> None:
        """Walk ``node``; ``live`` is false for the parts that belong in ``headers``."""
        if node is None:
            return
        if isinstance(node, (vast.Function, vast.Task)):
            for inner in _walk(node):  # the arguments do not exist at module scope
                self._mark(inner, None, True)
        elif isinstance(node, vast.IfStatement):
            self._if(node, depth, guard)
        elif isinstance(node, vast.CaseStatement):
            self._case(node, depth, guard)
        elif isinstance(node, vast.ForStatement):
            with self._scope(_names(node.pre.left) if node.pre is not None else set()):
                for part in (node.pre, node.cond, node.post):
                    self.visit(part, depth, guard, False)
                self.visit(node.statement, depth, guard)
        elif isinstance(node, vast.Block):
            local = {
                v.name
                for s in node.statements or ()
                if isinstance(s, vast.Decl)
                for v in s.list
                if isinstance(v, (vast.Variable, vast.Parameter))
            }
            with self._scope(local):
                for child in node.children():
                    self.visit(child, depth, guard)
        elif isinstance(node, vast.Cond):
            self._ternary(node, depth, guard)
        elif isinstance(node, _ASSIGNMENTS):
            self._assignment(node, depth, guard, live)
        elif isinstance(node, vast.Decl):
            for child in node.list:
                self.visit(child, depth, guard, isinstance(child, vast.Assign))
        elif isinstance(node, vast.Always):
            self.visit(node.sens_list, depth, guard, False)
            self.visit(node.statement, depth, guard)
        else:
            if not isinstance(node, _CONTAINERS):
                self._mark(node, guard, live)
            for child in node.children():
                self.visit(child, depth, guard, live)

    @contextmanager
    def _scope(self, names: set[str]) -> Iterator[None]:
        added = names - self.hidden
        self.hidden |= added
        yield
        self.hidden -= added

    def _if(self, node: Any, depth: int, guard: str | None) -> None:
        text = expr_text(node.cond)
        lines = _span(node.cond) or (node.lineno, node.lineno)
        lines = (min(lines[0], node.lineno or lines[0]), lines[1])
        self._branches(node.cond, text, lines, node.true_statement, node.false_statement,
                       depth, guard)  # fmt: skip

    def _ternary(self, node: Any, depth: int, guard: str | None) -> None:
        text, lines = expr_text(node.cond), _span(node.cond)
        self._branches(node.cond, text, lines, node.true_value, node.false_value, depth, guard)

    def _branches(
        self,
        test: Any,
        text: str,
        lines: tuple[int, int] | None,
        yes: Any,
        no: Any,
        depth: int,
        guard: str | None,
    ) -> None:
        known = self.add([test], text, lines, yes, depth)
        self.visit(test, depth, guard, not known)
        self.visit(yes, depth + 1, text if known else guard)
        if no is not None:
            if known:
                self.add([test], f"!({text})", lines, no, depth, True)
            self.visit(no, depth + 1, f"!({text})" if known else guard)

    def _case(self, node: Any, depth: int, guard: str | None) -> None:
        self.visit(node.comp, depth, guard, False)
        items = list(node.caselist or ())
        labels = [label for item in items for label in item.cond or ()]
        shared = self._comparison_context(node.comp, labels)
        matches: list[str] = []
        for item in items:
            used = [node.comp, *(item.cond or labels), *shared]
            if item.cond is None:
                text = f"!({' || '.join(matches)})" if matches else "1'b1"
                lines: tuple[int, int] | None = (item.lineno, item.lineno) if item.lineno else None
            else:
                tests = [_match(node.comp, label, type(node), shared) for label in item.cond]
                text = " || ".join(tests)
                matches += tests
                lines = _span(*item.cond)
            known = self.add(used, text, lines, item.statement, depth)
            for label in item.cond or ():
                self.visit(label, depth, guard, not known)
            self.visit(item.statement, depth + 1, text if known else guard)

    def _comparison_context(self, comp: Any, labels: Sequence[Any]) -> list[Any]:
        """Labels that fix the width and sign in which a ``case`` compares its items.

        Verilog evaluates the case expression and all items at the largest width among them,
        and as signed numbers only if all are signed. That matters if an operator can carry
        into the extra bits or a sign is extended; plain unsigned values compare the same way
        in any width, and the list is empty.
        """
        if self.signals.plain_unsigned(comp) and all(isinstance(x, _OPERANDS) for x in labels):
            return []
        others = [x for x in labels if not isinstance(x, vast.IntConst)]
        literals = sorted(
            (x for x in labels if isinstance(x, vast.IntConst)),
            key=lambda x: -_literal_type(x.value)[0],
        )
        if not others and len({_literal_type(x.value) for x in literals}) < 2:
            return []
        signed = [x for x in literals if _literal_type(x.value)[1]]
        unsigned = [x for x in literals if not _literal_type(x.value)[1]]
        return [*signed[:1], *unsigned[:1], *others]

    def _assignment(self, node: Any, depth: int, guard: str | None, live: bool) -> None:
        value = node.right.var if isinstance(node.right, vast.Rvalue) else node.right
        tested = isinstance(value, vast.Cond)  # each branch is an assignment of its own
        span = _span(node.right)
        if not isinstance(value, vast.Identifier) and self._one_bit(value) and span is not None:
            first = min(span[0], node.lineno or span[0])
            if self.add([value], expr_text(value), (first, span[1]), None, depth):
                tested = True
        self.visit(node.left, depth, guard, live and not tested)
        self.visit(node.right, depth, guard, live and not tested)

    def _one_bit(self, node: Any) -> bool:
        bits = self.signals.bits
        if isinstance(node, _COMPARISONS):
            return True
        if isinstance(node, vast.Identifier):
            return node.scope is None and bits.get(node.name, False)
        if isinstance(node, vast.Pointer):  # a bit select, unless it selects a memory word
            return isinstance(node.var, vast.Identifier) and node.var.name in bits
        if isinstance(node, vast.Unot):
            return self._one_bit(node.right)
        if isinstance(node, _BITWISE):
            return self._one_bit(node.left) and self._one_bit(node.right)
        return False


@dataclass(frozen=True)
class _Signals:
    """What the text of a condition needs to know about the module's signals."""

    bits: dict[str, bool]  # see declared_signals
    signed: frozenset[str]

    def plain_unsigned(self, node: Any) -> bool:
        """Whether an expression is unsigned and has the same value in any larger width."""
        if isinstance(node, vast.IntConst):
            return not _literal_type(node.value)[1]
        if isinstance(node, vast.Identifier):
            return node.scope is None and node.name in self.bits and node.name not in self.signed
        if isinstance(node, vast.Pointer):  # a bit select, but not a word of a signed memory
            return isinstance(node.var, vast.Identifier) and node.var.name in self.bits
        return isinstance(node, _OPERANDS)


def _literal_type(text: str) -> tuple[int, bool]:
    """Width of a number and whether it is signed."""
    size, quote, rest = text.replace(" ", "").partition("'")
    if not quote:
        return 32, True
    return int(size.replace("_", "")) if size else 32, rest[:1] in "sS"


def _match(comp: Any, label: Any, kind: type, shared: Sequence[Any] = ()) -> str:
    """Test that ``comp`` matches one ``case`` label, honouring casez and casex wildcards.

    ``shared`` are the labels that fix the width and sign of the comparison: an operand of
    ``?:`` takes both from its sibling, whichever side is selected.
    """
    left, right = expr_text(comp), expr_text(label)
    shared = [other for other in shared if other is not label]
    if kind in (vast.CasezStatement, vast.CasexStatement):
        literal = _LITERAL.fullmatch(right) if isinstance(label, vast.IntConst) else None
        if literal is not None:
            wild = "zZ?" if kind is vast.CasezStatement else "xXzZ?"
            size, sign, base, digits = literal.groups()
            width = _BITS_PER_DIGIT[base.lower()]
            digits = digits.replace("_", "")
            if any(d in wild for d in digits):
                # Free bits are set on both sides. Bits above the label must be 0 in `comp`,
                # unless the label starts with x or z, which then fills them.
                free = "".join(("1" if d in wild else "0") * width for d in digits)
                value = "".join("1" * width if d in wild else _digit_bits(d, width) for d in digits)
                bits = int(size) if size else max(32, len(free))
                fill = value[0] if digits[0] in "xXzZ?" else "0"
                free = free.rjust(bits, free[0] if digits[0] in wild else "0")[-bits:]
                value = value.rjust(bits, fill)[-bits:]
                left = f"({left}) | {bits}'{sign}b{free}"
                right = f"{bits}'{sign}b{value}"
                if not shared:
                    return f"(({left}) == {right})"
    if shared:
        rest = expr_text(shared[-1])
        for other in reversed(shared[:-1]):
            rest = f"1'b1 ? ({expr_text(other)}) : ({rest})"
        right = f"1'b1 ? ({right}) : ({rest})"
    return f"(({left}) == ({right}))"


def _digit_bits(digit: str, width: int) -> str:
    return digit * width if digit in "xXzZ?" else format(int(digit, 16), f"0{width}b")


# ----------------------------------------------------------------------------------- lookup
@dataclass(frozen=True)
class LineConditions:
    """The conditions that decide whether the code of a line ever runs.

    Attributes:
        tests: conditions written on the line or, if it has none, those that guard its code.
        others: guards of further code on the line, such as the other branch of a one-line
            ``if`` or ``?:``. The line is dead only if these never hold either.
        unguarded: whether the line also holds code that no known condition guards.
    """

    tests: tuple[Condition, ...] = ()
    others: tuple[Condition, ...] = ()
    unguarded: bool = False


@dataclass(frozen=True)
class _Module:
    """What one module contributes to a lookup."""

    collected: _Collector
    # First and last line of every procedural block with the signals it assigns with `=`.
    blocks: tuple[tuple[tuple[int, int], frozenset[str]], ...]


class ConditionFinder:
    """Looks up the conditions of source lines, reading each module of a design once."""

    def __init__(self, artifact: ASTArtifact) -> None:
        """Create a finder for a design parsed by :func:`argus.frontend.parse_sources`."""
        self._artifact = artifact
        self._indexed = frozenset(
            number
            for number, line in enumerate(artifact.text.split("\n"), start=1)
            if re.search(r"[+-]\s*:", line)
        )
        self._modules: dict[str, _Module | None] = {}

    def at(self, flat_line: int) -> list[Condition]:
        """See :func:`conditions_at`."""
        return [
            condition
            for name, module in self._modules_at(flat_line)
            for condition in self._conditions(flat_line, name, _tests(module.collected, flat_line))
        ]

    def guards(self, flat_line: int) -> list[Condition]:
        """See :func:`guards_at`."""
        return [
            condition
            for name, module in self._modules_at(flat_line)
            for condition in self._conditions(flat_line, name, _guards(module.collected, flat_line))
        ]

    def line(self, flat_line: int) -> LineConditions:
        """All conditions of a line of the flattened design, for a verdict on the whole line."""
        tests: list[Condition] = []
        others: list[Condition] = []
        unguarded = False
        for name, module in self._modules_at(flat_line):
            found = module.collected
            own = _tests(found, flat_line)
            code = _guards(found, flat_line)
            if own:
                code = list(found.code.get(flat_line, ()))
                code += [
                    s.text
                    for s in found.sites
                    if s.negated and _covers(s.test, flat_line) and _covers(s.body, flat_line)
                ]
                others += self._conditions(flat_line, name, [c for c in code if c not in own])
            tests += self._conditions(flat_line, name, own or code)
            unguarded |= None in code
        return LineConditions(tuple(tests), tuple(others), unguarded)

    def hazard(self, condition: Condition) -> set[str]:
        """See :func:`blocking_hazard`."""
        module = self._module(condition.module)
        if module is None or self._artifact.line_map is None:
            return set()
        lines = self._artifact.line_map.flat_lines(condition.file, condition.line)
        used = set(re.findall(r"[A-Za-z_][\w$]*", condition.expr))
        return {
            name
            for span, assigned in module.blocks
            if any(_covers(span, line) for line in lines)
            for name in used & assigned
        }

    def _modules_at(self, flat_line: int) -> Iterator[tuple[str, _Module]]:
        for name, span in (self._artifact.module_spans or {}).items():
            if _covers(span, flat_line):
                module = self._module(name)
                if module is not None:
                    yield name, module

    def _module(self, name: str) -> _Module | None:
        if name not in self._modules:
            definition = _module(self._artifact, name)
            self._modules[name] = None if definition is None else self._read(name, definition)
        return self._modules[name]

    def _read(self, name: str, definition: Any) -> _Module:
        signed = frozenset(
            d.name
            for d in _declarations(definition)
            if isinstance(d, vast.Integer) or getattr(d, "signed", False)
        )
        signals = _Signals(declared_signals(self._artifact, name), signed)
        genvars = {n.name for n in _walk(definition) if isinstance(n, vast.Genvar)}
        collector = _Collector(signals, genvars, self._indexed)
        for item in definition.items or ():
            collector.visit(item, 0, None)
        return _Module(collector, tuple(_procedural_blocks(definition)))

    def _conditions(
        self, flat_line: int, module: str, texts: Iterable[str | None]
    ) -> list[Condition]:
        line_map = self._artifact.line_map
        location = line_map.get(flat_line) if line_map is not None else None
        if location is None:
            return []
        return [
            Condition(location.file, location.line, module, text)
            for text in dict.fromkeys(texts)
            if text is not None
        ]


def _covers(span: tuple[int, int] | None, line: int) -> bool:
    return span is not None and span[0] <= line <= span[1]


def _tests(found: _Collector, line: int) -> list[str | None]:
    return [s.text for s in found.sites if not s.negated and _covers(s.test, line)]


def _guards(found: _Collector, line: int) -> list[str | None]:
    """Guards of the code on a line; ``None`` stands for code without one."""
    code = found.code.get(line) or found.headers.get(line)
    if code:
        return list(code)
    # Nothing but `begin`, `end` or punctuation: the innermost branches around the line.
    around = [s for s in found.sites if _covers(s.body, line)]
    deepest = max((s.depth for s in around), default=0)
    return [s.text for s in around if s.depth == deepest]


def _procedural_blocks(definition: Any) -> Iterator[tuple[tuple[int, int], frozenset[str]]]:
    # pyverilog rejects task calls, so an assignment in the block itself is the only kind.
    for node in _walk(definition):
        span = _span(node) if isinstance(node, (vast.Always, vast.Initial)) else None
        if span is not None:
            targets = [n.left for n in _walk(node) if isinstance(n, vast.BlockingSubstitution)]
            yield span, frozenset(name for target in targets for name in _names(target))


def conditions_at(artifact: ASTArtifact, flat_line: int) -> list[Condition]:
    """Conditions whose test is written on a line of the flattened design.

    Args:
        artifact: result of :func:`argus.frontend.parse_sources`.
        flat_line: 1-based line of ``artifact.text``.

    Returns:
        One condition per distinct test, outermost first; empty if the line has none.
        Tests that use names unknown at module scope (function arguments, loop variables,
        block-local registers and parameters, genvars) or indexed part selects are skipped.
    """
    return ConditionFinder(artifact).at(flat_line)


def guards_at(artifact: ASTArtifact, flat_line: int) -> list[Condition]:
    """The innermost conditions that guard the code of a line: one per branch on it."""
    return ConditionFinder(artifact).guards(flat_line)


def blocking_hazard(artifact: ASTArtifact, condition: Condition) -> set[str]:
    """Signals whose value at module scope may differ from the value the condition sees.

    A check samples signals when the block has finished. If the procedural block around the
    condition assigns one of its signals with ``=``, the test may have seen an earlier value,
    so a proof of unreachability would not carry over.
    """
    return ConditionFinder(artifact).hazard(condition)
