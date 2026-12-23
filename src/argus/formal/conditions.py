"""Turn a source line into the conditions that guard it.

A *condition* is the test of an ``if`` or ``?:``, the match of one ``case`` item, or a 1-bit
expression assigned to a signal (``assign trigger = count == 16'hBEEF;``). Text is generated
from the AST, so it is valid at module scope in the normalized design.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from pyverilog.ast_code_generator.codegen import ASTCodeGenerator
from pyverilog.vparser import ast as vast

from argus.formal.types import Condition
from argus.frontend.artifact import ASTArtifact

__all__ = [
    "ConditionFinder",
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

    ``lines`` is empty (``(0, 0)``) for the negated test of an ``else`` branch: an alert on
    the ``if`` line means the test itself.
    """

    text: str
    test: tuple[int, int]
    lines: tuple[int, int]
    body: tuple[int, int] | None
    depth: int


@dataclass
class _Collector:
    bits: dict[str, bool]
    hidden: set[str]  # names that do not exist at module scope
    sites: list[_Site] = field(default_factory=list)

    def add(
        self,
        test: Any,
        text: str,
        lines: tuple[int, int] | None,
        body: tuple[int, int] | None,
        depth: int,
        negated: bool = False,
    ) -> None:
        if lines is not None and not (_names(test) & self.hidden):
            self.sites.append(_Site(text, lines, (0, 0) if negated else lines, body, depth))

    # ---- statements
    def visit(self, node: Any, depth: int) -> None:
        if isinstance(node, (vast.Function, vast.Task)):
            return  # their arguments do not exist at module scope
        if isinstance(node, vast.IfStatement):
            self._if(node, depth)
        elif isinstance(node, vast.CaseStatement):
            self._case(node, depth)
        elif isinstance(node, vast.ForStatement):
            self._scoped(node, _names(node.pre.left) if node.pre is not None else set(), depth)
        elif isinstance(node, vast.Block):
            local = {
                v.name
                for s in node.statements or ()
                if isinstance(s, vast.Decl)
                for v in s.list
                if isinstance(v, vast.Variable)
            }
            self._scoped(node, local, depth)
        elif isinstance(node, vast.Cond):
            self._ternary(node, depth)
        else:
            if isinstance(node, _ASSIGNMENTS):
                self._assignment(node, depth)
            for child in node.children():
                self.visit(child, depth)

    def _scoped(self, node: Any, names: set[str], depth: int) -> None:
        added = names - self.hidden
        self.hidden |= added
        for child in node.children():
            self.visit(child, depth)
        self.hidden -= added

    def _if(self, node: Any, depth: int) -> None:
        text = expr_text(node.cond)
        lines = _span(node.cond) or (node.lineno, node.lineno)
        lines = (min(lines[0], node.lineno or lines[0]), lines[1])
        self.add(node.cond, text, lines, _span(node.true_statement), depth)
        self.visit(node.cond, depth)
        if node.true_statement is not None:
            self.visit(node.true_statement, depth + 1)
        if node.false_statement is not None:
            self.add(node.cond, f"!({text})", lines, _span(node.false_statement), depth, True)
            self.visit(node.false_statement, depth + 1)

    def _ternary(self, node: Any, depth: int) -> None:
        text, lines = expr_text(node.cond), _span(node.cond)
        self.add(node.cond, text, lines, _span(node.true_value), depth)
        self.add(node.cond, f"!({text})", lines, _span(node.false_value), depth, True)
        self.visit(node.cond, depth)
        self.visit(node.true_value, depth + 1)
        self.visit(node.false_value, depth + 1)

    def _case(self, node: Any, depth: int) -> None:
        kind = type(node)
        self.visit(node.comp, depth)
        matches: list[str] = []
        for item in node.caselist or ():
            if item.cond is None:
                text = f"!({' || '.join(matches)})" if matches else "1'b1"
                lines: tuple[int, int] | None = (item.lineno, item.lineno) if item.lineno else None
            else:
                tests = [_match(node.comp, label, kind) for label in item.cond]
                text = " || ".join(tests)
                matches += tests
                lines = _span(*item.cond)
            holder = vast.Block(tuple(item.cond or ()) + (node.comp,))
            self.add(holder, text, lines, _span(item.statement), depth)
            if item.statement is not None:
                self.visit(item.statement, depth + 1)

    def _assignment(self, node: Any, depth: int) -> None:
        value = node.right.var if isinstance(node.right, vast.Rvalue) else node.right
        if isinstance(value, vast.Identifier) or not self._one_bit(value):
            return
        span = _span(node.right)
        if span is not None:
            first = min(span[0], node.lineno or span[0])
            self.add(value, expr_text(value), (first, span[1]), None, depth)

    def _one_bit(self, node: Any) -> bool:
        if isinstance(node, _COMPARISONS):
            return True
        if isinstance(node, vast.Identifier):
            return node.scope is None and self.bits.get(node.name, False)
        if isinstance(node, vast.Pointer):  # a bit select, unless it selects a memory word
            return isinstance(node.var, vast.Identifier) and node.var.name in self.bits
        if isinstance(node, vast.Unot):
            return self._one_bit(node.right)
        if isinstance(node, _BITWISE):
            return self._one_bit(node.left) and self._one_bit(node.right)
        return False


def _match(comp: Any, label: Any, kind: type) -> str:
    """Test that ``comp`` matches one ``case`` label, honouring casez and casex wildcards."""
    left, right = expr_text(comp), expr_text(label)
    if kind in (vast.CasezStatement, vast.CasexStatement):
        literal = _LITERAL.fullmatch(right) if isinstance(label, vast.IntConst) else None
        if literal is not None:
            wild = "zZ?" if kind is vast.CasezStatement else "xXzZ?"
            size, _, base, digits = literal.groups()
            width = _BITS_PER_DIGIT[base.lower()]
            digits = digits.replace("_", "")
            if any(d in wild for d in digits):
                mask = "".join("0" * width if d in wild else "1" * width for d in digits)
                value = "".join("0" * width if d in wild else _digit_bits(d, width) for d in digits)
                bits = int(size) if size else max(32, len(mask))
                mask, value = mask.rjust(bits, "0")[-bits:], value.rjust(bits, "0")[-bits:]
                return f"((({left}) & {bits}'b{mask}) == {bits}'b{value})"
    return f"(({left}) == ({right}))"


def _digit_bits(digit: str, width: int) -> str:
    return digit * width if digit in "xXzZ?" else format(int(digit, 16), f"0{width}b")


# ----------------------------------------------------------------------------------- lookup
class ConditionFinder:
    """Looks up the conditions of source lines, reading each module of a design once."""

    def __init__(self, artifact: ASTArtifact) -> None:
        """Create a finder for a design parsed by :func:`argus.frontend.parse_sources`."""
        self._artifact = artifact
        self._lines = artifact.text.split("\n")
        self._sites: dict[str, list[_Site]] = {}

    def at(self, flat_line: int) -> list[Condition]:
        """See :func:`conditions_at`."""
        module, sites = self._module_sites(flat_line)
        hits = [s.text for s in sites if s.lines[0] <= flat_line <= s.lines[1]]
        return self._conditions(flat_line, module, hits)

    def guards(self, flat_line: int) -> list[Condition]:
        """See :func:`guards_at`."""
        module, sites = self._module_sites(flat_line)
        bodies = [
            (s.depth, s.body[0] - s.body[1], s.text)
            for s in sites
            if s.body and s.body[0] <= flat_line <= s.body[1]
        ]
        if not bodies:
            return []
        # Deepest first; among branches of equal depth, the one with the tightest body.
        best = max(bodies, key=lambda entry: entry[:2])
        return self._conditions(flat_line, module, [best[2]])

    def _module_sites(self, flat_line: int) -> tuple[str, list[_Site]]:
        module = self._artifact.module_at(flat_line)
        if module is None:
            return "", []
        if module not in self._sites:
            self._sites[module] = self._collect(module)
        return module, self._sites[module]

    def _collect(self, module: str) -> list[_Site]:
        definition = _module(self._artifact, module)
        if definition is None:
            return []
        genvars = {n.name for n in _walk(definition) if isinstance(n, vast.Genvar)}
        collector = _Collector(declared_signals(self._artifact, module), genvars)
        for item in definition.items or ():
            collector.visit(item, 0)
        return [s for s in collector.sites if not self._indexed(s)]

    def _indexed(self, site: _Site) -> bool:
        # pyverilog reads `a[i +: w]` as `a[i : i + w]`, so regenerated text would be wrong.
        source = "\n".join(self._lines[site.test[0] - 1 : site.test[1]])
        return re.search(r"[+-]:", source) is not None

    def _conditions(self, flat_line: int, module: str, texts: Iterable[str]) -> list[Condition]:
        line_map = self._artifact.line_map
        location = line_map.get(flat_line) if line_map is not None else None
        if location is None:
            return []
        return [
            Condition(location.file, location.line, module, text) for text in dict.fromkeys(texts)
        ]


def conditions_at(artifact: ASTArtifact, flat_line: int) -> list[Condition]:
    """Conditions whose test is written on a line of the flattened design.

    Args:
        artifact: result of :func:`argus.frontend.parse_sources`.
        flat_line: 1-based line of ``artifact.text``.

    Returns:
        One condition per distinct test, outermost first; empty if the line has none.
        Tests that use names unknown at module scope (function arguments, loop variables,
        block-local registers, genvars) or indexed part selects are skipped.
    """
    return ConditionFinder(artifact).at(flat_line)


def guards_at(artifact: ASTArtifact, flat_line: int) -> list[Condition]:
    """The innermost condition that guards a payload line (at most one entry)."""
    return ConditionFinder(artifact).guards(flat_line)


def blocking_hazard(artifact: ASTArtifact, condition: Condition) -> set[str]:
    """Signals whose value at module scope may differ from the value the condition sees.

    A check samples signals when the block has finished. If the ``always`` block around the
    condition assigns one of its signals with ``=``, the test may have seen an earlier value,
    so a proof of unreachability would not carry over.
    """
    definition = _module(artifact, condition.module)
    if definition is None or artifact.line_map is None:
        return set()
    lines = set(artifact.line_map.flat_lines(condition.file, condition.line))
    used = set(re.findall(r"[A-Za-z_][\w$]*", condition.expr))
    for node in _walk(definition):
        if isinstance(node, vast.Always):
            span = _span(node)
            if span is not None and any(span[0] <= n <= span[1] for n in lines):
                assigned: set[str] = set()
                for inner in _walk(node):
                    if isinstance(inner, vast.BlockingSubstitution):
                        assigned |= _names(inner.left)
                return used & assigned
    return set()
