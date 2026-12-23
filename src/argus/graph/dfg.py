"""AST -> DFG extraction.

Walks the dataflow tree pyverilog builds for every assigned signal and records it
as plain nodes/edges. No pygraphviz, no PDF/dot files, and no re-parsing.

Graph conventions (see CONTRACT.md):

* one ``signal`` node per net/register, id = hierarchical name (``top.out``);
* every operator / branch / constant / ... is its own node with a generated id;
* edges follow the DATA FLOW: operand -> operator -> assigned signal;
* branch inputs are labelled ``COND`` / ``TRUE`` / ``FALSE``; operator, concat and
  syscall inputs are labelled by operand position (``0``, ``1``, ...).

Nodes also carry a source line and a bit width (used by the digraph 2.0 builder, not written
to DFG 1.0 documents). A node uses the line pyverilog's AST gave it; an untagged branch takes
its condition's line, another untagged node the largest line among its operands, and the rest
the line of the statement they belong to.
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any

from pyverilog.dataflow.dataflow import (
    DFBranch,
    DFConcat,
    DFConstant,
    DFDelay,
    DFEvalValue,
    DFHighImpedance,
    DFOperator,
    DFPartselect,
    DFPointer,
    DFSyscall,
    DFTerminal,
    DFUndefined,
)

from argus._pyverilog.provenance import node_line
from argus.graph.analysis import analyze_ast
from argus.graph.dfg_types import DFGResult, Edge, Node
from argus.graph.inputs import load_ast_input

__all__ = ["build_dfg"]

_PREFIX = {
    "operator": "op",
    "branch": "br",
    "const": "const",
    "concat": "cat",
    "partselect": "ps",
    "pointer": "ptr",
    "delay": "dly",
    "syscall": "sys",
    "undefined": "undef",
    "highz": "hz",
    "unknown": "unk",
    "lut": "lut",
}

_BOOLEAN_OPS = frozenset(
    """Eq NotEq Eql NotEql LessThan GreaterThan LessEq GreaterEq Land Lor Ulnot Uand Uor Uxor
    Unand Unor Uxnor""".split()
)
_SHIFT_OPS = frozenset(("Sll", "Srl", "Sla", "Sra", "Power"))
_SIZED_CONST = re.compile(r"^(\d[\d_]*)\s*'")


def _short(name: str) -> str:
    """Last hierarchical component: ``top.u1.out`` -> ``out``."""
    return name.rsplit(".", 1)[-1]


def _int_value(node: Any) -> int | None:
    """Value of a constant dataflow node, ``None`` if it is not a plain integer."""
    if isinstance(node, DFEvalValue):
        return node.value if isinstance(node.value, int) else None
    if isinstance(node, DFConstant):
        try:
            value = node.eval()
        except (ValueError, TypeError, AttributeError):
            return None
        return value if isinstance(value, int) else None
    return None


def const_width(node: Any) -> int | None:
    """Declared width of a constant such as ``8'hFF``; ``None`` for unsized constants."""
    if isinstance(node, DFEvalValue):
        width = getattr(node, "width", None)
        return width if isinstance(width, int) and width != 32 else None
    match = _SIZED_CONST.match(str(getattr(node, "value", "")))
    return int(match.group(1).replace("_", "")) if match else None


def _range_width(msb: Any, lsb: Any) -> int | None:
    hi, lo = _int_value(msb), _int_value(lsb)
    return None if hi is None or lo is None else abs(hi - lo) + 1


def _tree_line(node: Any) -> int:
    """First line tag in a dataflow tree (depth first), ``0`` if there is none."""
    stack = [node]
    while stack:
        current = stack.pop()
        if current is None:
            continue
        if node_line(current):
            return node_line(current)
        if isinstance(current, DFBranch):
            stack += [current.falsenode, current.truenode, current.condnode]
        else:
            stack += reversed(getattr(current, "nextnodes", ()))
    return 0


class _Builder:
    def __init__(
        self, terms: Any, resolved_terms: Any = None, collapse_tables_from: int | None = None
    ) -> None:
        self.nodes: dict[str, Node] = {}
        self.edges: list[Edge] = []
        self._counter = 0
        self._collapse_from = collapse_tables_from
        self._line = 0  # line of the statement being walked
        self._dest = ""  # signal it assigns
        for key in sorted(terms, key=str):
            name = str(key)
            term = terms[key]
            termtype = tuple(sorted(str(t) for t in getattr(term, "termtype", ())))
            sized = (resolved_terms or {}).get(key, term)
            width = _range_width(getattr(sized, "msb", None), getattr(sized, "lsb", None))
            self.nodes[name] = Node(
                name,
                "signal",
                _short(name),
                termtype,
                line=getattr(term, "argus_line", 0),
                width=width,
            )

    # -- node / edge creation -------------------------------------------------

    def signal(self, name: str) -> str:
        if name not in self.nodes:  # referenced but not declared (e.g. hierarchical port)
            self.nodes[name] = Node(name, "signal", _short(name), ())
        return name

    def new(self, kind: str, label: str) -> str:
        self._counter += 1
        node_id = f"{_PREFIX[kind]}_{self._counter}"
        self.nodes[node_id] = Node(node_id, kind, label)
        return node_id

    def link(self, src: str, dst: str, label: str, sequential: bool = False) -> None:
        self.edges.append(Edge(src, dst, label, sequential, self._line))

    def start(self, dest: str, line: int) -> None:
        """Begin the bind that assigns ``dest``; ``line`` is its first statement's line."""
        self._dest = dest
        self._line = line

    def operand(self, child: Any, dst: str, label: str) -> str:
        """Walk ``child`` and link it into ``dst``; returns the child's node id."""
        src = self.walk(child)
        self.link(src, dst, label)
        return src

    def finish(self, node_id: str, tree: Any, width: int | None, inputs: list[str]) -> str:
        """Set line and width of a new node once its operands exist."""
        line = node_line(tree)
        if not line and inputs:
            if self.nodes[node_id].type == "branch":
                line = self.nodes[inputs[0]].line if self._own_line(inputs[0]) else 0
            else:
                line = max((self.nodes[i].line for i in inputs if self._own_line(i)), default=0)
        self.nodes[node_id] = replace(self.nodes[node_id], line=line or self._line, width=width)
        return node_id

    def _own_line(self, node_id: str) -> bool:
        # A signal node carries its declaration line, not the line of this use.
        return self.nodes[node_id].type != "signal"

    def _max_width(self, ids: list[str]) -> int | None:
        widths = [self.nodes[i].width for i in ids]
        known = [w for w in widths if w is not None]
        return max(known) if known else None

    # -- tree walk ------------------------------------------------------------

    def walk(self, node: Any) -> str:  # noqa: PLR0911, C901 - one branch per pyverilog node type
        if isinstance(node, DFTerminal):
            return self.signal(str(node.name))

        if isinstance(node, (DFConstant, DFEvalValue)):
            return self.finish(self.new("const", str(node.value)), node, const_width(node), [])

        if isinstance(node, DFOperator):
            op = self.new("operator", str(node.operator))
            ids = [self.operand(child, op, str(i)) for i, child in enumerate(node.nextnodes)]
            if node.operator in _BOOLEAN_OPS:
                width: int | None = 1
            elif node.operator in _SHIFT_OPS:
                width = self.nodes[ids[0]].width
            else:
                width = self._max_width(ids)
            return self.finish(op, node, width, ids)

        if isinstance(node, DFBranch):
            table = self._lookup_table(node)
            if table is not None:
                return self._add_table(node, *table)
            if isinstance(node.condnode, DFConstant) and not node_line(node.condnode):
                # `default:` of a case is a branch on a constant 1 that has no source line;
                # use the line of the default statement.
                node.condnode.argus_line = _tree_line(node.truenode)
            br = self.new("branch", "Branch")
            ids = [self.operand(node.condnode, br, "COND")]
            if node.truenode is not None:
                ids.append(self.operand(node.truenode, br, "TRUE"))
            if node.falsenode is not None:
                ids.append(self.operand(node.falsenode, br, "FALSE"))
            return self.finish(br, node, self._max_width(ids[1:]), ids)

        if isinstance(node, DFConcat):
            cat = self.new("concat", "Concat")
            ids = [self.operand(child, cat, str(i)) for i, child in enumerate(node.nextnodes)]
            widths = [self.nodes[i].width for i in ids]
            total = None if None in widths else sum(w for w in widths if w is not None)
            return self.finish(cat, node, total, ids)

        if isinstance(node, DFPartselect):
            ps = self.new("partselect", "Partselect")
            ids = [
                self.operand(node.var, ps, "VAR"),
                self.operand(node.msb, ps, "MSB"),
                self.operand(node.lsb, ps, "LSB"),
            ]
            width = 1 if node.msb == node.lsb else _range_width(node.msb, node.lsb)
            return self.finish(ps, node, width, ids)

        if isinstance(node, DFPointer):
            ptr = self.new("pointer", "Pointer")
            ids = [self.operand(node.var, ptr, "VAR"), self.operand(node.ptr, ptr, "PTR")]
            return self.finish(ptr, node, self.nodes[ids[0]].width, ids)

        if isinstance(node, DFDelay):
            dly = self.new("delay", "Delay")
            ids = [self.operand(node.nextnode, dly, "0")]
            return self.finish(dly, node, self.nodes[ids[0]].width, ids)

        if isinstance(node, DFSyscall):
            sc = self.new("syscall", str(node.syscall))
            ids = [self.operand(child, sc, str(i)) for i, child in enumerate(node.nextnodes)]
            return self.finish(sc, node, None, ids)

        if isinstance(node, DFUndefined):
            return self.finish(self.new("undefined", "Undefined"), node, None, [])
        if isinstance(node, DFHighImpedance):
            return self.finish(self.new("highz", "HighZ"), node, None, [])
        return self.finish(self.new("unknown", type(node).__name__), node, None, [])

    # -- constant lookup tables -------------------------------------------------

    def _lookup_table(self, node: Any) -> tuple[Any, Any, int, int, int] | None:
        """Recognize ``case (x) c0: y = k0; c1: y = k1; ...`` with constant entries.

        Returns ``(selector, default, entries, first line, last line)``, or ``None`` when
        collapsing is off, the chain is shorter than the limit, an entry is not constant, or
        the selector is the assigned register itself (that is a state machine, not a table).
        """
        if self._collapse_from is None:
            return None
        selector = None
        entries = 0
        lines: list[int] = []
        while isinstance(node, DFBranch):
            cond = node.condnode
            if not (
                isinstance(cond, DFOperator)
                and cond.operator == "Eq"
                and isinstance(cond.nextnodes[1], (DFConstant, DFEvalValue))
                and isinstance(node.truenode, (DFConstant, DFEvalValue))
            ):
                break
            if selector is None:
                selector = cond.nextnodes[0]
                if str(getattr(selector, "name", "")) == self._dest:
                    return None
            elif cond.nextnodes[0] != selector:
                break
            entries += 1
            lines.extend(x for x in (node_line(cond), node_line(node.truenode)) if x)
            node = node.falsenode
        if selector is None or entries < self._collapse_from:
            return None
        return selector, node, entries, min(lines, default=0), max(lines, default=0)

    def _add_table(
        self, node: Any, selector: Any, default: Any, entries: int, first: int, last: int
    ) -> str:
        lut = self.new("lut", f"Lut{entries}")
        ids = [self.operand(selector, lut, "SEL")]
        if default is not None:
            self.operand(default, lut, "DEFAULT")
        width = const_width(node.truenode)
        self.finish(lut, node, width, ids)
        self.nodes[lut] = replace(self.nodes[lut], line=first or self._line, line_end=last)
        return lut


def build_dfg(
    ast: Any,
    top_module: str | None = None,
    *,
    resolve_constants: bool = False,
    collapse_tables_from: int | None = None,
) -> DFGResult:
    """Build the Data Flow Graph of a design.

    Args:
        ast: pyverilog ``Source`` node, or path to an ``ast.pkl`` (see AST contract).
        top_module: top module name. Required for in-memory ASTs; defaults to the
            name recorded in a pickle.
        resolve_constants: fold parameters/constants (pyverilog's optimiser) before
            building the graph. Off by default to keep the graph faithful to the source.
        collapse_tables_from: collapse ``case`` lookup tables with at least this many constant
            entries (for example AES S-boxes) into one ``lut`` node; ``None`` keeps every entry.

    Raises:
        ValueError: when the top module cannot be determined.
    """
    loaded = load_ast_input(ast, top_module)
    if loaded.top_module is None:
        raise ValueError("top_module is required when passing an in-memory AST")

    analysis = analyze_ast(loaded.ast, loaded.top_module)
    terms = analysis.resolved_terms if resolve_constants else analysis.terms
    binddict = analysis.resolved_binddict if resolve_constants else analysis.binddict

    builder = _Builder(terms, analysis.resolved_terms, collapse_tables_from)
    for key in sorted(binddict, key=str):
        for bind in binddict[key]:
            dest = builder.signal(str(bind.dest))
            builder.start(dest, min(getattr(bind, "argus_lines", ()), default=0))
            root = builder.walk(bind.tree)
            builder.link(root, dest, "assign", sequential=bool(bind.isClockEdge()))

    return DFGResult(
        top_module=loaded.top_module,
        nodes=tuple(builder.nodes.values()),
        edges=tuple(builder.edges),
    )
