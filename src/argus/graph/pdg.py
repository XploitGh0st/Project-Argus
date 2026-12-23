"""Control dependence at statement level, computed from the AST.

For every ``always`` block, function and task, :func:`build_pdg` builds a control-flow graph
(entry, one node per simple statement, one decision node per ``if``/``case``/loop, exit),
computes its post-dominators and derives control dependence as Ferrante, Ottenstein and
Warren (1987) define it: a statement *directly* depends on a decision if it post-dominates one
branch of the decision but not the decision itself. The transitive closure of that relation is
the definition used by the project plan: the statement lies on a path from one of the
decision's branches but does not post-dominate the decision. :meth:`PDG.dependences` yields the
closure and marks the direct pairs.

``?:`` is a decision too. It controls the signal its expression is assigned to, in continuous
assignments, in statements of a block and in the arguments of instances and function calls.

Lines are lines of the *flattened* text (map them with
:class:`argus.frontend.source.LineMap`). ``initial`` blocks and generate conditions are not
analysed: the first do not exist in hardware and the second are resolved at elaboration.

:func:`match_dependences` carries the pairs over to the data-flow graph. pyverilog merges all
assignments of a register in a block into one expression tree, so the data-flow graph has no
node per assignment. A pair (decision, assignment) therefore becomes an edge from the node that
feeds the ``COND`` input of a branch to a signal if

(a) the branch lies on a line of the decision,
(b) the signal is reached from the branch through ``TRUE``, ``FALSE`` and ``assign`` edges only
    (the walk continues through the ``_rn<n>_x`` copies pyverilog makes for blocking
    assignments, and stops at any other signal), and
(c) the assignment assigns a signal with that short name.

All instances of a module share its source lines, so every instance gets its edges. A branch
whose condition is a plain signal has no reliable line in the data-flow graph; it is matched by
the condition's name instead of (a), and its line is corrected (if several decisions fit, to the
first one that follows the enclosing taken branch). Three special cases: the
``default`` of a ``case`` (a branch on the constant 1) gets no edge, because the conditions of
the other items already have one; a collapsed lookup table counts as a branch whose condition is
its ``SEL`` input; and pairs whose branch pyverilog dropped from the data flow get no edge.

:func:`root_dependences` computes the ``control_dep`` edges of Phase 1 (root signal of a
condition to every signal whose combinational cone contains the branch).
"""

from __future__ import annotations

import re
import sys
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Any

import networkx as nx
from pyverilog.vparser import ast as vast

from argus._pyverilog.provenance import ast_line
from argus.graph.dfg_types import DFGResult, Node

__all__ = [
    "PDG",
    "Assignment",
    "BlockPDG",
    "Decision",
    "Dependence",
    "MatchedDependences",
    "build_pdg",
    "match_dependences",
    "root_dependences",
    "short_name",
]

ENTRY, EXIT = 0, 1
_ASSIGNS = (vast.BlockingSubstitution, vast.NonblockingSubstitution)
_BLOCKS = (vast.Block, vast.ParallelBlock)
_LOOPS = (vast.ForStatement, vast.WhileStatement, vast.ForeverStatement)


@dataclass(frozen=True)
class Decision:
    """A point where control flow, or the value of a ``?:``, depends on a condition.

    Attributes:
        kind: ``if``, ``case``, ``loop`` or ``ternary``.
        line: line of the statement or expression.
        lines: every line on which a data-flow branch of this decision can be placed: the
            lines of the condition and, for ``case``, of all item labels.
        condition: the signal name if the condition is just a signal, else ``None``.
    """

    kind: str
    line: int
    lines: frozenset[int]
    condition: str | None = None


@dataclass(frozen=True)
class Assignment:
    """An assignment of one or more signals (several for a concatenation)."""

    line: int
    targets: tuple[str, ...]


@dataclass(frozen=True)
class Dependence:
    """``assignment`` is control dependent on ``decision``; ``direct``: in Ferrante's sense."""

    module: str
    decision: Decision
    assignment: Assignment
    direct: bool


@dataclass(frozen=True)
class BlockPDG:
    """Control flow and control dependence of one block.

    Attributes:
        module: module that contains the block.
        kind: ``always``, ``function`` or ``task``.
        line: line of the block.
        cfg: control-flow graph. Node 0 is the entry, node 1 the exit. Every node has the
            attributes ``kind`` (``entry``, ``exit``, ``decision``, ``assign`` or ``other``),
            ``line``, ``decision`` and ``assignment`` (``None`` where they do not apply).
        direct: node to the decision nodes it directly depends on.
        clocked: the block runs at a clock edge (``posedge`` or ``negedge`` in its sensitivity
            list).
    """

    module: str
    kind: str
    line: int
    cfg: nx.DiGraph
    direct: dict[int, frozenset[int]]
    clocked: bool = False

    def controllers(self, node: int) -> frozenset[int]:
        """All decision nodes that ``node`` depends on, directly or through other decisions."""
        seen: set[int] = set()
        stack = list(self.direct.get(node, ()))
        while stack:
            decision = stack.pop()
            if decision not in seen:
                seen.add(decision)
                stack.extend(self.direct.get(decision, ()))
        return frozenset(seen)


@dataclass(frozen=True)
class PDG:
    """Control dependence of a design: its blocks and the ``?:`` dependences."""

    blocks: tuple[BlockPDG, ...]
    ternaries: tuple[Dependence, ...]

    def registers(self) -> frozenset[tuple[str, str]]:
        """``(module, signal)`` of everything assigned at a clock edge.

        pyverilog only recognizes a clock by its name (it must contain ``clk`` or ``clock``).
        """
        return frozenset(
            (block.module, target)
            for block in self.blocks
            if block.clocked
            for _, assignment in block.cfg.nodes(data="assignment")
            if assignment is not None
            for target in assignment.targets
        )

    def dependences(self) -> Iterator[Dependence]:
        """Every (decision, assignment) pair of the design."""
        for block in self.blocks:
            for node, data in block.cfg.nodes(data=True):
                if data["assignment"] is None:
                    continue
                direct = block.direct.get(node, frozenset())
                for controller in sorted(block.controllers(node)):
                    yield Dependence(
                        block.module,
                        block.cfg.nodes[controller]["decision"],
                        data["assignment"],
                        controller in direct,
                    )
        yield from self.ternaries


def _walk(node: Any) -> Iterator[Any]:
    stack = [node]
    while stack:
        current = stack.pop()
        if current is None:
            continue
        yield current
        stack.extend(reversed(current.children()))


def _lines(*nodes: Any) -> frozenset[int]:
    return frozenset(line for n in nodes for x in _walk(n) if (line := ast_line(x)))


def _unwrap(node: Any) -> Any:
    while isinstance(node, (vast.Lvalue, vast.Rvalue)):
        node = node.var
    return node


def _signal_name(expr: Any) -> str | None:
    expr = _unwrap(expr)
    return expr.name if isinstance(expr, vast.Identifier) else None


def _targets(left: Any) -> tuple[str, ...]:
    """Names assigned by a left-hand side."""
    left = _unwrap(left)
    if isinstance(left, vast.Concat):  # LConcat is a Concat
        return tuple(dict.fromkeys(name for item in left.list for name in _targets(item)))
    while isinstance(left, (vast.Pointer, vast.Partselect)):
        left = left.var
    return (left.name,) if isinstance(left, vast.Identifier) else ()


class _CFGBuilder:
    """Builds the control-flow graph of one statement tree."""

    def __init__(self, line: int) -> None:
        self.graph = nx.DiGraph()
        self._add("entry", line)
        self._add("exit", line)
        self._leaving: dict[str, list[int]] = {}  # open named block -> its `disable` nodes

    def build(self, statement: Any) -> nx.DiGraph:
        for node in self._visit(statement, [ENTRY]):
            self.graph.add_edge(node, EXIT)
        if not self.graph.pred[EXIT]:
            self.graph.add_edge(ENTRY, EXIT)
        return self.graph

    def _add(
        self,
        kind: str,
        line: int,
        after: Iterable[int] = (),
        decision: Decision | None = None,
        assignment: Assignment | None = None,
    ) -> int:
        node = len(self.graph)
        self.graph.add_node(node, kind=kind, line=line, decision=decision, assignment=assignment)
        self.graph.add_edges_from((a, node) for a in after)
        return node

    def _decide(self, kind: str, statement: Any, after: list[int], *conditions: Any) -> int:
        line = ast_line(statement)
        name = _signal_name(conditions[0]) if kind != "case" and conditions else None
        decision = Decision(kind, line, _lines(*conditions) | {line}, name)
        return self._add("decision", line, after, decision=decision)

    def _visit(self, node: Any, after: list[int]) -> list[int]:
        """Add ``node`` behind the nodes ``after``; returns the nodes control leaves it from."""
        if node is None:
            return after
        if isinstance(node, _BLOCKS):
            return self._block(node, after)
        if isinstance(node, vast.SingleStatement):
            return self._visit(node.statement, after)
        if isinstance(node, _ASSIGNS):
            line = ast_line(node)
            assignment = Assignment(line, _targets(node.left))
            return [self._add("assign", line, after, assignment=assignment)]
        if isinstance(node, vast.IfStatement):
            decision = self._decide("if", node, after, node.cond)
            leaves = self._visit(node.true_statement, [decision])
            return _merge(leaves, self._visit(node.false_statement, [decision]))
        if isinstance(node, vast.CaseStatement):
            return self._case(node, after)
        if isinstance(node, _LOOPS):
            return self._loop(node, after)
        if isinstance(node, vast.WaitStatement):
            waiting = self._add("other", ast_line(node), after)
            return self._visit(node.statement, [waiting])
        other = self._add("other", ast_line(node), after)
        if isinstance(node, vast.Disable) and str(node.dest) in self._leaving:
            self._leaving[str(node.dest)].append(other)
            return []
        return [other]

    def _block(self, node: Any, after: list[int]) -> list[int]:
        name = str(node.scope) if node.scope else None
        shadowed = self._leaving.get(name) if name else None
        if name:
            self._leaving[name] = []
        for statement in node.statements or ():
            after = self._visit(statement, after)
        if name:
            after = _merge(after, self._leaving.pop(name))
            if shadowed is not None:
                self._leaving[name] = shadowed
        return after

    def _case(self, node: Any, after: list[int]) -> list[int]:
        labels = [c for item in node.caselist for c in (item.cond or ())]
        decision = self._decide("case", node, after, *labels)
        leaves: list[int] = []
        has_default = False
        for item in node.caselist:
            has_default = has_default or not item.cond
            leaves = _merge(leaves, self._visit(item.statement, [decision]))
        return leaves if has_default else _merge(leaves, [decision])

    def _loop(self, node: Any, after: list[int]) -> list[int]:
        if isinstance(node, vast.ForStatement):
            after = self._visit(node.pre, after)
        condition = getattr(node, "cond", None)
        decision = self._decide("loop", node, after, *([] if condition is None else [condition]))
        last = self._visit(node.statement, [decision])
        if isinstance(node, vast.ForStatement):
            last = self._visit(node.post, last)
        self.graph.add_edges_from((n, decision) for n in last)
        # `forever` never ends, but the exit must stay reachable to have post-dominators.
        return [decision]


def _merge(first: list[int], second: list[int]) -> list[int]:
    return list(dict.fromkeys([*first, *second]))


def _control_dependence(cfg: nx.DiGraph) -> dict[int, frozenset[int]]:
    """Ferrante control dependence: node -> decision nodes it directly depends on."""
    parent = nx.immediate_dominators(cfg.reverse(copy=False), EXIT)
    direct: dict[int, set[int]] = {}
    for branch in cfg:
        if len(cfg.succ[branch]) < 2 or branch not in parent:
            continue
        stop = parent[branch]
        for node in cfg.succ[branch]:
            while node != stop and node != EXIT:
                direct.setdefault(node, set()).add(branch)
                node = parent[node]
    return {node: frozenset(branches) for node, branches in direct.items()}


class _Collector:
    """Collects the blocks and ``?:`` dependences of all modules."""

    def __init__(self, modules: list[Any]) -> None:
        self._ports = {m.name: self._module_ports(m) for m in modules}
        self._functions: dict[str, list[str]] = {}
        self._module = ""
        self.blocks: list[BlockPDG] = []
        self.ternaries: list[Dependence] = []

    @staticmethod
    def _module_ports(module: Any) -> list[str]:
        ports = module.portlist.ports if module.portlist is not None else ()
        return [str(getattr(p, "name", None) or getattr(p.first, "name", "")) for p in ports]

    def module(self, module: Any) -> None:
        self._module = module.name
        nodes = [n for item in module.items or () for n in _walk(item)]
        self._functions = {
            n.name: [i.name for i in _walk(n) if isinstance(i, vast.Input)]
            for n in nodes
            if isinstance(n, vast.Function)
        }
        for node in nodes:
            if isinstance(node, vast.Always):
                self._add_block("always", node, node.statement)
            elif isinstance(node, (vast.Function, vast.Task)):
                kind = "function" if isinstance(node, vast.Function) else "task"
                self._add_block(kind, node, vast.Block(tuple(node.statement or ())))
            elif isinstance(node, (vast.Assign, *_ASSIGNS)):
                self._add_ternaries(node.right, ast_line(node), _targets(node.left))
            elif isinstance(node, vast.Instance):
                self._arguments(node.portlist, self._ports.get(node.module, []))
            elif isinstance(node, vast.FunctionCall):
                names = self._functions.get(str(node.name), [])
                for name, argument in zip(names, node.args or (), strict=False):
                    self._add_ternaries(argument, ast_line(argument), (name,))

    def _arguments(self, arguments: Iterable[Any], names: list[str]) -> None:
        for position, port in enumerate(arguments or ()):
            name = port.portname or (names[position] if position < len(names) else None)
            if name and port.argname is not None:
                self._add_ternaries(port.argname, ast_line(port), (str(name),))

    def _add_block(self, kind: str, node: Any, statement: Any) -> None:
        line = ast_line(node)
        cfg = _CFGBuilder(line).build(statement)
        sensitivity = getattr(node, "sens_list", None)
        clocked = sensitivity is not None and any(
            s.type in ("posedge", "negedge") for s in sensitivity.list
        )
        self.blocks.append(
            BlockPDG(self._module, kind, line, cfg, _control_dependence(cfg), clocked)
        )

    def _add_ternaries(self, expression: Any, line: int, targets: tuple[str, ...]) -> None:
        if not targets:
            return
        assignment = Assignment(line, targets)
        for node in _walk(expression):
            if isinstance(node, vast.Cond):
                own = ast_line(node)
                decision = Decision(
                    "ternary", own, _lines(node.cond) | {own}, _signal_name(node.cond)
                )
                self.ternaries.append(Dependence(self._module, decision, assignment, True))


def build_pdg(ast: Any) -> PDG:
    """Control dependence of every module of a pyverilog AST (its ``Source`` node)."""
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 16 * 1024))  # long else-if chains
    modules = [d for d in ast.description.definitions if isinstance(d, vast.ModuleDef)]
    collector = _Collector(modules)
    for module in modules:
        collector.module(module)
    return PDG(tuple(collector.blocks), tuple(collector.ternaries))


# ------------------------------------------------------------------ data-flow graph edges

_RENAMED = re.compile(r"^(?:_rn\d+_)+")
_DECISION_INPUT = {"branch": "COND", "lut": "SEL"}


@dataclass(frozen=True)
class MatchedDependences:
    """Control dependence on data-flow graph nodes.

    Attributes:
        edges: sorted ``(condition node, signal, label)``; the label is ``direct`` or
            ``nested`` (the closure pairs).
        branch_lines: corrected flattened line of branches whose condition is a signal.
        unmatched: branches and tables with a non-constant condition that got no edge.
    """

    edges: tuple[tuple[str, str, str], ...]
    branch_lines: dict[str, int]
    unmatched: tuple[str, ...]


def short_name(node: Node) -> str:
    """Name of a signal in its module, without pyverilog's ``_rn<n>_`` prefixes."""
    return _RENAMED.sub("", node.label)


def _assigned_signals(
    start: str, nodes: dict[str, Node], consumers: dict[str, list[tuple[str, str]]]
) -> list[Node]:
    """Signals that rule (b) reaches from a branch."""
    found: dict[str, Node] = {}
    stack = [start]
    while stack:
        for target, label in consumers.get(stack.pop(), ()):
            if label not in ("TRUE", "FALSE", "assign") or target in found:
                continue
            node = nodes[target]
            if node.type == "signal":
                found[target] = node
                if not _RENAMED.match(node.label):
                    continue
            stack.append(target)
    return list(found.values())


class _BranchLines:
    """Lines of branches, corrected for the ones whose condition is a signal."""

    def __init__(self, nodes: dict[str, Node], consumers: dict[str, list[tuple[str, str]]]) -> None:
        self._nodes = nodes
        self._consumers = consumers
        self.corrected: dict[str, int] = {}

    def line(self, branch: str) -> int:
        return self.corrected.get(branch, self._nodes[branch].line)

    def anchor(self, branch: str) -> int:
        """A line that the decision of ``branch`` cannot precede.

        It is the line of the closest branch that contains ``branch`` in its ``TRUE`` input; its
        own line if there is none.
        """
        current = branch
        while True:
            for target, label in self._consumers.get(current, ()):
                if self._nodes[target].type == "branch" and label in ("TRUE", "FALSE"):
                    if label == "TRUE":
                        return self.line(target)
                    current = target
                    break
            else:
                return self._nodes[branch].line


def _closest_decision(
    candidates: list[tuple[Decision, bool]], line: int, anchor: int
) -> tuple[Decision, bool]:
    """The decision of a branch on a signal, among all that test it for the same target."""

    def distance(candidate: tuple[Decision, bool]) -> tuple[bool, bool, int]:
        decision, _ = candidate
        tagged = decision.kind == "ternary" and line in decision.lines  # `?:` keeps its line
        return not tagged, decision.line < anchor, abs(decision.line - anchor)

    return min(candidates, key=distance)


def match_dependences(
    dfg: DFGResult, pdg: PDG, module_at: Callable[[int], str | None]
) -> MatchedDependences:
    """Find the graph edges of the (decision, assignment) pairs; see the module docstring.

    Args:
        dfg: data-flow graph of the design.
        pdg: control dependence of the same AST.
        module_at: module that contains a flattened line.
    """
    by_line: dict[tuple[int, str], bool] = {}  # (line, target) -> direct
    by_name: dict[tuple[str, str, str], list[tuple[Decision, bool]]] = defaultdict(list)
    for dependence in pdg.dependences():
        decision = dependence.decision
        for target in dependence.assignment.targets:
            for line in decision.lines:
                key = (line, target)
                by_line[key] = by_line.get(key, False) or dependence.direct
            if decision.condition is not None:
                by_name[dependence.module, decision.condition, target].append(
                    (decision, dependence.direct)
                )

    nodes = {n.id: n for n in dfg.nodes}
    consumers: dict[str, list[tuple[str, str]]] = defaultdict(list)
    condition_of: dict[str, str] = {}
    for edge in dfg.edges:
        consumers[edge.src].append((edge.dst, edge.label))
        if edge.label == _DECISION_INPUT.get(nodes[edge.dst].type):
            condition_of[edge.dst] = edge.src

    edges: dict[tuple[str, str], bool] = {}
    lines = _BranchLines(nodes, consumers)
    unmatched: list[str] = []
    for branch in (n.id for n in dfg.nodes if n.id in condition_of):  # outer branches first
        source = condition_of[branch]
        condition = nodes[source]
        if condition.type == "const":
            continue
        line = nodes[branch].line
        named = condition.type == "signal" and nodes[branch].type == "branch"
        matched = False
        for signal in _assigned_signals(branch, nodes, consumers):
            target = short_name(signal)
            direct = by_line.get((line, target))
            if named:
                candidates = by_name.get((module_at(line) or "", short_name(condition), target))
                if candidates:
                    decision, direct = _closest_decision(candidates, line, lines.anchor(branch))
                    if line not in decision.lines:
                        lines.corrected.setdefault(branch, decision.line)
                else:
                    direct = None
            if direct is None:
                continue
            matched = True
            pair = (source, signal.id)
            edges[pair] = edges.get(pair, False) or direct
        if not matched:
            unmatched.append(branch)
    return MatchedDependences(
        tuple(sorted((s, t, "direct" if d else "nested") for (s, t), d in edges.items())),
        lines.corrected,
        tuple(unmatched),
    )


def root_dependences(dfg: DFGResult) -> list[tuple[str, str]]:
    """The ``control_dep`` edges of :func:`argus.graph.merge_v1.merge_graphs`, sorted.

    Phase 1 walks back from every ``assign`` edge without crossing a clock edge, collects the
    branches it meets, and links the root signals and constants of their conditions to the
    assigned signal. The result here is the same set of edges; it is computed once per strongly
    connected component of the combinational graph, with sets of roots stored as bit masks.
    """
    nodes = {n.id: n for n in dfg.nodes}
    combinational = nx.DiGraph()
    combinational.add_nodes_from(nodes)
    has_assign: set[str] = set()
    conditions: dict[str, list[str]] = defaultdict(list)
    for edge in dfg.edges:
        if edge.label == "COND":
            conditions[edge.dst].append(edge.src)
        if not edge.sequential:
            combinational.add_edge(edge.src, edge.dst)
            if edge.label == "assign":
                has_assign.add(edge.dst)

    roots: list[str] = []
    component_of: dict[str, int] = {}
    root_masks: list[int] = []  # roots in the cone of a component
    control_masks: list[int] = []  # roots of the conditions of the branches in the cone
    # Tarjan's algorithm yields a component after all components it reaches, so walking the
    # reversed graph yields every component after its inputs.
    backwards = combinational.reverse(copy=False)
    for index, component in enumerate(nx.strongly_connected_components(backwards)):
        root_mask = control_mask = 0
        for name in component:
            component_of[name] = index
            inputs = combinational.pred[name]
            is_leaf = nodes[name].type in ("signal", "const") and name not in has_assign
            if not inputs or is_leaf:
                root_mask |= 1 << len(roots)
                roots.append(name)
            for source in inputs:
                if source not in component:
                    root_mask |= root_masks[component_of[source]]
                    control_mask |= control_masks[component_of[source]]
        root_masks.append(root_mask)
        for name in component:
            for source in conditions.get(name, ()):
                control_mask |= root_masks[component_of[source]]
        control_masks.append(control_mask)

    assigned: dict[str, int] = defaultdict(int)
    for edge in dfg.edges:
        if edge.label == "assign":
            assigned[edge.dst] |= control_masks[component_of[edge.src]]
    return sorted(
        (root, target)
        for target, mask in assigned.items()
        for root in _members(mask, roots)
        if root != target
    )


def _members(mask: int, names: list[str]) -> Iterator[str]:
    while mask:
        lowest = mask & -mask
        yield names[lowest.bit_length() - 1]
        mask ^= lowest
