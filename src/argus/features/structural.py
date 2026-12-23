"""Structural node features of a digraph 2.0, and the index they share with the rarity features.

:func:`structural_matrix` returns the columns below. None of them uses a name, an id or a
position in the file. ``log`` means ``log1p``.

=========================  =====================================================================
``struct_width``           log of the bit width (0 if unknown)
``struct_width_known``     the width is known
``struct_is_register``     signal assigned at a clock edge
``struct_is_counter``      register whose next value can be itself plus or minus a constant
``struct_is_fsm_state``    state register found by :mod:`argus.graph.fsm_structural`
``struct_mux_height``      log of the longest chain of branches below a signal or branch
``struct_mux_level``       log of the number of branches between a node and the assigned signal
``struct_is_condition``    the node is the condition of a branch
``struct_cond_fanout``     log of the number of branches that test the same expression
``struct_const_operand``   operator with a constant or parameter operand
``struct_cmp_width``       log of the width of the widest operand of a comparison
``struct_cmp_counter``     comparison that reads a counter
``struct_cmp_fsm_state``   comparison that reads a state register
``struct_in_<kind>``       log of the in-degree over ``data``, ``cond`` or ``register`` edges
``struct_out_<kind>``      log of the out-degree over the same kinds
=========================  =====================================================================

The two degree columns of every ``control_dep`` kind are named ``cdep_*`` and live in
:mod:`argus.features.v2`, so that a caller can drop them.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Hashable, Set
from functools import cached_property

import numpy as np
import numpy.typing as npt

from argus.graph.digraph import Digraph
from argus.graph.fsm_structural import (
    PARAMETER_TYPES,
    RegisterInfo,
    analyse_registers,
    parse_constant,
)

__all__ = [
    "COMPARISONS",
    "EQUALITIES",
    "LOGICAL",
    "STRUCTURAL_COLUMNS",
    "GraphIndex",
    "structural_matrix",
]

FloatArray = npt.NDArray[np.float32]

EQUALITIES = frozenset({"Eq", "Eql", "NotEq", "NotEql"})
COMPARISONS = EQUALITIES | {"LessThan", "GreaterThan", "LessEq", "GreaterEq"}
LOGICAL = frozenset(
    {"Land", "Lor", "Ulnot", "Uand", "Uor", "Uxor", "Unand", "Unor", "Uxnor"}
)  # operands are evaluated at their own width
_SHIFTS = frozenset({"Sll", "Srl", "Sla", "Sra", "Power"})
_KINDS = ("data", "cond", "register")
_ORDER = {"COND": 0, "TRUE": 1, "FALSE": 2, "VAR": 0, "MSB": 1, "LSB": 2, "PTR": 1, "SEL": 0}
#: Width of an expression without a declared width (Verilog's unsized numbers and integers).
UNSIZED = 32

STRUCTURAL_COLUMNS = (
    "struct_width",
    "struct_width_known",
    "struct_is_register",
    "struct_is_counter",
    "struct_is_fsm_state",
    "struct_mux_height",
    "struct_mux_level",
    "struct_is_condition",
    "struct_cond_fanout",
    "struct_const_operand",
    "struct_cmp_width",
    "struct_cmp_counter",
    "struct_cmp_fsm_state",
    *(f"struct_{side}_{kind}" for kind in _KINDS for side in ("in", "out")),
)


class GraphIndex:
    """Integer view of a digraph 2.0; nodes are numbered by their position in ``graph.nodes``.

    Attributes:
        graph: the digraph.
        size: number of nodes.
        position: node id to number.
        edges: edge kind to ``(sources, targets)``.
        inputs: per node its operands ``(source, label)`` over ``data`` and ``cond`` edges, in
            operand order.
        next_values: register to the roots of its next-value trees.
        is_signal: per node, whether it is a signal.
        is_parameter: per node, whether it is a signal fixed at elaboration.
    """

    def __init__(self, graph: Digraph) -> None:
        self.graph = graph
        self.size = len(graph.nodes)
        self.position = {n.id: i for i, n in enumerate(graph.nodes)}
        self.inputs: list[list[tuple[int, str]]] = [[] for _ in graph.nodes]
        self.next_values: dict[int, list[int]] = defaultdict(list)
        pairs: dict[str, tuple[list[int], list[int]]] = defaultdict(lambda: ([], []))
        for edge in graph.edges:
            source, target = self.position[edge.src], self.position[edge.dst]
            sources, targets = pairs[edge.kind]
            sources.append(source)
            targets.append(target)
            if edge.kind in ("data", "cond"):
                self.inputs[target].append((source, edge.label))
            elif edge.kind == "register":
                self.next_values[target].append(source)
        for operands in self.inputs:
            if len(operands) > 1:
                operands.sort(key=lambda o: int(o[1]) if o[1].isdigit() else _ORDER.get(o[1], 3))
        self.edges = {
            kind: (np.asarray(s, dtype=np.int64), np.asarray(t, dtype=np.int64))
            for kind, (s, t) in pairs.items()
        }
        self.is_signal = [n.type == "signal" for n in graph.nodes]
        self.is_parameter = [
            n.type == "signal" and bool(n.termtype) and PARAMETER_TYPES.issuperset(n.termtype)
            for n in graph.nodes
        ]

    def pairs(self, *kinds: str) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
        """``(sources, targets)`` of all edges of the given kinds."""
        found = [self.edges[k] for k in kinds if k in self.edges]
        if not found:
            empty = np.zeros(0, dtype=np.int64)
            return empty, empty
        return np.concatenate([s for s, _ in found]), np.concatenate([t for _, t in found])

    def degrees(self, *kinds: str) -> tuple[FloatArray, FloatArray]:
        """In- and out-degree of every node over the given edge kinds."""
        sources, targets = self.pairs(*kinds)
        return (
            np.bincount(targets, minlength=self.size).astype(np.float32),
            np.bincount(sources, minlength=self.size).astype(np.float32),
        )

    def assignments(self) -> list[tuple[int, int]]:
        """``(expression, signal)`` of every assignment whose right side is not a signal."""
        sources, targets = self.pairs("data", "register")
        return [
            (s, t)
            for s, t in zip(sources.tolist(), targets.tolist(), strict=True)
            if self.is_signal[t] and not self.is_signal[s]
        ]

    def operand(self, node: int, label: str) -> int | None:
        """The operand of ``node`` with this edge label."""
        return next((source for source, name in self.inputs[node] if name == label), None)

    @cached_property
    def registers(self) -> dict[int, RegisterInfo]:
        """Structural classification of every signal that holds state."""
        found = analyse_registers(self.graph.nodes, self.graph.edges)
        return {self.position[name]: info for name, info in found.items()}

    @cached_property
    def expression_order(self) -> list[int]:
        """All nodes that are not signals, operands before the operators that use them."""
        order: list[int] = []
        done = list(self.is_signal)
        for start in range(self.size):
            stack = [start]
            while stack:
                node = stack[-1]
                if done[node]:
                    stack.pop()
                    continue
                waiting = [s for s, _ in self.inputs[node] if not done[s]]
                if waiting:
                    stack.extend(waiting)
                else:
                    done[node] = True
                    order.append(node)
                    stack.pop()
        return order

    @cached_property
    def widths(self) -> list[int]:
        """Self-determined width of every node; :data:`UNSIZED` if it is not known."""
        return [n.width or UNSIZED for n in self.graph.nodes]

    @cached_property
    def context_widths(self) -> list[int]:
        """Width at which each expression is evaluated (IEEE 1364, section 5.4).

        Operands of arithmetic, bitwise and conditional operators take the width of the
        expression they are part of, up to the assigned signal; comparisons, logical operators,
        concatenations and selections start a new context.
        """
        context = list(self.widths)
        for source, target in self.assignments():
            context[source] = max(context[source], self.widths[target])
        for node in reversed(self.expression_order):
            item, operands = self.graph.nodes[node], self.inputs[node]
            if item.type == "branch":
                shared = [s for s, label in operands if label != "COND"]
                width = context[node]
            elif item.type == "operator" and item.label in COMPARISONS:
                shared = [s for s, _ in operands]
                width = max(self.widths[s] for s in shared)
            elif item.type == "operator" and item.label in _SHIFTS:
                shared, width = [operands[0][0]], context[node]
            elif item.type == "operator" and item.label not in LOGICAL:
                shared, width = [s for s, _ in operands], context[node]
            else:
                continue
            for source in shared:
                if not self.is_signal[source]:
                    context[source] = max(context[source], width)
        return context

    @cached_property
    def value_numbers(self) -> list[int]:
        """Equal numbers for equal expressions: same operators over the same signals."""
        numbers = list(range(self.size))
        known: dict[Hashable, int] = {}
        for node in self.expression_order:
            item = self.graph.nodes[node]
            label: Hashable = item.label
            if item.type == "const":
                constant = parse_constant(item.label)
                label = item.label if constant is None else (constant.value, constant.care)
            operands = tuple((name, numbers[s]) for s, name in self.inputs[node])
            key = (item.type, label, item.width, self.context_widths[node], operands)
            if item.type in ("undefined", "highz", "unknown"):
                continue
            numbers[node] = known.setdefault(key, node)
        return numbers

    def is_fixed(self, node: int) -> bool:
        """Whether the node is a constant or a parameter."""
        return self.is_parameter[node] or self.graph.nodes[node].type == "const"

    def comparison_reads(self, node: int, registers: Set[int]) -> bool:
        """Whether an operand of ``node`` is one of ``registers`` or a part of it."""
        for source, _ in self.inputs[node]:
            if self.graph.nodes[source].type == "partselect":
                source = self.inputs[source][0][0]
            if source in registers:
                return True
        return False


def _mux_shape(index: GraphIndex) -> tuple[FloatArray, FloatArray]:
    """Height of the branch tree below, and number of branches above, every node."""
    nodes = index.graph.nodes
    height = np.zeros(index.size, dtype=np.float32)
    level = np.zeros(index.size, dtype=np.float32)
    arms = {
        node: [s for s, name in index.inputs[node] if name in ("TRUE", "FALSE")]
        for node in index.expression_order
        if nodes[node].type == "branch"
    }
    for node, sources in arms.items():  # inner branches first
        height[node] = 1 + max((height[s] for s in sources if not index.is_signal[s]), default=0)
    for source, target in index.assignments():
        height[target] = max(height[target], height[source])
    for node in reversed(arms):
        for source in arms[node]:
            if not index.is_signal[source]:
                level[source] = max(level[source], level[node] + 1)
    return height, level


def structural_matrix(index: GraphIndex) -> FloatArray:
    """The :data:`STRUCTURAL_COLUMNS` of every node, in the order of ``graph.nodes``."""
    nodes = index.graph.nodes
    columns = {name: np.zeros(index.size, dtype=np.float32) for name in STRUCTURAL_COLUMNS}
    counters = {r for r, info in index.registers.items() if info.is_counter}
    states = {r for r, info in index.registers.items() if info.is_fsm_state}
    columns["struct_is_register"][list(index.next_values)] = 1
    columns["struct_is_counter"][list(counters)] = 1
    columns["struct_is_fsm_state"][list(states)] = 1

    height, level = _mux_shape(index)
    columns["struct_mux_height"] = np.log1p(height)
    columns["struct_mux_level"] = np.log1p(level)

    numbers = index.value_numbers
    conditions = index.edges.get("cond", index.pairs())[0].tolist()
    tested = Counter(numbers[c] for c in conditions)
    for condition in conditions:
        columns["struct_is_condition"][condition] = 1
        if nodes[condition].type != "const":  # `default` branches all test the constant 1
            columns["struct_cond_fanout"][condition] = np.log1p(tested[numbers[condition]])

    for i, node in enumerate(nodes):
        if node.width is not None:
            columns["struct_width"][i] = np.log1p(node.width)
            columns["struct_width_known"][i] = 1
        if node.type != "operator":
            continue
        operands = [s for s, _ in index.inputs[i]]
        columns["struct_const_operand"][i] = any(index.is_fixed(s) for s in operands)
        if node.label in COMPARISONS:
            widths = [w for s in operands if (w := nodes[s].width) and not index.is_parameter[s]]
            columns["struct_cmp_width"][i] = np.log1p(max(widths, default=0))
            columns["struct_cmp_counter"][i] = index.comparison_reads(i, counters)
            columns["struct_cmp_fsm_state"][i] = index.comparison_reads(i, states)

    for kind in _KINDS:
        incoming, outgoing = index.degrees(kind)
        columns[f"struct_in_{kind}"] = np.log1p(incoming)
        columns[f"struct_out_{kind}"] = np.log1p(outgoing)
    return np.column_stack([columns[name] for name in STRUCTURAL_COLUMNS]).astype(np.float32)
