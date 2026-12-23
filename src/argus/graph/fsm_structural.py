"""State registers and counters, recognized by structure instead of by name.

:func:`analyse_registers` follows the next value of every register back through
``TRUE``/``FALSE`` inputs of branches and through combinational signals (so the two-process style
``state <= next_state`` works) to the *leaves* of the selection tree. With them, a register is

* a **state register** if a condition of the tree reads the register itself (through
  combinational logic), more than half of the leaves are constants or parameters, and at least
  two of these constants differ. A leaf that is the register itself (hold) does not count;
* a **counter** if a leaf is the register plus or minus a constant.

Phase 1 (:mod:`argus.graph.fsm`) only looks at registers whose name contains ``state``, ``cnt``
and the like. Here names play no role, so renaming a register changes nothing. A one-bit flag
that is set and cleared depending on its own value is a two-state machine under this definition.

Signals of level-sensitive blocks that depend on themselves (``always @(rst, clk) n = n + 1``,
as some Trust-Hub counters are written) hold state too and are analysed in the same way.

:func:`transition_edges` stores the result in the digraph as ``fsm_trans`` edges. No state
nodes are added: each edge runs from the node that supplies a next state (constant, parameter or
collapsed lookup table) to the state register. Its label is ``current->next``; ``*`` stands for
any current state and ``table`` for the entries of a lookup table. A register is therefore a
state register if and only if it has an incoming ``fsm_trans`` edge.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import networkx as nx

if TYPE_CHECKING:
    from argus.graph.digraph import GEdge, GNode

__all__ = [
    "PARAMETER_TYPES",
    "Constant",
    "RegisterInfo",
    "analyse_registers",
    "parse_constant",
    "transition_edges",
]

#: Term types of signals whose value is fixed at elaboration.
PARAMETER_TYPES = frozenset({"Parameter", "Localparam", "Supply", "Genvar"})

_SIZED = re.compile(r"^(\d+)?'[sS]?([bBoOdDhH])([0-9a-fA-FxXzZ?]+)$")
_BITS_PER_DIGIT = {"b": 1, "o": 3, "h": 4}


@dataclass(frozen=True)
class Constant:
    """A Verilog number; bits outside ``care`` are ``x``, ``z`` or ``?``."""

    value: int
    care: int
    width: int | None

    @property
    def fully_known(self) -> bool:
        """Whether no bit is ``x``, ``z`` or ``?``."""
        return self.care == -1


def parse_constant(label: str) -> Constant | None:
    """Parse the label of a ``const`` node; ``None`` for strings and real numbers."""
    text = label.strip().replace("_", "").replace(" ", "")
    if re.fullmatch(r"-?\d+", text):
        return Constant(int(text), -1, None)
    match = _SIZED.match(text)
    if match is None:
        return None
    size, base, digits = match.group(1), match.group(2).lower(), match.group(3).lower()
    width = int(size) if size else None
    if base == "d":
        if not digits.isdigit():
            return Constant(0, 0, width)
        value, care = int(digits), -1
    else:
        bits = _BITS_PER_DIGIT[base]
        value = unknown = 0
        for digit in digits:
            is_unknown = digit in "xz?"
            value = value << bits | (0 if is_unknown else int(digit, 16))
            unknown = unknown << bits | ((1 << bits) - 1 if is_unknown else 0)
        if digits[0] in "xz?" and width is not None:  # the leading x or z is extended
            unknown |= (1 << width) - (1 << min(width, bits * len(digits)))
        care = ~unknown if unknown else -1
    return Constant(value if width is None else value & (1 << width) - 1, care, width)


@dataclass
class RegisterInfo:
    """What the next-value tree of a register shows.

    Attributes:
        is_fsm_state: the register holds the state of a state machine.
        is_counter: the register can be incremented or decremented by a constant.
        transitions: ``(next-state node, "current->next")`` of a state register, sorted.
    """

    is_fsm_state: bool = False
    is_counter: bool = False
    transitions: tuple[tuple[str, str], ...] = field(default_factory=tuple)


class _Tree:
    """Leaves and conditions of one register's next value."""

    def __init__(self) -> None:
        self.leaves: list[tuple[str, str]] = []  # (node, current state on the path to it)
        self.conditions: set[str] = set()


class _Analyser:
    def __init__(self, nodes: Iterable[GNode], edges: Iterable[GEdge]) -> None:
        self.nodes = {n.id: n for n in nodes}
        self.inputs: dict[str, list[tuple[str, str]]] = defaultdict(list)  # combinational
        self.next_values: dict[str, list[str]] = defaultdict(list)  # clocked
        for edge in edges:
            if edge.kind == "register":
                self.next_values[edge.dst].append(edge.src)
            elif edge.kind in ("data", "cond"):
                self.inputs[edge.dst].append((edge.src, edge.label))
        # Every signal that holds state, with the roots of its next-value trees.
        self.roots: dict[str, list[str]] = dict(self.next_values)
        self._constant: dict[str, bool] = {}
        for signal in self._self_dependent():
            self.roots[signal] = [source for source, _ in self.inputs[signal]]

    def _self_dependent(self) -> list[str]:
        """Signals on a combinational loop."""
        graph = nx.DiGraph((s, target) for target, i in self.inputs.items() for s, _ in i)
        return [
            node
            for component in nx.strongly_connected_components(graph)
            for node in component
            if self.nodes[node].type == "signal"
            and node not in self.next_values
            and (len(component) > 1 or graph.has_edge(node, node))
        ]

    def is_constant(self, node: str) -> bool:
        """Whether a node is built from constants and parameters only."""
        known = self._constant.get(node)
        if known is None:
            item = self.nodes[node]
            if item.type == "const":
                known = True
            elif item.type == "signal":
                known = bool(item.termtype) and PARAMETER_TYPES.issuperset(item.termtype)
            elif item.type in ("operator", "concat"):
                sources = self.inputs.get(node, ())
                known = bool(sources) and all(self.is_constant(s) for s, _ in sources)
            else:
                known = False
            self._constant[node] = known
        return known

    def constant_text(self, node: str) -> str:
        """Canonical text of a constant: equal for ``2'd1`` and ``1``."""
        item = self.nodes[node]
        if item.type == "const":
            constant = parse_constant(item.label)
            return item.label if constant is None else str(constant.value)
        if item.type == "signal":
            return item.label
        operands = (self.constant_text(s) for s, _ in self.inputs[node])
        return f"{item.label}({','.join(operands)})"

    def tree(self, register: str) -> _Tree:
        out = _Tree()
        followed: set[str] = set()
        stack = [(source, "*") for source in self.roots[register]]
        while stack:
            node, state = stack.pop()
            kind = self.nodes[node].type
            if kind in ("branch", "lut"):
                when_true = state
                for source, label in self.inputs[node]:
                    if label in ("COND", "SEL"):
                        out.conditions.add(source)
                        when_true = self._compared_state(source, register) or state
                for source, label in self.inputs[node]:
                    if label == "TRUE":
                        stack.append((source, when_true))
                    elif label in ("FALSE", "DEFAULT"):
                        stack.append((source, state))
                if kind == "lut":
                    out.leaves.append((node, state))
            elif self._is_wire(node, register):
                if node not in followed:
                    followed.add(node)
                    stack.extend((source, state) for source, _ in self.inputs[node])
            else:
                out.leaves.append((node, state))
        return out

    def _is_wire(self, node: str, register: str) -> bool:
        """A signal other than ``register`` that is driven by combinational logic."""
        return (
            node != register
            and self.nodes[node].type == "signal"
            and node not in self.next_values
            and bool(self.inputs.get(node))
            and not self.is_constant(node)
        )

    def _compared_state(self, condition: str, register: str) -> str | None:
        """``S`` if the condition is ``register == S``."""
        if self.nodes[condition].label not in ("Eq", "Eql"):
            return None
        sources = [s for s, _ in self.inputs[condition]]
        if register not in sources:
            return None
        return next((self.constant_text(s) for s in sources if self.is_constant(s)), None)

    def reads(self, conditions: set[str], register: str) -> bool:
        """Whether the combinational cone of a condition contains the register."""
        seen = set(conditions)
        stack = list(conditions)
        while stack:
            node = stack.pop()
            if node == register:
                return True
            for source, _ in self.inputs.get(node, ()):
                if source not in seen:
                    seen.add(source)
                    stack.append(source)
        return False

    def steps(self, leaf: str, register: str) -> bool:
        """Whether a leaf is ``register + constant`` or ``register - constant``."""
        label = self.nodes[leaf].label
        if self.nodes[leaf].type != "operator" or label not in ("Plus", "Minus"):
            return False
        operands = dict((position, source) for source, position in self.inputs[leaf])
        left, right = operands.get("0"), operands.get("1")
        if left is None or right is None:
            return False
        if left == register:
            return self.is_constant(right)
        return label == "Plus" and right == register and self.is_constant(left)

    def analyse(self, register: str) -> RegisterInfo:
        tree = self.tree(register)
        info = RegisterInfo(is_counter=any(self.steps(leaf, register) for leaf, _ in tree.leaves))
        moving = [(leaf, state) for leaf, state in tree.leaves if leaf != register]
        constant = [
            (leaf, state, "table" if self.nodes[leaf].type == "lut" else self.constant_text(leaf))
            for leaf, state in moving
            if self.nodes[leaf].type == "lut" or self.is_constant(leaf)
        ]
        targets = {text for _, _, text in constant}
        if (len(targets) >= 2 or "table" in targets) and 2 * len(constant) > len(moving):
            info.is_fsm_state = self.reads(tree.conditions, register)
        if info.is_fsm_state:
            info.transitions = tuple(
                sorted({(leaf, f"{state}->{text}") for leaf, state, text in constant})
            )
        return info


def analyse_registers(nodes: Iterable[GNode], edges: Iterable[GEdge]) -> dict[str, RegisterInfo]:
    """Classify every signal of a digraph 2.0 that holds state.

    Args:
        nodes: graph nodes.
        edges: graph edges; only the ``data``, ``cond`` and ``register`` kinds are used.

    Returns:
        Signal id to its :class:`RegisterInfo`, for all clocked registers and all signals that
        depend on themselves through combinational logic.
    """
    analyser = _Analyser(nodes, edges)
    return {register: analyser.analyse(register) for register in sorted(analyser.roots)}


def transition_edges(registers: dict[str, RegisterInfo]) -> list[tuple[str, str, str]]:
    """``(next-state node, state register, label)`` of every transition, sorted."""
    return sorted(
        (source, register, label)
        for register, info in registers.items()
        for source, label in info.transitions
    )
