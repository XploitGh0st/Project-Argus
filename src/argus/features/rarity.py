"""Rarity v2: how improbable is it that a condition is true?

Triggers of hardware Trojans are conditions that random inputs almost never satisfy. For every
condition and one-bit logic node, :class:`Probabilities` computes P(true) under the model that
all registers and primary inputs are independent, uniformly random bits. The feature is
``-log2(P) / 64``, clipped to [0, 1]: an equality with a w-bit constant gives ``w / 64``.

How P is computed:

* **Exactly without enumeration** when the operands of an operator depend on different bits.
  ``data == 32'hDEADBEEF`` is exact this way for any width.
* **Exactly by enumeration** when operands share bits (``cnt > 3 && cnt[0]``) and the logic cone
  has at most 20 input bits: all assignments of these bits are evaluated with NumPy.
* **Approximately** otherwise: bit probabilities are propagated through the operators as if the
  operands were independent.

Expressions that occur several times are evaluated once. A cone ends at registers, primary
inputs, memory reads, collapsed lookup tables, signals with several drivers and combinational
loops; all of them count as random inputs. Values of parameters are not part of the graph: an
equality with one is taken as an equality with an unknown constant. Arithmetic is unsigned.

A condition that depends on nothing but constants has rarity 0, as it is not an event. A
condition that depends on inputs but is never true (P = 0, dead logic) has rarity 1; the column
``rarity2_constant`` marks it.

One limit comes from the graph: pyverilog pulls ``?:`` out of the operator around it, which
loses the width that the wider arm gives the narrower one. Overflow in such an expression can
make P wrong although it is reported as exact.

Columns of :func:`rarity_matrix`:

=======================  =======================================================================
``rarity2_true``         rarity of the node being true (conditions and one-bit logic, else 0)
``rarity2_false``        rarity of the node being false
``rarity2_exact``        P is exact
``rarity2_constant``     the node depends on inputs, but P is exactly 0 or 1
``rarity2_path``         rarity of all decisions between an expression and the assigned signal
``rarity2_update``       signals: the largest ``rarity2_path`` in the trees that drive them
=======================  =======================================================================
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from argus.features.structural import COMPARISONS, EQUALITIES, LOGICAL, GraphIndex
from argus.graph.fsm_structural import parse_constant

__all__ = ["MAX_CONE_BITS", "RARITY_COLUMNS", "Probabilities", "rarity", "rarity_matrix"]

FloatArray = npt.NDArray[np.float32]
Vector = npt.NDArray[np.float64]
Table = npt.NDArray[np.uint64]

#: Largest logic cone, in input bits, that is enumerated.
MAX_CONE_BITS = 20
RARITY_COLUMNS = (
    "rarity2_true",
    "rarity2_false",
    "rarity2_exact",
    "rarity2_constant",
    "rarity2_path",
    "rarity2_update",
)

_SCALE = 64.0  # bits of rarity that map to 1.0
_TABLE_CACHE_BYTES = 128 * 2**20
_MAX_TABLE_WIDTH = 64  # expressions wider than a uint64 are not enumerated
_MAX_RIPPLE_WIDTH = 64  # sums wider than this are taken as uniform
_BOOLEAN = COMPARISONS | LOGICAL
_BITWISE = frozenset({"And", "Or", "Xor", "Xnor", "Unot"})
_TABLE_ARITHMETIC = frozenset(
    {"Plus", "Minus", "Times", "Divide", "Mod", "Uplus", "Uminus", "Sll", "Srl", "Sla", "Sra"}
)
_ONE = np.uint64(1)


def rarity(probability: float) -> float:
    """``-log2(probability) / 64``, clipped to [0, 1]."""
    if probability <= 0.0:
        return 1.0
    return min(max(-math.log2(probability), 0.0) / _SCALE, 1.0)


# ------------------------------------------------------------------ bit probabilities
@dataclass(frozen=True)
class _Bits:
    """Distribution of an expression, least significant bit first.

    Attributes:
        one: P(bit = 1) of every bit.
        zero: P(bit = 0). Kept as well, because ``1 - one`` loses everything below 1e-16.
        cone: the input bits the expression depends on, as a bit mask.
        exact: the probabilities are exact and the bits are independent of each other.
        known: the expression can be evaluated for given input bits.
    """

    one: Vector
    zero: Vector
    cone: int
    exact: bool
    known: bool

    @property
    def uniform(self) -> bool:
        """All bits are independent fair coins."""
        return self.exact and bool(np.all(self.one == 0.5))

    def fit(self, width: int) -> _Bits:
        """Truncate or zero-extend to ``width`` bits."""
        have = len(self.one)
        if have == width:
            return self
        if have > width:
            return replace(self, one=self.one[:width], zero=self.zero[:width])
        pad = width - have
        return replace(
            self,
            one=np.concatenate((self.one, np.zeros(pad))),
            zero=np.concatenate((self.zero, np.ones(pad))),
        )


def _any(one: Vector, zero: Vector) -> tuple[float, float]:
    """P(some event happens) and P(none happens) for independent events."""
    none_before = np.concatenate(([1.0], np.cumprod(zero)))
    return float(np.sum(none_before[:-1] * one)), float(none_before[-1])


def _less(a: _Bits, b: _Bits) -> tuple[float, float]:
    """P(a < b) and P(a >= b) for operands of the same width."""
    equal = (a.one * b.one + a.zero * b.zero)[::-1]
    equal_above = np.concatenate(([1.0], np.cumprod(equal)))
    below = float(np.sum(equal_above[:-1] * (a.zero * b.one)[::-1]))
    above = float(np.sum(equal_above[:-1] * (a.one * b.zero)[::-1]))
    return below, above + float(equal_above[-1])


def _xor(a: _Bits, b: _Bits) -> tuple[Vector, Vector]:
    return a.one * b.zero + a.zero * b.one, a.one * b.one + a.zero * b.zero


def _add(a: _Bits, b: _Bits, subtract: bool) -> tuple[Vector, Vector]:
    """Ripple-carry sum, or ``a + ~b + 1``, with every carry taken as independent."""
    if len(a.one) > _MAX_RIPPLE_WIDTH:
        half = np.full(len(a.one), 0.5)
        return half, half
    carry = 1.0 if subtract else 0.0
    out = []
    for x, y in zip(a.one.tolist(), (b.zero if subtract else b.one).tolist(), strict=True):
        half_sum = x + y - 2 * x * y
        out.append(half_sum + carry - 2 * half_sum * carry)
        carry = x * y + half_sum * carry
    one = np.clip(np.array(out), 0.0, 1.0)
    return one, 1.0 - one


def _logic(label: str, operands: list[_Bits]) -> tuple[float, float]:
    """P(true) and P(false) of a logical operator or a reduction."""
    first = operands[0]
    if label in ("Land", "Lor"):
        (a1, a0), (b1, b0) = (_any(o.one, o.zero) for o in operands)
        return (a1 * b1, a0 + a1 * b0) if label == "Land" else (a1 + a0 * b1, a0 * b0)
    if label in ("Uor", "Unor", "Ulnot"):
        some, none = _any(first.one, first.zero)
        return (some, none) if label == "Uor" else (none, some)
    if label in ("Uand", "Unand"):
        some_zero, all_one = _any(first.zero, first.one)
        return (all_one, some_zero) if label == "Uand" else (some_zero, all_one)
    even_excess = float(np.prod(first.zero - first.one))
    odd, even = (1 - even_excess) / 2, (1 + even_excess) / 2
    return (odd, even) if label == "Uxor" else (even, odd)


# ------------------------------------------------------------------ truth tables
def _mask(width: int) -> np.uint64:
    return np.uint64((1 << width) - 1)


def _parity(values: Table) -> Table:
    for shift in (32, 16, 8, 4, 2, 1):
        values = values ^ (values >> np.uint64(shift))
    return values & _ONE


def _divide(a: Table, b: Table, modulo: bool) -> Table:
    divisor = np.where(b == 0, _ONE, b)  # division by zero is x in Verilog; 0 here
    return np.where(b == 0, np.uint64(0), a % divisor if modulo else a // divisor)


def _shift(a: Table, b: Table, left: bool) -> Table:
    amount = np.minimum(b, np.uint64(63))
    return np.where(b > 63, np.uint64(0), a << amount if left else a >> amount)


_BINARY: dict[str, Callable[[Table, Table], Table]] = {
    "Plus": np.add,
    "Minus": np.subtract,
    "Times": np.multiply,
    "Divide": lambda a, b: _divide(a, b, modulo=False),
    "Mod": lambda a, b: _divide(a, b, modulo=True),
    "And": np.bitwise_and,
    "Or": np.bitwise_or,
    "Xor": np.bitwise_xor,
    "Xnor": lambda a, b: ~(a ^ b),
    "Sll": lambda a, b: _shift(a, b, left=True),
    "Sla": lambda a, b: _shift(a, b, left=True),
    "Srl": lambda a, b: _shift(a, b, left=False),
    "Sra": lambda a, b: _shift(a, b, left=False),
    "LessThan": np.less,
    "GreaterThan": np.greater,
    "LessEq": np.less_equal,
    "GreaterEq": np.greater_equal,
    "Land": lambda a, b: (a != 0) & (b != 0),
    "Lor": lambda a, b: (a != 0) | (b != 0),
}
_UNARY: dict[str, Callable[[Table, int], Table]] = {
    "Uplus": lambda a, _: a,
    "Uminus": lambda a, _: ~a + _ONE,
    "Unot": lambda a, _: ~a,
    "Ulnot": lambda a, _: a == 0,
    "Uor": lambda a, _: a != 0,
    "Unor": lambda a, _: a == 0,
    "Uand": lambda a, width: a == _mask(width),
    "Unand": lambda a, width: a != _mask(width),
    "Uxor": lambda a, _: _parity(a),
    "Uxnor": lambda a, _: _parity(a) ^ _ONE,
}


def _fixed_value(one: Vector) -> int:
    """The number whose bits are certain."""
    return sum(1 << i for i, p in enumerate(one.tolist()) if p == 1.0)


def _cone_bits(cone: int) -> list[int]:
    """Members of a cone, largest first."""
    out = []
    while cone:
        top = cone.bit_length() - 1
        out.append(top)
        cone ^= 1 << top
    return out


class Probabilities:
    """P(true) of the conditions and one-bit logic nodes of a graph.

    Args:
        index: the graph.
        max_cone_bits: enumerate cones of at most this many input bits.
    """

    def __init__(self, index: GraphIndex, max_cone_bits: int = MAX_CONE_BITS) -> None:
        self._index = index
        self._nodes = index.graph.nodes
        self._numbers = index.value_numbers
        self._widths = index.widths
        self._contexts = index.context_widths
        self._limit = max_cone_bits
        self._driver = self._single_drivers()
        self._bit_count = 0
        self._bits: dict[int, _Bits] = {}  # by value number, which is a node number
        self._tables: OrderedDict[int, Table] = OrderedDict()
        self._table_bytes = 0
        self._found: dict[int, tuple[float, float, bool]] = {}

    def __call__(self, node: int) -> tuple[float, float, bool]:
        """P(node is true), P(node is false) and whether they are exact.

        A node of several bits is true if any bit is 1. For a one-bit node that is evaluated in
        a wider context (``~a`` assigned to a part of a register), only bit 0 counts.
        """
        number = self._numbers[node]
        if number not in self._found:
            self._propagate(number)
            bits = self._bits[number]
            if self._nodes[number].width == 1:
                bits = replace(bits, one=bits.one[:1], zero=bits.zero[:1])
            if not bits.exact and self._enumerable(bits):
                true, false = self._count(number, len(bits.one))
                self._found[number] = (true, false, True)
            else:
                self._found[number] = (*_any(bits.one, bits.zero), bits.exact)
        return self._found[number]

    def is_event(self, node: int) -> bool:
        """Whether the node depends on an input bit at all."""
        self(node)
        return self._bits[self._numbers[node]].cone != 0

    # -- structure ------------------------------------------------------------------------
    def _single_drivers(self) -> dict[int, int]:
        """Signals whose value is one combinational expression, with that expression."""
        index = self._index
        sources, targets = index.pairs("data", "cond")
        matrix = sp.csr_matrix(
            (np.ones(len(sources), dtype=np.int8), (sources, targets)), (index.size, index.size)
        )
        _, component = connected_components(matrix, directed=True, connection="strong")
        on_loop = np.bincount(component)[component] > 1
        on_loop[sources[sources == targets]] = True
        return {
            node: operands[0][0]
            for node, operands in enumerate(index.inputs)
            if index.is_signal[node]
            and len(operands) == 1
            and node not in index.next_values
            and not on_loop[node]
        }

    def _operands(self, number: int) -> list[int]:
        """Value numbers of the operands; empty for inputs of the cone."""
        if self._index.is_signal[number]:
            return [self._numbers[self._driver[number]]] if number in self._driver else []
        if self._nodes[number].type in ("operator", "branch", "concat", "partselect", "delay"):
            return [self._numbers[s] for s, _ in self._index.inputs[number]]
        return []

    def _postorder(
        self, start: int, operands: Callable[[int], list[int]], done: Callable[[int], bool]
    ) -> Iterable[int]:
        """Unfinished nodes of the cone of ``start``, operands first."""
        stack = [start]
        while stack:
            number = stack[-1]
            if done(number):
                stack.pop()
                continue
            waiting = [o for o in operands(number) if not done(o)]
            if waiting:
                stack.extend(waiting)
            else:
                yield number
                stack.pop()

    # -- propagation ------------------------------------------------------------------------
    def _propagate(self, start: int) -> None:
        for number in self._postorder(start, self._operands, self._bits.__contains__):
            bits = self._combine(number)
            if len(bits.one) == 1 and not bits.exact and self._enumerable(bits):
                self._bits[number] = bits  # the table needs the cone
                true, false = self._count(number, 1)
                bits = replace(bits, one=np.array([true]), zero=np.array([false]), exact=True)
            self._bits[number] = bits

    def _enumerable(self, bits: _Bits) -> bool:
        return bits.known and bits.cone.bit_count() <= self._limit

    def _input(self, width: int) -> _Bits:
        half = np.full(width, 0.5)
        cone = ((1 << width) - 1) << self._bit_count
        self._bit_count += width
        return _Bits(half, half, cone, exact=True, known=width <= _MAX_TABLE_WIDTH)

    def _combine(self, number: int) -> _Bits:
        node, width = self._nodes[number], self._contexts[number]
        if self._index.is_parameter[number] and number not in self._driver:
            half = np.full(width, 0.5)
            return _Bits(half, half, 0, exact=False, known=False)
        if node.type == "const":
            return self._constant(number, width)
        operands = [self._bits[o] for o in self._operands(number)]
        if not operands:
            return self._input(width)
        if node.type in ("signal", "delay"):
            return operands[0].fit(width)

        cone = 0
        disjoint = known = True
        for operand in operands:
            disjoint = disjoint and operand.exact and not cone & operand.cone
            known = known and operand.known
            cone |= operand.cone
        known = known and width <= _MAX_TABLE_WIDTH
        if node.type == "partselect":
            return self._partselect(number, operands, cone, disjoint, known)
        if node.type == "concat":
            one = np.concatenate([o.one for o in reversed(operands)])
            zero = np.concatenate([o.zero for o in reversed(operands)])
            return _Bits(one, zero, cone, disjoint, known and len(one) <= _MAX_TABLE_WIDTH)
        if node.type == "branch":
            return self._mux(number, operands, cone, disjoint, known)
        return self._operator(number, operands, cone, disjoint, known)

    def _constant(self, number: int, width: int) -> _Bits:
        constant = parse_constant(self._nodes[number].label)
        value = 0 if constant is None else constant.value & (1 << width) - 1
        one = np.array([value >> i & 1 for i in range(width)], dtype=np.float64)
        return _Bits(one, 1.0 - one, 0, exact=True, known=width <= _MAX_TABLE_WIDTH)

    def _mux(
        self, number: int, operands: list[_Bits], cone: int, disjoint: bool, known: bool
    ) -> _Bits:
        width = self._contexts[number]
        labels = [label for _, label in self._index.inputs[number]]
        if labels != ["COND", "TRUE", "FALSE"]:  # a latch keeps its value in the missing case
            half = np.full(width, 0.5)
            return _Bits(half, half, cone, exact=False, known=False)
        true, false = _any(operands[0].one, operands[0].zero)
        a, b = operands[1].fit(width), operands[2].fit(width)
        return _Bits(
            true * a.one + false * b.one,
            true * a.zero + false * b.zero,
            cone,
            disjoint and (width == 1 or (a.uniform and b.uniform)),
            known,
        )

    def _constant_value(self, number: int) -> int | None:
        """Value of an index expression without inputs, ``None`` if it has some."""
        bits = self._bits[number]
        if bits.cone or not bits.known:
            return None
        if bits.exact:
            return _fixed_value(bits.one)
        return int(self._table(number)[0])

    def _partselect(
        self, number: int, operands: list[_Bits], cone: int, disjoint: bool, known: bool
    ) -> _Bits:
        variable, msb, lsb = self._operands(number)
        whole = operands[0]
        have = len(whole.one)
        high, low = self._constant_value(msb), self._constant_value(lsb)
        if high is None or low is None:
            if msb != lsb:
                half = np.full(self._widths[number], 0.5)
                return _Bits(half, half, cone, exact=False, known=False)
            chance = np.array([whole.one.mean()])  # one bit at a random position
            same = bool(np.all(whole.one == whole.one[0]))
            return _Bits(chance, 1.0 - chance, cone, disjoint and same, known)
        size = abs(high - low) + 1
        offset = min(high, low) % have  # the declared range may not start at 0
        if offset + size > have:
            # The declared range is not known here, so which bits these are is not known either.
            half = np.full(self._widths[number], 0.5)
            return _Bits(half, half, cone, exact=False, known=False)
        one, zero = whole.one[offset : offset + size], whole.zero[offset : offset + size]
        if not self._operands(variable) and whole.cone:
            # Part of an input: it depends on these bits only.
            first = (whole.cone & -whole.cone).bit_length() - 1
            part = ((1 << size) - 1) << (first + offset)
            return _Bits(one, zero, part, exact=True, known=size <= _MAX_TABLE_WIDTH)
        return _Bits(one, zero, whole.cone, whole.exact, whole.known)

    def _operator(
        self, number: int, operands: list[_Bits], cone: int, disjoint: bool, known: bool
    ) -> _Bits:
        label, width = self._nodes[number].label, self._contexts[number]
        if label in COMPARISONS and len(operands) == 2:
            true, false = self._compare(number, operands)
            return self._one_bit(true, false, width, cone, disjoint, known)
        if label in LOGICAL:
            true, false = _logic(label, operands)
            return self._one_bit(true, false, width, cone, disjoint, known)
        fitted = [o.fit(width) for o in operands]
        first, last = fitted[0], fitted[-1]
        if label in _BITWISE:
            if label == "Unot":
                one, zero = first.zero, first.one
            elif label == "And":
                one, zero = first.one * last.one, first.zero + first.one * last.zero
            elif label == "Or":
                one, zero = first.one + first.zero * last.one, first.zero * last.zero
            else:
                one, zero = _xor(first, last)
                if label == "Xnor":
                    one, zero = zero, one
            return _Bits(one, zero, cone, disjoint, known)
        known = known and label in _TABLE_ARITHMETIC
        if label in ("Plus", "Minus"):
            # Adding anything independent to a uniform number gives a uniform number.
            if disjoint and (first.uniform or last.uniform):
                half = np.full(width, 0.5)
                return _Bits(half, half, cone, exact=True, known=known)
            one, zero = _add(first, last, subtract=label == "Minus")
            return _Bits(one, zero, cone, exact=False, known=known)
        half = np.full(width, 0.5)
        return _Bits(half, half, cone, exact=False, known=known)

    @staticmethod
    def _one_bit(
        true: float, false: float, width: int, cone: int, exact: bool, known: bool
    ) -> _Bits:
        """A truth value, zero-extended to the context it is used in."""
        return _Bits(np.array([true]), np.array([false]), cone, exact, known).fit(width)

    def _compare(self, number: int, operands: list[_Bits]) -> tuple[float, float]:
        label = self._nodes[number].label
        sources = [s for s, _ in self._index.inputs[number]]
        width = max(len(o.one) for o in operands)
        for side, other in ((0, 1), (1, 0)):
            # An unknown parameter value is assumed to fit the operand it is compared with.
            if self._index.is_parameter[sources[side]] and not operands[side].known:
                operands[side] = operands[side].fit(
                    min(len(operands[side].one), self._widths[sources[other]])
                )
        a, b = (o.fit(width) for o in operands)
        if label in EQUALITIES:
            differ, equal = _xor(a, b)
            care = self._care(sources, width)
            if care is not None:
                differ, equal = np.where(care, differ, 0.0), np.where(care, equal, 1.0)
            some, none = _any(differ, equal)
            return (none, some) if label in ("Eq", "Eql") else (some, none)
        if label in ("LessThan", "GreaterEq"):
            less, not_less = _less(a, b)
            return (less, not_less) if label == "LessThan" else (not_less, less)
        greater, not_greater = _less(b, a)
        return (greater, not_greater) if label == "GreaterThan" else (not_greater, greater)

    def _care(self, sources: list[int], width: int) -> npt.NDArray[np.bool_] | None:
        """Bits that take part in a comparison with ``x``, ``z`` or ``?`` digits."""
        care = -1
        for source in sources:
            if self._nodes[source].type == "const":
                constant = parse_constant(self._nodes[source].label)
                care &= -1 if constant is None else constant.care
        if care == -1:
            return None
        return np.array([care >> i & 1 for i in range(width)], dtype=bool)

    # -- enumeration ------------------------------------------------------------------------
    def _count(self, number: int, width: int) -> tuple[float, float]:
        """P(true) and P(false) of the low ``width`` bits."""
        table = self._table(number) & _mask(min(width, _MAX_TABLE_WIDTH))
        true = int(np.count_nonzero(table))
        return true / table.size, (table.size - true) / table.size

    def _table(self, start: int) -> Table:
        """Value of an expression for every assignment of its cone.

        The entry at index ``i`` belongs to the assignment in which the cone's bits, largest
        first, spell ``i`` in binary.
        """
        needed: dict[int, Table] = {}

        def done(number: int) -> bool:
            if number in needed:
                return True
            if number not in self._tables:
                return False
            self._tables.move_to_end(number)
            needed[number] = self._tables[number]
            return True

        for number in self._postorder(start, self._table_operands, done):
            table = needed[number] = self._evaluate(number, needed)
            self._tables[number] = table
            self._table_bytes += table.nbytes
        while self._table_bytes > _TABLE_CACHE_BYTES:
            _, oldest = self._tables.popitem(last=False)
            self._table_bytes -= oldest.nbytes
        return needed[start]

    def _table_operands(self, number: int) -> list[int]:
        """Like :meth:`_operands`, but a fixed part of an input counts as an input."""
        operands = self._operands(number)
        if self._nodes[number].type == "partselect" and not self._operands(operands[0]):
            bits = self._bits[number]
            if bits.cone.bit_count() == len(bits.one):
                return []
        return operands

    def _evaluate(self, number: int, tables: dict[int, Table]) -> Table:
        node, width = self._nodes[number], self._contexts[number]
        bits = self._bits[number]
        members = _cone_bits(bits.cone)
        operands = self._table_operands(number)
        if node.type != "const" and not operands:
            return np.arange(1 << len(members), dtype=np.uint64)
        if node.type == "const":
            return np.array([_fixed_value(bits.one)], dtype=np.uint64)

        def spread(operand: int) -> Table:
            cone = self._bits[operand].cone
            return tables[operand].reshape([2 if cone >> m & 1 else 1 for m in members])

        values = [spread(o) for o in operands]
        if node.type in ("signal", "delay"):
            result = values[0]
        elif node.type == "branch":
            result = np.where(values[0] != 0, values[1], values[2])
        elif node.type == "partselect":
            shift = values[2]
            if self._constant_value(operands[2]) is not None:
                low = min(self._constant_value(o) or 0 for o in operands[1:])
                shift = np.array(low % len(self._bits[operands[0]].one), dtype=np.uint64)
            result = _shift(values[0], shift, left=False)
            width = len(bits.one)
        elif node.type == "concat":
            result = np.zeros((), dtype=np.uint64)
            for operand, value in zip(operands, values, strict=True):
                result = result << np.uint64(len(self._bits[operand].one)) | value
        else:
            result = self._apply(number, operands, values)
        result = np.asarray(result, dtype=np.uint64) & _mask(width)
        return np.broadcast_to(result, [2] * len(members)).reshape(-1)

    def _apply(self, number: int, operands: list[int], values: list[Table]) -> Table:
        label = self._nodes[number].label
        if len(values) == 1:
            return _UNARY[label](values[0], len(self._bits[operands[0]].one))
        if label in EQUALITIES:
            care = self._care([s for s, _ in self._index.inputs[number]], _MAX_TABLE_WIDTH)
            differ = values[0] ^ values[1]
            if care is not None:
                differ = differ & np.uint64(sum(1 << i for i, c in enumerate(care) if c))
            return differ == 0 if label in ("Eq", "Eql") else differ != 0
        return _BINARY[label](values[0], values[1])


# ------------------------------------------------------------------ features
def _boolean_nodes(index: GraphIndex) -> list[int]:
    """Conditions, truth-valued operators and driven or computed one-bit values."""
    conditions = set(index.pairs("cond")[0].tolist())
    out = []
    for i, node in enumerate(index.graph.nodes):
        if node.type == "const" or index.is_parameter[i]:
            continue
        one_bit = node.width == 1 and (
            (node.type == "operator" and node.label in _BITWISE)
            or (node.type == "signal" and bool(index.inputs[i]))
        )
        if i in conditions or one_bit or (node.type == "operator" and node.label in _BOOLEAN):
            out.append(i)
    return out


def rarity_matrix(index: GraphIndex, max_cone_bits: int = MAX_CONE_BITS) -> FloatArray:
    """The :data:`RARITY_COLUMNS` of every node, in the order of ``graph.nodes``."""
    probabilities = Probabilities(index, max_cone_bits)
    out = np.zeros((index.size, len(RARITY_COLUMNS)), dtype=np.float32)
    for node in _boolean_nodes(index):
        if probabilities.is_event(node):
            true, false, exact = probabilities(node)
            constant = exact and min(true, false) == 0.0
            out[node, :4] = rarity(true), rarity(false), exact, constant

    # Decisions on the way from an expression up to the assigned signal, and the rarest way
    # down from a branch. Clipping at every step is harmless: the terms are not negative.
    path = np.zeros(index.size)
    rarest = np.zeros(index.size)
    branches = [n for n in index.expression_order if index.graph.nodes[n].type == "branch"]
    steps: dict[int, list[tuple[int, float]]] = {}
    for branch in branches:
        by_label = {label: source for source, label in index.inputs[branch]}
        condition = by_label.get("COND")
        true, false = (0.0, 0.0) if condition is None else out[condition, :2].tolist()
        steps[branch] = [
            (by_label[label], step)
            for label, step in (("TRUE", true), ("FALSE", false))
            if label in by_label
        ]
        rarest[branch] = max(
            (step + (0.0 if index.is_signal[s] else rarest[s]) for s, step in steps[branch]),
            default=0.0,
        )
    for branch in reversed(branches):
        for source, step in steps[branch]:
            if not index.is_signal[source]:
                path[source] = max(path[source], path[branch] + step)
    for source, target in index.assignments():
        rarest[target] = max(rarest[target], rarest[source])
    out[:, 4] = np.minimum(path, 1.0)
    out[index.is_signal, 5] = np.minimum(rarest[index.is_signal], 1.0)
    return out
