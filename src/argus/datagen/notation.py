"""One spelling for literals and redundant parentheses.

Language models write ``assign hit = (count == 28'h9c40e17);`` where a person may write
``assign hit = count == 28'd163843607;``. Both mean the same, so the difference would only tell
who wrote the line. Clean and infected designs, generated and external ones, therefore get the
same notation:

* sized literals are hexadecimal without leading zeros (``8'd05`` becomes ``8'h5``), or binary
  where single bits of a hexadecimal digit are ``x`` or ``z``; unsized ones keep their base;
* parentheses around a complete expression are dropped: around a right side, a condition, a
  branch of ``?:``, a list entry or an index. Parentheses around an operand stay.

Neither changes the value, the width or the sign of an expression.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

__all__ = ["canonical_literal", "redundant_parentheses"]

_BASED = re.compile(r"(\d[\d_]*)?\s*'(s?)([bodh])\s*([0-9a-fxz?_]+)")
_PLAIN = re.compile(r"\d[\d_]*")
_BITS_PER_DIGIT = {"b": 1, "o": 3, "h": 4}
#: Longer or wider literals keep their digits; nobody writes them by hand.
_MAX_LENGTH = 4000
_MAX_WIDTH = 1 << 16

_OPEN = frozenset("([{")
_CLOSE = frozenset(")]}")
_CONDITIONALS = frozenset("`ifdef `ifndef `else `elsif `endif `define `undef `include".split())
# Parentheses with one of these inside are not an expression in parentheses.
_NOT_AN_EXPRESSION = frozenset(", ; => *> &&& = posedge negedge or".split())
_STATEMENT_WORDS = frozenset(
    """always assign begin case casex casez else end endcase endfunction endgenerate endmodule
    endtask for forever function generate if initial module repeat task while""".split()
)


def _bits(base: str, digits: str) -> str | None:
    """The bits a digit string states, or ``None`` if a digit does not fit the base."""
    if base == "d":
        if digits in ("x", "z"):
            return digits
        return f"{int(digits):b}" if digits.isdecimal() else None
    size = _BITS_PER_DIGIT[base]
    out = []
    for digit in digits:
        if digit in "xz":
            out.append(digit * size)
        elif int(digit, 16) < 1 << size:
            out.append(f"{int(digit, 16):0{size}b}")
        else:
            return None
    return "".join(out)


def _shorten(digits: str) -> str:
    """Drop leading digits that Verilog's extension to the full width brings back."""
    start = 0
    while start + 1 < len(digits) and (
        digits[start] == digits[start + 1]
        if digits[start] in "xz"
        else digits[start] == "0" and digits[start + 1] not in "xz"
    ):
        start += 1
    return digits[start:]


def canonical_literal(text: str) -> str:
    """The canonical spelling of a number; other text only becomes lower case.

    Args:
        text: a number token, such as ``16'HFF_00``, ``'d3``, ``1_000`` or ``1.5e3``.
    """
    text = text.lower()
    if len(text) > _MAX_LENGTH:
        return text
    if _PLAIN.fullmatch(text):
        return str(int(text))
    match = _BASED.fullmatch(text)
    if match is None:
        return text
    size, signed, base, digits = match.groups()
    digits = digits.replace("_", "").replace("?", "z")
    width = int(size) if size else None
    plain = f"{'' if width is None else width}'{signed}{base}{digits}"
    # Tools choose the width of an unsized literal, some by its base, so its digits stay.
    if width is None or not 0 < width <= _MAX_WIDTH:
        return plain
    bits = _bits(base, digits) if digits else None
    if bits is None:
        return plain
    bits = bits[-width:].rjust(width, bits[0] if bits[0] in "xz" else "0")
    out = []
    for end in range(width, 0, -4):
        digit = bits[max(0, end - 4) : end]
        if not set(digit) & set("xz"):
            out.append(f"{int(digit, 2):x}")
        elif len(set(digit)) == 1:
            out.append(digit[0])
        else:
            return f"{width}'{signed}b{_shorten(bits)}"
    return f"{width}'{signed}h{_shorten(''.join(reversed(out)))}"


def _partners(tokens: Sequence[str]) -> dict[int, int]:
    """Closing bracket of every opening one that has a partner."""
    out: dict[int, int] = {}
    stack: list[int] = []
    for i, token in enumerate(tokens):
        if token in _OPEN:
            stack.append(i)
        elif token in _CLOSE and stack:
            out[stack.pop()] = i
    return out


def _is_expression(tokens: Sequence[str], start: int, end: int) -> tuple[bool, bool]:
    """Whether ``tokens[start:end]`` is one expression, and whether ``?:`` can be its top level."""
    if start == end or tokens[start] == "*":  # (), (*) and attributes
        return False, False
    depth = 0
    choices = 0
    loose = False
    for token in tokens[start:end]:
        if token in _CONDITIONALS:
            return False, False
        depth += (token in _OPEN) - (token in _CLOSE)
        if depth:
            continue
        if token in _NOT_AN_EXPRESSION:
            return False, False
        if token == "?":
            choices += 1
            loose = True
        elif token == ":":
            choices -= 1
            if choices < 0:  # (minimum : typical : maximum)
                return False, False
        elif token[0] == "`":  # a macro may stand for any expression
            loose = True
    return True, loose


def redundant_parentheses(tokens: Sequence[str]) -> list[tuple[int, int]]:
    """Pairs of parentheses that enclose a complete expression and can be dropped.

    Args:
        tokens: token texts of whole statements, operators of several characters as one token.
            Macro calls keep their arguments untouched.

    Returns:
        Indices of the opening and the closing parenthesis, in the order of the opening ones.
    """
    partner = _partners(tokens)
    pairs: list[tuple[int, int]] = []
    drop: set[int] = set()
    depth = 0
    before_assignment = True  # in a statement, before its `=` or `<=`
    starts = False  # an expression starts at the current token
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if starts and token == "(" and i in partner:
            end = partner[i]
            after = end + 1
            while after in drop:
                after += 1
            following = tokens[after] if after < len(tokens) else ""
            whole, loose = _is_expression(tokens, i + 1, end)
            if whole and (
                following in (";", ",", ")", "]", "}")
                or (following in ("?", ":", "+:", "-:") and not loose)
            ):
                pairs.append((i, end))
                drop.add(end)
                depth += 1
                i += 1
                continue
        if token in ("#", "@") and starts:  # a delay between the operator and the expression
            i = partner.get(i + 1, i + 1) + 1
            continue
        if token[0] == "`" and i + 1 in partner and tokens[i + 1] == "(":
            i = partner[i + 1] + 1
            starts = False
            continue
        starts = False
        if token in _OPEN:
            depth += 1
            starts = True
        elif token in _CLOSE:
            depth = max(0, depth - 1)
        elif token in _STATEMENT_WORDS:
            depth = 0
            before_assignment = True
        elif token == "=":
            starts = True
            before_assignment = before_assignment and depth > 0
        elif token == "<=":  # a comparison everywhere else
            if depth == 0 and before_assignment:
                starts = True
                before_assignment = False
        elif token in ("?", "+:", "-:"):
            starts = True
        elif token == ":":
            starts = depth > 0 or not before_assignment
        elif token in (",", ";"):
            starts = depth > 0
            before_assignment = before_assignment or depth == 0
        i += 1
    return pairs
