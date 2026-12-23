"""Canonical Verilog layout, applied to clean and infected designs alike.

The layout depends only on the token stream: comments, macros and the author's spacing are
gone, there is one statement per line, and literals and parentheses have one notation
(:mod:`argus.datagen.notation`). Two versions of a design therefore differ only where their logic
differs, and nobody can tell inserted code by its style.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from argus.datagen.notation import canonical_literal, redundant_parentheses
from argus.frontend.normalize import (
    KEYWORDS,
    Token,
    blank_attributes,
    blank_comments,
    expand_macros,
    fix_sized_literals,
    tokenize,
)

__all__ = [
    "DECLARATION_WORDS",
    "FormatError",
    "Item",
    "Layout",
    "format_snippet",
    "format_verilog",
    "join_operators",
    "source_tokens",
]

INDENT = "  "
DECLARATION_WORDS = frozenset(
    """input output inout wire reg integer genvar parameter localparam real realtime time tri
    tri0 tri1 wand wor supply0 supply1 event""".split()
)
_OPERATORS = sorted(
    """<<< >>> === !== << >> <= >= == != && || ** ~& ~| ~^ ^~ +: -: ->""".split(),
    key=len,
    reverse=True,
)
_BINARY = frozenset(
    """<<< >>> === !== << >> <= >= == != && || ** ~^ ^~ + - * / % & | ^ < > = ? :""".split()
)
_UNARY = frozenset("+ - & | ^ ~ ! ~& ~| ~^ ^~".split())
_BLOCK_ENDS = {
    "generate": "endgenerate",
    "specify": "endspecify",
}


class FormatError(ValueError):
    """The text is not Verilog this formatter understands (unbalanced or cut off)."""


@dataclass(frozen=True)
class Item:
    """A top-level statement or module item and the lines it occupies (0-based, end exclusive)."""

    kind: str  # first token: "assign", "always", "reg", an identifier for an instance, ...
    start: int
    end: int

    @property
    def is_declaration(self) -> bool:
        """Whether the item declares nets, variables, parameters or ports."""
        return self.kind in DECLARATION_WORDS


@dataclass(frozen=True)
class Layout:
    """Formatted text with the items of every module.

    Attributes:
        lines: the formatted lines.
        modules: module name to its items, header and ``endmodule`` excluded.
    """

    lines: tuple[str, ...]
    modules: dict[str, tuple[Item, ...]]

    @property
    def text(self) -> str:
        """The formatted source, with a final newline."""
        return "\n".join(self.lines) + "\n"


def join_operators(text: str, tokens: Sequence[Token]) -> list[Token]:
    """``tokens`` of ``text`` with every operator of several characters as one token."""
    out: list[Token] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.kind == "punct":
            operator = next((op for op in _OPERATORS if text.startswith(op, tok.start)), None)
            if operator is not None:
                out.append(Token("punct", operator, tok.start, tok.start + len(operator)))
                i += len(operator)
                continue
        out.append(tok)
        i += 1
    return out


def source_tokens(text: str) -> list[Token]:
    """Tokens of ``text`` after comments, macros and attributes are resolved.

    Operators of several characters are one token, numbers are lower case without blanks.

    Raises:
        FormatError: a macro is undefined, or the text has an escaped identifier.
    """
    text = blank_comments(text.replace("\r\n", "\n").replace("\r", "\n"))
    text = fix_sized_literals(blank_attributes(expand_macros(text)))
    if "`" in text:
        raise FormatError("undefined macro")
    tokens: list[Token] = []
    for tok in join_operators(text, tokenize(text)):
        if tok.kind == "ident" and tok.text.startswith("\\"):
            raise FormatError("escaped identifier")
        if tok.kind == "number":
            tok = Token(tok.kind, re.sub(r"\s", "", tok.text).lower(), tok.start, tok.end)
        tokens.append(tok)
    return tokens


def _in_one_notation(tokens: Sequence[Token]) -> list[Token]:
    """The tokens with canonical literals and without redundant parentheses."""
    drop = {i for pair in redundant_parentheses([t.text for t in tokens]) for i in pair}
    return [
        Token(t.kind, canonical_literal(t.text), t.start, t.end) if t.kind == "number" else t
        for i, t in enumerate(tokens)
        if i not in drop
    ]


def _is_operand_end(tok: Token) -> bool:
    if tok.kind in ("number", "string", "system"):
        return True
    if tok.kind == "ident":
        return tok.text not in KEYWORDS
    return tok.text in (")", "]", "}")


def join_tokens(tokens: Sequence[Token]) -> str:
    """One line of canonical text for a token run."""
    out: list[str] = []
    brackets = 0
    glue = True  # no blank before the next token
    prev: Token | None = None
    for tok in tokens:
        t = tok.text
        after_operand = prev is not None and _is_operand_end(prev)
        unary = t in _UNARY and not after_operand
        binary = t in _BINARY and not unary
        in_range = brackets > 0 and (binary or t in ("+:", "-:"))
        ends_label = t == ":" and not brackets and "?" not in out
        opens_call = t in ("(", "[", "{") and after_operand
        closes = t in (")", "]", "}", ",", ";")
        if not (glue or in_range or ends_label or opens_call or closes):
            out.append(" ")
        out.append(t)
        brackets += (t == "[") - (t == "]")
        glue = (
            t in ("(", "[", "{", ".", "@", "#")
            or unary
            or (brackets > 0 and (binary or t in ("+:", "-:")))
        )
        prev = tok
    return "".join(out)


class _Printer:
    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.i = 0
        self.lines: list[str] = []
        self.modules: dict[str, tuple[Item, ...]] = {}

    # -- token access
    def peek(self, ahead: int = 0) -> str:
        j = self.i + ahead
        return self.tokens[j].text if j < len(self.tokens) else ""

    def group(self) -> list[Token]:
        """Consume a balanced bracket group that starts at the current token."""
        depth = 0
        start = self.i
        while self.i < len(self.tokens):
            t = self.tokens[self.i].text
            self.i += 1
            if t in ("(", "[", "{"):
                depth += 1
            elif t in (")", "]", "}"):
                depth -= 1
                if depth == 0:
                    return self.tokens[start : self.i]
        raise FormatError("unbalanced brackets")

    def until(self, stop: str) -> list[Token]:
        """Consume tokens up to and including ``stop`` outside brackets."""
        out: list[Token] = []
        while self.i < len(self.tokens):
            t = self.peek()
            if t in ("(", "[", "{"):
                out.extend(self.group())
                continue
            out.append(self.tokens[self.i])
            self.i += 1
            if t == stop:
                return out
            if len(out) > 1 and t in ("endmodule", "end", "endcase", "begin", "module"):
                raise FormatError(f"unexpected {t!r} in a statement")
        raise FormatError(f"missing {stop!r}")

    def emit(self, depth: int, tokens: Sequence[Token]) -> None:
        self.lines.append(INDENT * depth + join_tokens(tokens))

    def emit_list(self, depth: int, tokens: list[Token]) -> None:
        """Emit ``head ( a, b ) tail`` with one list entry per line."""
        level = 0
        line: list[Token] = []
        inner = False
        for tok in tokens:
            closes = tok.text in (")", "]", "}")
            level -= closes
            if closes and level == 0 and tok.text == ")":
                if line:
                    self.emit(depth + inner, line)
                line, inner = [], False
            line.append(tok)
            opens = tok.text in ("(", "[", "{")
            level += opens
            if (opens and tok.text == "(" and level == 1) or (tok.text == "," and level == 1):
                self.emit(depth + inner, line)
                line, inner = [], True
        if line:
            self.emit(depth, line)

    # -- grammar
    def source(self) -> None:
        while self.i < len(self.tokens):
            if self.peek() not in ("module", "macromodule"):
                raise FormatError(f"unexpected {self.peek()!r} outside a module")
            name = self.peek(1)
            self.emit_list(0, self.until(";"))
            items = []
            while self.peek() != "endmodule":
                if self.i >= len(self.tokens):
                    raise FormatError("missing endmodule")
                items.append(self.item(1))
            self.emit(0, [self.tokens[self.i]])
            self.i += 1
            self.modules[name] = tuple(items)

    def item(self, depth: int) -> Item:
        start, kind = len(self.lines), self.peek()
        self.statement(depth, [])
        return Item(kind, start, len(self.lines))

    def statement(self, depth: int, lead: list[Token]) -> None:
        """Emit one statement; ``lead`` (``else``, a case label) shares its first line."""
        t = self.peek()
        tok = self.tokens[self.i] if self.i < len(self.tokens) else None
        if tok is None:
            raise FormatError("statement expected")
        if t == "begin":
            self.block(depth, lead)
        elif t in ("if", "for", "while", "repeat", "wait"):
            self.i += 1
            self.emit(depth, [*lead, tok, *self.group()])
            self.body(depth)
            if t == "if" and self.peek() == "else":
                other = self.tokens[self.i]
                self.i += 1
                if self.peek() in ("if", "begin"):
                    self.statement(depth, [other])
                else:
                    self.emit(depth, [other])
                    self.statement(depth + 1, [])
        elif t in ("always", "initial", "forever"):
            self.i += 1
            head = [*lead, tok]
            if self.peek() == "@":
                head.append(self.tokens[self.i])
                self.i += 1
                if self.peek() == "(":
                    head.extend(self.group())
                else:
                    head.append(self.tokens[self.i])
                    self.i += 1
            self.emit(depth, head)
            self.body(depth)
        elif t in ("case", "casex", "casez"):
            self.case(depth, lead)
        elif t in ("function", "task"):
            self.emit(depth, [*lead, *self.until(";")])
            self.nested(depth, "end" + t)
        elif t in _BLOCK_ENDS:
            self.i += 1
            self.emit(depth, [*lead, tok])
            self.nested(depth, _BLOCK_ENDS[t])
        else:
            tokens = [*lead, *self.until(";")]
            is_instance = tok.kind == "ident" and t not in KEYWORDS and self._instance(tokens, lead)
            if is_instance:
                self.emit_list(depth, tokens)
            else:
                self.emit(depth, tokens)

    @staticmethod
    def _instance(tokens: list[Token], lead: list[Token]) -> bool:
        k = len(lead) + 1
        return not lead and (
            tokens[k].text == "#" or (tokens[k].kind == "ident" and tokens[k].text not in KEYWORDS)
        )

    def body(self, depth: int) -> None:
        if self.peek() == "begin":
            self.lines[-1] += " begin"
            self.block(depth, None)
        else:
            self.statement(depth + 1, [])

    def block(self, depth: int, lead: list[Token] | None) -> None:
        tok = self.tokens[self.i]
        self.i += 1
        label: list[Token] = []
        if self.peek() == ":":
            label = self.tokens[self.i : self.i + 2]
            self.i += 2
        if lead is None:
            self.lines[-1] += join_tokens(label)
        else:
            self.emit(depth, [*lead, tok, *label])
        self.nested(depth, "end")

    def nested(self, depth: int, stop: str) -> None:
        while self.peek() != stop:
            if self.i >= len(self.tokens) or self.peek() == "endmodule":
                raise FormatError(f"missing {stop!r}")
            self.statement(depth + 1, [])
        self.emit(depth, [self.tokens[self.i]])
        self.i += 1

    def case(self, depth: int, lead: list[Token]) -> None:
        tok = self.tokens[self.i]
        self.i += 1
        self.emit(depth, [*lead, tok, *self.group()])
        while self.peek() != "endcase":
            label: list[Token] = []
            if self.peek() == "default" and self.peek(1) != ":":
                label = [self.tokens[self.i]]
                self.i += 1
            else:
                label = self.until(":")
            self.statement(depth + 1, label)
        self.emit(depth, [self.tokens[self.i]])
        self.i += 1


def format_verilog(text: str, *, notation: bool = True) -> Layout:
    """Format whole modules.

    Args:
        text: source of one or more modules.
        notation: whether to bring literals and parentheses into one notation. Without it the
            token stream stays as it is; the lines are the same ones in both cases.

    Raises:
        FormatError: the text cannot be formatted.
    """
    tokens = source_tokens(text)
    printer = _Printer(_in_one_notation(tokens) if notation else tokens)
    printer.source()
    return Layout(tuple(printer.lines), printer.modules)


def format_snippet(text: str, depth: int = 0) -> tuple[list[str], list[Item]]:
    """Format a run of module items or statements; the token stream stays as it is.

    Returns:
        The lines and one :class:`Item` per top-level statement.

    Raises:
        FormatError: the text cannot be formatted.
    """
    printer = _Printer(source_tokens(text))
    items = []
    while printer.i < len(printer.tokens):
        if printer.peek() == ";":  # an empty statement
            printer.i += 1
            continue
        items.append(printer.item(depth))
    return printer.lines, items
