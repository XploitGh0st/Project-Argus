"""Apply a model's edit to a clean design.

The model names a signal, declares what it needs, writes the logic, and replaces existing
assignment lines. Declarations go to random places among the module's declarations, logic to
random places among its logic, and nothing goes between port declarations, so that the position of
an inserted line says little about it.
"""

from __future__ import annotations

import random
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

from argus.datagen.format import (
    DECLARATION_WORDS,
    INDENT,
    FormatError,
    Item,
    Layout,
    format_snippet,
    format_verilog,
    source_tokens,
)
from argus.datagen.scrub import leak_words
from argus.frontend.normalize import KEYWORDS

__all__ = ["Assignment", "Edit", "EditError", "apply_edit", "assignment_lines", "parse_edit"]

_SECTION = re.compile(r"^\W*\[\s*(SIGNAL|DECLARE|LOGIC|LINE\s*\d+|END)\s*\]\W*?(.*)$", re.I)
_ASSIGNMENT = re.compile(
    r"^\s*(?:(?P<assign>assign)\s+)?(?P<target>[A-Za-z_]\w*)(?P<index>\[[^=]*?\])*\s*"
    r"(?:<=|=)(?!=)\s*(?P<right>.+);$"
)
# Left side of an assignment; the line may start with a case label.
_TARGET = re.compile(
    r"^\s*(?:[^?=]*?:\s+)?(?:assign\s+)?(\{[^}]*\}|[A-Za-z_]\w*)[^=<(]*(?:<=|=)(?!=)"
)
_DECLARED = frozenset("reg wire integer localparam".split())
_PLACED = frozenset("assign always case casex casez if for generate".split())
_PORTS = frozenset("input output inout".split())
# Items that usually stand before the logic of a module.
_BEFORE_LOGIC = DECLARATION_WORDS | {"function", "task", "defparam"}


class EditError(ValueError):
    """The reply cannot be used; ``reason`` is a short code, the text explains it to a model."""

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(detail)
        self.reason = reason


@dataclass(frozen=True)
class Edit:
    """A parsed reply.

    Attributes:
        signal: name of the one-bit signal that switches the change on.
        declare: declarations.
        logic: module items.
        lines: 1-based line of the canonical clean text to its replacement.
    """

    signal: str
    declare: str
    logic: str
    lines: Mapping[int, str]


@dataclass(frozen=True)
class Assignment:
    """A line that holds one plain assignment.

    Attributes:
        target: assigned signal.
        right: right side.
        continuous: whether it is an ``assign``.
        indexed: whether only a part of the signal is assigned.
    """

    target: str
    right: str
    continuous: bool
    indexed: bool


def assignment_lines(layout: Layout, top: str) -> dict[int, Assignment]:
    """Plain assignments of the top module by 1-based line."""
    out = {}
    for item in layout.modules[top]:
        if item.is_declaration or item.kind in ("function", "task", "generate", "for"):
            continue
        for i in range(item.start, item.end):
            match = _ASSIGNMENT.match(layout.lines[i])
            if match is not None:
                out[i + 1] = Assignment(
                    match["target"], match["right"], bool(match["assign"]), bool(match["index"])
                )
    return out


def parse_edit(reply: str) -> Edit:
    """Read the sections ``[SIGNAL]``, ``[DECLARE]``, ``[LOGIC]``, ``[LINE n]`` of a reply.

    Raises:
        EditError: reason ``format``.
    """
    sections: dict[str, list[str]] = {}
    current: list[str] | None = None
    for line in reply.replace("\r\n", "\n").split("\n"):
        match = _SECTION.match(line)
        if match is not None:
            name = re.sub(r"\s+", " ", match[1].upper())
            name = re.sub(r"LINE ?", "LINE ", name)
            if name == "END":
                break
            if name in sections:
                raise EditError("format", f"section [{name}] appears twice")
            current = sections[name] = [match[2]]
        elif current is not None and not line.strip().startswith("```"):
            current.append(line)
    signal = re.search(r"[A-Za-z_]\w*", "\n".join(sections.get("SIGNAL", [])))
    if signal is None:
        raise EditError("format", "the [SIGNAL] section with the signal name is missing")
    if not "".join(sections.get("LOGIC", [])).strip():
        raise EditError("format", "the [LOGIC] section is missing or empty")
    lines = {
        int(name.split()[1]): re.sub(r"^\s*\d+\s*\|", "", "\n".join(body), flags=re.M).strip()
        for name, body in sections.items()
        if name.startswith("LINE")
    }
    return Edit(
        signal=signal[0],
        declare="\n".join(sections.get("DECLARE", [])).strip(),
        logic="\n".join(sections["LOGIC"]).strip(),
        lines={n: body for n, body in lines.items() if body},
    )


def _snippet(text: str, section: str, depth: int) -> tuple[list[str], list[Item]]:
    try:
        return format_snippet(text, depth)
    except FormatError as exc:
        raise EditError("format", f"cannot parse [{section}]: {exc}") from exc


def _names(lines: Sequence[str]) -> set[str]:
    return {
        t.text
        for t in source_tokens("\n".join(lines))
        if t.kind == "ident" and t.text not in KEYWORDS
    }


def _declared(line: str) -> list[str]:
    """Names a declaration line declares."""
    names, depth, value = [], 0, False
    for tok in source_tokens(line):
        if tok.text in ("[", "(", "{"):
            depth += 1
        elif tok.text in ("]", ")", "}"):
            depth -= 1
        elif depth == 0 and tok.text == "=":
            value = True
        elif depth == 0 and tok.text == ",":
            value = False
        elif depth == 0 and not value and tok.kind == "ident" and tok.text not in KEYWORDS:
            names.append(tok.text)
    return names


def _fix_net_kinds(
    declarations: Sequence[list[str]], logic: Sequence[list[str]]
) -> list[list[str]]:
    """Declare a signal as ``wire`` or ``reg`` according to the way the logic drives it.

    Mixing them up is the most frequent slip of small models and says nothing about the logic.
    """
    by_assign: set[str] = set()
    by_block: set[str] = set()
    for body in logic:
        for line in body:
            if (match := _TARGET.match(line)) is not None:
                driven = by_assign if line.lstrip().startswith("assign ") else by_block
                driven.update(re.findall(r"[A-Za-z_]\w*", match[1]))
    out = []
    for body in declarations:
        names = set(_declared(body[0]))
        text = body[0]
        if names and names <= by_assign - by_block:
            text = re.sub(r"^(\s*)reg\b", r"\1wire", text)
        elif names and names <= by_block - by_assign:
            text = re.sub(r"^(\s*)wire\b(?! reg)", r"\1reg", text)
        out.append([text, *body[1:]])
    return out


def apply_edit(
    clean: str, top: str, edit: Edit, seed: str, allowed: Collection[int] | None = None
) -> str:
    """Insert an edit into a clean design.

    Args:
        clean: canonical clean text.
        top: module to change.
        edit: parsed reply.
        seed: seeds the random placement.
        allowed: lines the edit may replace, at least one of them; an empty collection forbids
            replacements and ``None`` accepts any assignment line.

    Returns:
        The infected text in canonical format and notation.

    Raises:
        EditError: reasons ``format``, ``bad_signal``, ``name_collision``, ``bad_line``,
            ``drives_host_signal``, ``leak_word``, ``not_module_item``.
    """
    layout = format_verilog(clean, notation=False)
    lines = list(layout.lines)
    items = layout.modules[top]
    targets = assignment_lines(layout, top)
    rng = random.Random(f"place:{seed}")

    # The model may mix declarations and logic; sort them by what they are.
    parts: list[tuple[str, list[str]]] = []
    for section, text in (("DECLARE", edit.declare), ("LOGIC", edit.logic)):
        body, found = _snippet(text, section, 1)
        for item in found:
            if not item.is_declaration and item.kind not in _PLACED:
                raise EditError(
                    "not_module_item",
                    f"[{section}] may only hold declarations, assign and always blocks, "
                    f"not {body[item.start].strip()!r}",
                )
            if item.kind in _PORTS:
                raise EditError("name_collision", "do not declare or change ports")
            parts.append((item.kind, body[item.start : item.end]))
    declarations = [body for kind, body in parts if kind in _DECLARED]
    logic = [body for kind, body in parts if kind in _PLACED]
    if len(declarations) + len(logic) != len(parts):
        raise EditError("not_module_item", "declare only reg, wire, integer or localparam")

    declarations = _fix_net_kinds(declarations, logic)

    known = _names(lines)
    new = [name for body in declarations for name in _declared(body[0])]
    clash = sorted(set(new) & known)
    if clash or len(set(new)) != len(new):
        raise EditError(
            "name_collision", f"these names already exist, use new ones: {', '.join(clash or new)}"
        )
    driven = {
        name
        for body in logic
        for line in body
        if (match := _TARGET.match(line)) is not None
        for name in re.findall(r"[A-Za-z_]\w*", match[1])
    }
    if hosts := sorted(driven & known):
        raise EditError(
            "drives_host_signal",
            f"remove the assignments to {', '.join(hosts)} from [LOGIC]; the module already has "
            "them, and existing signals change only in a [LINE n] section",
        )
    if edit.signal not in new:
        raise EditError(
            "bad_signal",
            f"{edit.signal} is not declared: put `wire {edit.signal};` into [DECLARE], "
            f"`assign {edit.signal} = (the whole condition);` into [LOGIC], and use "
            f"{edit.signal} instead of repeating the condition",
        )

    # Replacements.
    if allowed is not None:
        choice = " or ".join(map(str, allowed))
        if not allowed and edit.lines:
            raise EditError(
                "bad_line", "this task has no [LINE n] section: do not replace any existing line"
            )
        if allowed and not edit.lines:
            raise EditError(
                "bad_line", f"the [LINE n] section with the new text of line {choice} is missing"
            )
        if allowed and not set(edit.lines) <= set(allowed):
            raise EditError("bad_line", f"only line {choice} may be replaced")
    replaced: dict[int, list[str]] = {}
    used: set[str] = set()
    for number, text in edit.lines.items():
        if number not in targets:
            raise EditError("bad_line", f"line {number} is not one of the lines you may replace")
        target, continuous = targets[number].target, targets[number].continuous
        old = lines[number - 1]
        depth = (len(old) - len(old.lstrip())) // len(INDENT)
        body, found = _snippet(text, f"LINE {number}", depth)
        if len(found) == 1:  # a forgotten or superfluous `assign` is clear from the old line
            if continuous and found[0].kind == target:
                text = f"assign {text}"
            elif not continuous and found[0].kind == "assign":
                text = re.sub(r"^\s*assign\b", "", text)
            body, found = _snippet(text, f"LINE {number}", depth)
        if not re.search(rf"\b{target}\b[^=;]*(<=|=)(?!=)", "\n".join(body)):
            raise EditError("bad_line", f"the new line {number} must still assign {target}")
        if continuous != all(body[i.start].lstrip().startswith("assign ") for i in found):
            kind = "a continuous assign" if continuous else "a statement inside an always block"
            raise EditError("bad_line", f"line {number} must stay {kind}")
        follows_else = lines[number].lstrip().startswith("else")
        if not continuous and (len(found) > 1 or (follows_else and found[0].kind == "if")):
            body, _ = _snippet(f"begin {text} end", f"LINE {number}", depth)
        if [t.text for t in source_tokens("\n".join(body))] == [t.text for t in source_tokens(old)]:
            raise EditError("bad_line", f"line {number} is unchanged")
        replaced[number - 1] = body
        used |= _names(body)
    if edit.signal not in used | _names([line for body in logic for line in body]):
        raise EditError("bad_signal", f"{edit.signal} has no effect on the module")

    # Where a host signal may be used from: after the item that declares it.
    declared_at = {
        name: index
        for index, item in enumerate(items)
        if item.is_declaration
        for line in lines[item.start : item.end]
        for name in _declared(line)
    }

    def ready(body: Sequence[str]) -> int:
        """First slot (before item ``k``) where all host signals of ``body`` are declared."""
        return max((declared_at[n] + 1 for n in _names(body) if n in declared_at), default=0)

    ports_end = 1 + max((k for k, i in enumerate(items) if i.kind in _PORTS), default=-1)

    def draw(low: int, high: int, kind: str) -> int:
        """A random slot from ``low`` to ``high``, next to an item of the same kind if possible."""
        near = [
            k
            for k in range(low, high + 1)
            if any(i.kind == kind for i in items[max(ports_end, k - 1) : k + 1])
        ]
        return rng.choice(near or range(low, high + 1))

    first_logic = next(
        (k for k in range(ports_end, len(items)) if items[k].kind not in _BEFORE_LOGIC), len(items)
    )
    slots: list[list[list[str]]] = [[] for _ in range(len(items) + 1)]
    lowest = ports_end
    for body in declarations:
        low = max(lowest, ready(body))
        lowest = draw(low, max(low, first_logic), body[0].split()[0])
        slots[lowest].append(body)
    if replaced and lowest < len(items) and items[lowest].start > min(replaced):
        raise EditError("bad_line", "a declaration uses a signal declared after the changed line")
    for body in logic:
        low = max(first_logic, lowest, ready(body))
        slots[draw(low, len(items), body[0].split()[0])].append(body)

    out: list[str] = []
    starts = {item.start: k for k, item in enumerate(items)}
    end = items[-1].end if items else 0
    for i in range(len(lines) + 1):
        slot = starts.get(i, len(items) if i == end else None)
        if slot is not None:
            for body in slots[slot]:
                out.extend(body)
        if i < len(lines):
            out.extend(replaced.get(i, [lines[i]]))
    text = "\n".join(out) + "\n"
    result = format_verilog(text).text
    # A constant may spell a word only in the published notation.
    words = leak_words(clean, text) or leak_words(format_verilog(clean).text, result)
    if words:
        raise EditError("leak_word", f"use neutral names and constants instead of {words}")
    return result
