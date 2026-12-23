"""Line-preserving Verilog normalization (the v2 front end).

pyverilog's grammar rejects a few legal constructs that real designs use. The passes here
rewrite them **without changing the number of lines**, so line numbers reported by the parser
stay valid for :class:`argus.frontend.source.LineMap`. :func:`normalize_text` asserts that.

Phase 1 used :func:`argus.frontend.preprocess.normalize_verilog`, which removes and inserts
lines and declares some wires it should not (see ``CHANGELOG.md``); it is kept only to
reproduce the Phase 1 results.
"""

from __future__ import annotations

import bisect
import re
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from functools import partial

__all__ = [
    "KEYWORDS",
    "NormalizedText",
    "Token",
    "add_implicit_wires",
    "blank_attributes",
    "blank_comments",
    "expand_macros",
    "fix_empty_ports",
    "fix_sized_literals",
    "module_spans",
    "normalize_text",
    "tokenize",
]

_COMMENT_RE = re.compile(
    r'(?P<string>"(?:\\.|[^"\\\n])*")|(?P<line>//[^\n]*)|(?P<block>/\*.*?\*/)', re.DOTALL
)
# `(* full_case *)`, but not the sensitivity list `@(*)`.
_ATTRIBUTE_RE = re.compile(r"\(\*(?!\s*\)).*?\*\)", re.DOTALL)
_TOKEN_RE = re.compile(
    r"""(?P<string>"(?:\\.|[^"\\\n])*")
      | (?P<number>(?:\d[\d_]*)?[ \t]*'[sS]?[bBoOdDhH][ \t]*[0-9a-fA-FxXzZ?_]+|\d[\d_]*(?:\.\d+)?)
      | (?P<ident>\\\S+|[A-Za-z_][\w$]*)
      | (?P<system>\$[A-Za-z_]\w*)
      | (?P<punct>[^\s\w])""",
    re.VERBOSE,
)

KEYWORDS = frozenset(
    """always and assign automatic begin buf bufif0 bufif1 case casex casez cell cmos config
    deassign default defparam design disable edge else end endcase endconfig endfunction
    endgenerate endmodule endprimitive endspecify endtable endtask event for force forever fork
    function generate genvar highz0 highz1 if ifnone incdir include initial inout input instance
    integer join large liblist library localparam macromodule medium module nand negedge nmos nor
    noshowcancelled not notif0 notif1 or output parameter pmos posedge primitive pull0 pull1
    pulldown pullup pulsestyle_onevent pulsestyle_ondetect rcmos real realtime reg release repeat
    rnmos rpmos rtran rtranif0 rtranif1 scalared showcancelled signed small specify specparam
    strong0 strong1 supply0 supply1 table task time tran tranif0 tranif1 tri tri0 tri1 triand
    trior trireg unsigned use vectored wait wand weak0 weak1 while wire wor xnor xor""".split()
)
_GATES = frozenset("and nand or nor xor xnor buf not bufif0 bufif1 notif0 notif1".split())
_DECLARATIONS = frozenset(
    """input output inout wire reg integer genvar real realtime time parameter localparam event
    tri tri0 tri1 triand trior trireg wand wor supply0 supply1 function task""".split()
)
# Compiler directives that carry no logic; their lines are blanked.
_DROPPED_DIRECTIVES = frozenset(
    """timescale celldefine endcelldefine default_nettype resetall line pragma protect endprotect
    unconnected_drive nounconnected_drive begin_keywords end_keywords include""".split()
)


# ------------------------------------------------------------------------------- tokens
@dataclass(frozen=True)
class Token:
    """A lexical token with its character span in the text."""

    kind: str  # "ident", "number", "string", "system" or "punct"
    text: str
    start: int
    end: int


def tokenize(text: str) -> list[Token]:
    """Split comment-free Verilog into tokens (white space dropped)."""
    return [
        Token(str(m.lastgroup), m.group(), m.start(), m.end()) for m in _TOKEN_RE.finditer(text)
    ]


def _closing(tokens: list[Token], i: int) -> int:
    """Index of the bracket that closes ``tokens[i]``; ``len(tokens)`` if unbalanced."""
    pairs = {"(": ")", "[": "]", "{": "}"}
    opening, closing = tokens[i].text, pairs[tokens[i].text]
    depth = 0
    for j in range(i, len(tokens)):
        if tokens[j].text == opening:
            depth += 1
        elif tokens[j].text == closing:
            depth -= 1
            if depth == 0:
                return j
    return len(tokens)


@dataclass(frozen=True)
class _Module:
    name: str
    header_end: int  # character offset just after the `;` of the module header
    header: tuple[int, int]  # token range of the parameter and port lists
    body: tuple[int, int]  # token range between the header `;` and `endmodule`
    span: tuple[int, int]  # character span from `module` to `endmodule`


def _modules(tokens: list[Token]) -> Iterator[_Module]:
    i = 0
    n = len(tokens)
    while i < n:
        if tokens[i].text not in ("module", "macromodule") or i + 1 >= n:
            i += 1
            continue
        name = tokens[i + 1].text
        j = i + 2
        while j < n and tokens[j].text != ";":
            j = _closing(tokens, j) + 1 if tokens[j].text in "([{" else j + 1
        if j >= n:
            return
        end = j + 1
        while end < n and tokens[end].text != "endmodule":
            end += 1
        last = tokens[min(end, n - 1)].end
        yield _Module(name, tokens[j].end, (i + 2, j), (j + 1, end), (tokens[i].start, last))
        i = end + 1


@dataclass(frozen=True)
class _Instance:
    module: str
    name: str
    ports: tuple[int, int]  # token range between the parentheses of the port list


def _instances(tokens: list[Token], start: int, end: int) -> Iterator[_Instance]:
    """Module and gate instances in a module body, one per instance name.

    Matches ``type [#(...)] name [range] ( ... ) {, name [range] ( ... )} ;``; gate
    primitives may omit the name.
    """
    i = start
    while i < end:
        tok = tokens[i]
        is_gate = tok.text in _GATES
        if tok.kind != "ident" or (tok.text in KEYWORDS and not is_gate):
            i += 1
            continue
        if i > start and tokens[i - 1].text in (".", "`"):
            i += 1
            continue
        j = i + 1
        if j < end and tokens[j].text == "#":
            j += 1
            if j < end and tokens[j].text == "(":
                j = _closing(tokens, j) + 1
            else:
                j += 1
        found = False
        while j < end:
            name = ""
            if tokens[j].kind == "ident" and tokens[j].text not in KEYWORDS:
                name = tokens[j].text
                j += 1
                if j < end and tokens[j].text == "[":
                    j = _closing(tokens, j) + 1
            elif not is_gate:
                break
            if j >= end or tokens[j].text != "(":
                break
            close = _closing(tokens, j)
            if close >= end:
                break
            yield _Instance(tok.text, name, (j + 1, close))
            found = True
            j = close + 1
            if j < end and tokens[j].text == ",":
                j += 1
                continue
            break
        i = j if found else i + 1


def _edit(text: str, edits: list[tuple[int, int, str]]) -> str:
    """Apply non-overlapping ``(start, end, replacement)`` edits."""
    out: list[str] = []
    pos = 0
    for start, end, replacement in sorted(edits, key=lambda e: (e[0], e[1])):
        out.append(text[pos:start])
        out.append(replacement)
        pos = end
    out.append(text[pos:])
    return "".join(out)


# ------------------------------------------------------------------------------- passes
def _blank(match: re.Match[str]) -> str:
    return " " + "\n" * match.group().count("\n")


def blank_comments(text: str) -> str:
    """Replace comments by a space (plus their newlines); string literals are untouched."""
    return _COMMENT_RE.sub(lambda m: m.group() if m.group("string") else _blank(m), text)


def blank_attributes(text: str, log: list[str] | None = None) -> str:
    """Replace ``(* attribute *)`` instances by a space; pyverilog cannot parse them."""
    text, n = _ATTRIBUTE_RE.subn(_blank, text)
    if n and log is not None:
        log.append(f"attribute: blanked {n}")
    return text


def fix_sized_literals(text: str, log: list[str] | None = None) -> str:
    """Join sized literals written with spaces (``34'b 0011`` or ``4 'hF``)."""
    pattern = re.compile(
        r"(?<![\w'])(\d[\d_]*)([ \t]*)'([sS]?[bBoOdDhH])([ \t]*)(?=[0-9a-fA-FxXzZ?_])"
    )
    count = 0

    def join(m: re.Match[str]) -> str:
        nonlocal count
        count += bool(m.group(2) or m.group(4))
        return f"{m.group(1)}'{m.group(3)}"

    text = pattern.sub(join, text)
    if count and log is not None:
        log.append(f"sized_literal: joined {count}")
    return text


_Macro = tuple[str, "list[str] | None"]
_MACRO_USE = re.compile(r"`([A-Za-z_]\w*)")


def _macro_args(line: str, start: int) -> tuple[list[str], int] | None:
    """Parse ``(a, f(b, c))`` at ``line[start]``; returns the arguments and the end offset."""
    depth = 0
    args = [""]
    for i in range(start, len(line)):
        c = line[i]
        if c in "([{":
            depth += 1
            if depth == 1:
                continue
        elif c in ")]}":
            depth -= 1
            if depth == 0:
                return [a.strip() for a in args], i + 1
        if c == "," and depth == 1:
            args.append("")
        else:
            args[-1] += c
    return None


def _argument(values: Mapping[str, str], match: re.Match[str]) -> str:
    return values[match.group()]


def _substitute(line: str, defines: Mapping[str, _Macro], unknown: set[str]) -> str:
    pos = 0
    for _ in range(10_000):  # bounds self-referential macros
        m = _MACRO_USE.search(line, pos)
        if m is None:
            return line
        name = m.group(1)
        if name not in defines:
            unknown.add(name)
            pos = m.end()
            continue
        body, params = defines[name]
        end = m.end()
        if params is not None:
            rest = line[end:]
            offset = end + len(rest) - len(rest.lstrip())
            parsed = _macro_args(line, offset) if line[offset : offset + 1] == "(" else None
            if parsed is None:
                unknown.add(name)
                pos = m.end()
                continue
            args, end = parsed
            values = dict(zip(params, args, strict=False))
            if values:
                names = "|".join(re.escape(p) for p in sorted(values, key=len, reverse=True))
                body = re.sub(rf"\b(?:{names})\b", partial(_argument, values), body)
        line = line[: m.start()] + body + line[end:]
        pos = m.start()
    return line


def expand_macros(
    text: str, log: list[str] | None = None, defines: Mapping[str, str] | None = None
) -> str:
    """Evaluate compiler directives; every directive line and disabled line becomes empty.

    Handles ``define`` (with parameters and continuation lines), ``undef``, ``ifdef``,
    ``ifndef``, ``elsif``, ``else`` and ``endif``; directives without logic (``timescale``,
    ``default_nettype``, ...) are dropped.

    Args:
        text: comment-free Verilog.
        log: receives one line per kind of change.
        defines: macros defined before the first line, name to body.
    """
    table: dict[str, _Macro] = {k: (v, None) for k, v in (defines or {}).items()}
    lines = text.split("\n")
    out: list[str] = []
    stack: list[tuple[bool, bool]] = []  # (emitting, some branch already taken)
    unknown: set[str] = set()
    n_define = n_disabled = 0
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        active = all(emitting for emitting, _ in stack)
        m = re.match(r"\s*`([A-Za-z_]\w*)[ \t]*(.*)", line)
        directive = m.group(1) if m else ""
        rest = m.group(2) if m else ""

        if directive == "define":
            body_lines = [rest]
            while body_lines[-1].rstrip().endswith("\\") and i < len(lines):
                body_lines[-1] = body_lines[-1].rstrip()[:-1]
                body_lines.append(lines[i])
                i += 1
            out.extend([""] * len(body_lines))
            d = re.match(r"([A-Za-z_]\w*)(\(([^)]*)\))?(.*)", " ".join(body_lines).strip())
            if active and d:
                params = [p.strip() for p in d.group(3).split(",")] if d.group(2) else None
                table[d.group(1)] = (d.group(4).strip(), params)
                n_define += 1
            continue
        if directive in ("ifdef", "ifndef", "elsif", "else", "endif", "undef"):
            name = rest.split()[0] if rest.split() else ""
            if directive == "undef":
                if active:
                    table.pop(name, None)
            elif directive in ("ifdef", "ifndef"):
                taken = active and ((name in table) == (directive == "ifdef"))
                stack.append((taken, taken))
            elif stack:
                _, done = stack.pop()
                if directive != "endif":
                    parent = all(emitting for emitting, _ in stack)
                    taken = parent and not done and (directive == "else" or name in table)
                    stack.append((taken, done or taken))
            out.append("")
            # Code may follow `endif / `else on the same line; a bare word is a label.
            if directive in ("else", "endif") and not re.fullmatch(r"\w*", rest.strip()):
                lines.insert(i, rest)
                out.pop()
            continue
        if not active:
            n_disabled += bool(line.strip())
            out.append("")
            continue
        if directive in _DROPPED_DIRECTIVES:
            out.append("")
            continue
        out.append(_substitute(line, table, unknown) if "`" in line else line)

    if log is not None:
        if n_define:
            log.append(f"define: {n_define} macro definitions")
        if n_disabled:
            log.append(f"ifdef: blanked {n_disabled} disabled lines")
        for name in sorted(unknown):
            log.append(f"macro: WARNING undefined macro `{name}")
    return "\n".join(out)


def fix_empty_ports(text: str, log: list[str] | None = None) -> str:
    """Give empty positional instance ports a dummy wire; drop trailing commas.

    ``sub u1 (a, , b);`` becomes ``sub u1 (a, __unconn_u1_1, b);`` and the wire is declared on
    the module's header line. The name is derived from the instance and the port position, so
    a clean and a modified build of the same design get the same names.
    """
    tokens = tokenize(text)
    edits: list[tuple[int, int, str]] = []
    n_wires = n_commas = 0
    for module in _modules(tokens):
        wires: list[str] = []
        # A trailing comma in the module's own port list.
        lo, hi = module.header
        for k in range(lo + 1, hi):
            if tokens[k].text == ")" and tokens[k - 1].text == ",":
                edits.append((tokens[k - 1].start, tokens[k - 1].end, ""))
                n_commas += 1
        for number, instance in enumerate(_instances(tokens, *module.body)):
            lo, hi = instance.ports
            commas = []
            depth = 0
            for k in range(lo, hi):
                if tokens[k].text in ("(", "[", "{"):
                    depth += 1
                elif tokens[k].text in (")", "]", "}"):
                    depth -= 1
                elif tokens[k].text == "," and depth == 0:
                    commas.append(k)
            if not commas:
                continue
            slots = [lo - 1, *commas, hi]
            named = any(tokens[a + 1].text == "." for a in slots[:-1] if a + 1 < hi)
            label = re.sub(r"\W", "_", instance.name or f"{instance.module}{number}")
            for position, (a, b) in enumerate(zip(slots[:-1], slots[1:], strict=True)):
                if b != a + 1:
                    continue
                if named or b == hi:  # `, )` or `.a(x), , .b(y)`: drop the comma
                    comma = tokens[a] if b == hi else tokens[b]
                    edits.append((comma.start, comma.end, ""))
                    n_commas += 1
                    continue
                wire = f"__unconn_{label}_{position}"
                wires.append(wire)
                at = tokens[a].end
                edits.append((at, at, wire))
        if wires:
            declared = " " + " ".join(f"wire {w};" for w in dict.fromkeys(wires))
            edits.append((module.header_end, module.header_end, declared))
            n_wires += len(wires)
    if log is not None:
        if n_wires:
            log.append(f"empty_port: {n_wires} dummy wires")
        if n_commas:
            log.append(f"trailing_comma: removed {n_commas}")
    return _edit(text, edits) if edits else text


def _declared_names(tokens: list[Token], module: _Module) -> set[str]:
    declared = {t.text for t in tokens[slice(*module.header)] if t.kind == "ident"}
    i, end = module.body
    while i < end:
        if tokens[i].text not in _DECLARATIONS:
            i += 1
            continue
        i += 1
        in_value = False
        while i < end and tokens[i].text not in (";", ")"):
            text = tokens[i].text
            if text in ("[", "(", "{"):
                i = _closing(tokens, i) + 1
                continue
            if text == "=":
                in_value = True
            elif text == ",":
                in_value = False
            elif tokens[i].kind == "ident" and not in_value:
                declared.add(text)
            i += 1
    return declared


def add_implicit_wires(text: str, log: list[str] | None = None) -> str:
    """Declare nets that are used without a declaration, on the module's header line.

    IEEE 1364-2005 section 4.5: an undeclared identifier in an instance's port connection or
    on the left side of a continuous assignment is an implicit scalar net. pyverilog instead
    fails on it.
    """
    tokens = tokenize(text)
    edits: list[tuple[int, int, str]] = []
    for module in _modules(tokens):
        declared = _declared_names(tokens, module)
        names: dict[str, None] = {}

        def use(lo: int, hi: int, known: set[str] = declared, found: dict = names) -> None:
            for k in range(lo, hi):
                tok = tokens[k]
                if (
                    tok.kind == "ident"
                    and tok.text not in KEYWORDS
                    and tok.text not in known
                    and tokens[k - 1].text not in (".", "`")  # port name or hierarchical name
                    and not (k + 1 < len(tokens) and tokens[k + 1].text in (".", "("))
                ):
                    found[tok.text] = None

        for instance in _instances(tokens, *module.body):
            use(*instance.ports)
        i, end = module.body
        while i < end:
            if tokens[i].text == "assign":
                j = i + 1
                while j < end and tokens[j].text not in ("=", ";"):
                    if tokens[j].text == "[":  # an index is not a net being driven
                        j = _closing(tokens, j)
                    elif tokens[j].kind == "ident":
                        use(j, j + 1)
                    j += 1
                i = j
            i += 1
        if names:
            wires = " " + " ".join(f"wire {name} ;" for name in names)
            edits.append((module.header_end, module.header_end, wires))
            if log is not None:
                log.append(f"implicit_wire: {module.name}: {', '.join(names)}")
    return _edit(text, edits) if edits else text


# ------------------------------------------------------------------------------- driver
@dataclass(frozen=True)
class NormalizedText:
    """Result of :func:`normalize_text`: the text and a log of what changed."""

    text: str
    log: tuple[str, ...] = field(default_factory=tuple)


def normalize_text(text: str, defines: Mapping[str, str] | None = None) -> NormalizedText:
    """Rewrite Verilog so that pyverilog can parse it, keeping every line in place.

    Args:
        text: flattened Verilog, normally ``SourceUnit.text``.
        defines: macros to define before the first line.

    Raises:
        AssertionError: a pass changed the number of lines (a bug in that pass).
    """
    log: list[str] = []
    n_lines = text.count("\n")
    passes: list[tuple[str, Callable[[str], str]]] = [
        ("comments", blank_comments),
        ("macros", lambda t: expand_macros(t, log, defines)),
        ("attributes", lambda t: blank_attributes(t, log)),
        ("sized_literals", lambda t: fix_sized_literals(t, log)),
        ("empty_ports", lambda t: fix_empty_ports(t, log)),
        ("implicit_wires", lambda t: add_implicit_wires(t, log)),
    ]
    for name, run in passes:
        text = run(text)
        if text.count("\n") != n_lines:
            raise AssertionError(
                f"normalization pass {name!r} changed the line count: "
                f"{n_lines + 1} -> {text.count(chr(10)) + 1}"
            )
    return NormalizedText(text, tuple(log))


def module_spans(text: str) -> dict[str, tuple[int, int]]:
    """First and last line (1-based) of every module in normalized text."""
    starts = [0]
    for m in re.finditer("\n", text):
        starts.append(m.end())

    def line_of(offset: int) -> int:
        return bisect.bisect_right(starts, offset)

    return {
        m.name: (line_of(m.span[0]), line_of(max(m.span[0], m.span[1] - 1)))
        for m in _modules(tokenize(text))
    }
