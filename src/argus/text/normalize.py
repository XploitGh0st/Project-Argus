"""Rewrite a design so that no name, comment, string or layout habit reaches a text model.

Trust-Hub and GHOST sources name their Trojans (``Trojan``, ``Trigger``, ``TSC``, ...), so a
model that reads the raw text can cheat. :func:`normalize_design`

* drops comments and blank lines and prints every token with fixed spacing (no indentation);
* brings literals and redundant parentheses into the notation of the generated designs
  (:mod:`argus.datagen.notation`);
* renames all identifiers (modules, instances, ports, nets, parameters, functions, labels and
  macros) to ``s0, s1, ...`` in the order in which they first appear in the design;
* blanks string literals and keeps keywords, standard system tasks, compiler directives and
  the values of numbers.

There is exactly one output line per code line of the input, in the order of
:func:`argus.dataset.code_lines`, so output line ``i`` belongs to ``code_lines(files)[i]``.

Renaming works on spelling, not on scopes: one spelling gets one neutral name in the whole
design. Files are read in the order of the mapping.
"""

from __future__ import annotations

import bisect
import hashlib
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property

from argus.datagen.notation import canonical_literal, redundant_parentheses
from argus.frontend.normalize import KEYWORDS, blank_comments

__all__ = ["NormalizedDesign", "localize_names", "module_segments", "normalize_design"]

# Reserved only inside `config` blocks and library maps, which RTL does not contain. The parser
# accepts them as ordinary names, so they are renamed like any other name.
_CONFIG_WORDS = frozenset(
    "cell config design endconfig incdir include instance liblist library use".split()
)
_RESERVED = KEYWORDS - _CONFIG_WORDS

_DIRECTIVES = frozenset(
    """begin_keywords celldefine default_nettype define else elsif end_keywords endcelldefine
    endif endprotect ifdef ifndef include line nounconnected_drive pragma protect resetall
    timescale unconnected_drive undef undefineall""".split()
)

# IEEE 1364-2005 clauses 17 and 18. Other `$names` are user-defined and are renamed.
_SYSTEM_TASKS = frozenset(
    """$display $displayb $displayh $displayo $monitor $monitorb $monitorh $monitoro $monitoroff
    $monitoron $strobe $strobeb $strobeh $strobeo $write $writeb $writeh $writeo $fclose $fopen
    $fdisplay $fdisplayb $fdisplayh $fdisplayo $fmonitor $fmonitorb $fmonitorh $fmonitoro
    $fstrobe $fstrobeb $fstrobeh $fstrobeo $fwrite $fwriteb $fwriteh $fwriteo $swrite $swriteb
    $swriteh $swriteo $sformat $fgetc $ungetc $fgets $fscanf $sscanf $fread $ftell $fseek
    $rewind $fflush $ferror $feof $readmemb $readmemh $sdf_annotate $printtimescale $timeformat
    $finish $stop $setup $hold $setuphold $recovery $removal $recrem $skew $timeskew $fullskew
    $period $width $nochange $realtime $stime $time $bitstoreal $itor $realtobits $rtoi $signed
    $unsigned $clog2 $ln $log10 $exp $sqrt $pow $floor $ceil $sin $cos $tan $asin $acos $atan
    $atan2 $hypot $sinh $cosh $tanh $asinh $acosh $atanh $random $dist_chi_square
    $dist_erlang $dist_exponential $dist_normal $dist_poisson $dist_t $dist_uniform
    $test$plusargs $value$plusargs $dumpfile $dumpvars $dumpoff $dumpon $dumpall $dumplimit
    $dumpflush""".split()
)

_LEXER = re.compile(
    r"""(?P<space>\s+)
      | (?P<string>"(?:\\.|[^"\\\n])*")
      | (?P<number>(?:\d[\d_]*)?[ \t]*'[sS]?[bBoOdDhH][ \t]*[0-9a-fA-FxXzZ?_]+
                  |\d[\d_]*(?:\.\d[\d_]*)?(?:[eE][+-]?\d+)?)
      | (?P<ident>\\\S+|[A-Za-z_][A-Za-z0-9_$]*)
      | (?P<system>\$[A-Za-z_][A-Za-z0-9_$]*)
      | (?P<directive>`[ \t]*[A-Za-z_][A-Za-z0-9_$]*)
      | (?P<punct><<<|>>>|===|!==|&&&|<<|>>|<=|>=|==|!=|&&|\|\||\*\*|~&|~\||~\^|\^~|\+:|-:|->|=>
                 |[!-/:-@\[-`{-~])
      | (?P<other>[^\s!-~]+|.)""",
    re.VERBOSE | re.DOTALL,
)
_SIMPLE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_$]*")
_TIME_UNITS = frozenset(("s", "ms", "us", "ns", "ps", "fs"))
_NEUTRAL_NAME = re.compile(r"\bs(\d+)\b")
_MODULE_WORD = re.compile(r"\b(?:module|macromodule|endmodule)\b")

_NO_SPACE_BEFORE = frozenset((",", ";", ")", "]", "}"))
_NO_SPACE_AFTER = frozenset(("(", "[", "{", "~", "!", "@", "#", "$"))


@dataclass(frozen=True)
class NormalizedDesign:
    """A design without names, comments, strings or layout.

    Attributes:
        lines: normalized text of every code line.
        line_map: original ``(file, line)`` of every entry of ``lines``; equal to
            :func:`argus.dataset.code_lines` of the same files.
        names: original spelling to neutral name (a bijection). Escaped names appear without
            their backslash if they do not need one; macros appear without the backtick.
    """

    lines: tuple[str, ...]
    line_map: tuple[tuple[str, int], ...]
    names: Mapping[str, str]

    @property
    def text(self) -> str:
        """The normalized lines as one text with a final newline."""
        return "".join(f"{line}\n" for line in self.lines)

    @cached_property
    def sha256(self) -> str:
        """SHA-256 of :attr:`text`; identifies everything that is computed from it."""
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()

    @cached_property
    def segments(self) -> tuple[tuple[int, int], ...]:
        """Half-open line ranges of the modules; see :func:`module_segments`."""
        return module_segments(self.lines)


class _Renamer:
    """Hands out ``s0, s1, ...`` in the order of first use."""

    def __init__(self) -> None:
        self.names: dict[str, str] = {}

    def __call__(self, spelling: str) -> str:
        return self.names.setdefault(spelling, f"s{len(self.names)}")

    def identifier(self, text: str) -> str:
        if text.startswith("\\"):
            # `\abc ` and `abc` are the same identifier; `\begin ` is not the keyword `begin`.
            bare = text[1:]
            simple = _SIMPLE_NAME.fullmatch(bare) and bare not in _RESERVED
            return self(bare if simple else text)
        return text if text in _RESERVED else self(text)


def _space(previous: str, current: str, brackets: int) -> str:
    """The white space between two tokens of a line; a function of the tokens only."""
    if current in _NO_SPACE_BEFORE or previous in _NO_SPACE_AFTER:
        return ""
    word_before = previous[-1].isalnum() and previous not in _RESERVED
    if current == ".":
        return "" if word_before or previous in ("]", ".") else " "
    if previous == ".":
        return ""
    if current in ("(", "["):
        return "" if word_before or previous in ("]", ")") else " "
    if current == ":":
        return ""
    if previous == ":" or current in ("+:", "-:") or previous in ("+:", "-:"):
        return "" if brackets else " "
    return " "


def _join(tokens: Sequence[str]) -> str:
    out: list[str] = []
    brackets = 0
    for i, token in enumerate(tokens):
        if i:
            out.append(_space(tokens[i - 1], token, brackets))
        out.append(token)
        brackets += (token == "[") - (token == "]")
    return "".join(out)


def _drop_redundant_parentheses(rows: dict[int, list[str]], skipped: set[int]) -> None:
    """Remove parentheses around complete expressions; no line loses its last token.

    Args:
        rows: tokens per line; changed in place.
        skipped: lines whose tokens are not statements (macro definitions).
    """
    where = [(n, i) for n in sorted(rows) if n not in skipped for i in range(len(rows[n]))]
    left = {n: len(row) for n, row in rows.items()}
    drop: dict[int, set[int]] = {}
    # Pairs come sorted by their opening parenthesis: the outer one of two goes first.
    for first, last in redundant_parentheses([rows[n][i] for n, i in where]):
        lines = [where[first], where[last]]
        need = Counter(n for n, _ in lines)
        if any(left[n] <= count for n, count in need.items()):
            continue
        for n, i in lines:
            left[n] -= 1
            drop.setdefault(n, set()).add(i)
    for n, indices in drop.items():
        rows[n] = [t for i, t in enumerate(rows[n]) if i not in indices]


def _normalize_file(text: str, rename: _Renamer) -> list[tuple[int, str]]:
    """``(line, normalized text)`` of every code line of one file."""
    text = blank_comments(text.replace("\r\n", "\n").replace("\r", "\n"))
    starts = [0, *(m.end() for m in re.finditer("\n", text))]
    rows: dict[int, list[str]] = {}
    directive = ""  # the directive that started the current line
    last = ""  # the token before the current one
    definitions: set[int] = set()  # lines of `define, with their continuations
    for match in _LEXER.finditer(text):
        kind, token = match.lastgroup, match.group()
        if kind == "space":
            if "\n" in token and not (directive == "define" and last == "\\"):
                directive = ""
            continue
        last = token
        line = bisect.bisect_right(starts, match.start())
        row = rows.setdefault(line, [])
        if directive == "define" or (kind == "directive" and token[1:].strip() == "define"):
            definitions.add(line)
        if kind == "string":
            row.append('""')
            for extra in range(1, token.count("\n") + 1):  # escaped line breaks
                rows.setdefault(line + extra, []).append('""')
        elif kind == "number":
            row.append(canonical_literal(re.sub(r"[ \t]+", "", token)))
        elif kind == "ident":
            keep = (directive == "timescale" and token in _TIME_UNITS) or (
                directive == "default_nettype" and token == "none"
            )
            row.append(token if keep else rename.identifier(token))
        elif kind == "system":
            row.append(token if token in _SYSTEM_TASKS else f"${rename(token)}")
        elif kind == "directive":
            name = token[1:].strip()
            if name in _DIRECTIVES:
                directive = directive or name
                row.append(f"`{name}")
            else:
                row.append(f"`{rename(name)}")
        elif kind == "punct":
            row.append(token)
        elif not row or row[-1] != "?":  # characters that are not Verilog
            row.append("?")
    _drop_redundant_parentheses(rows, definitions)
    # A line of an escaped line break inside a string can be blank in the source.
    source = text.split("\n")
    return [(n, _join(row)) for n, row in sorted(rows.items()) if source[n - 1].strip()]


def normalize_design(files: Mapping[str, str]) -> NormalizedDesign:
    """Normalize all files of a design with one consistent renaming.

    Args:
        files: file name to Verilog text. ``include`` directives are not expanded.

    Returns:
        One normalized line per entry of ``argus.dataset.code_lines(files)``.
    """
    rename = _Renamer()
    lines: list[str] = []
    line_map: list[tuple[str, int]] = []
    for name, text in files.items():
        for number, line in _normalize_file(text, rename):
            lines.append(line)
            line_map.append((name, number))
    return NormalizedDesign(tuple(lines), tuple(line_map), rename.names)


def module_segments(lines: Sequence[str]) -> tuple[tuple[int, int], ...]:
    """Split normalized lines into modules.

    Returns:
        Half-open ranges that cover all lines in order. A range is a module, from the line of
        ``module`` to the line of ``endmodule``, or a run of lines between modules. A line that
        touches two modules belongs to the first.
    """
    bounds = [0]
    inside = False
    for i, line in enumerate(lines):
        words = _MODULE_WORD.findall(line)
        if not words:
            continue
        if not inside and words[0] != "endmodule" and i > bounds[-1]:
            bounds.append(i)
        inside = words[-1] != "endmodule"
        if not inside:
            bounds.append(i + 1)
    if bounds[-1] != len(lines):
        bounds.append(len(lines))
    return tuple(zip(bounds[:-1], bounds[1:], strict=True))


def localize_names(lines: Sequence[str]) -> tuple[str, ...]:
    """Renumber the neutral names of one module from ``s0``, in order of first use.

    The result depends on the module alone, not on its position in the design, so an unchanged
    module of a clean and an infected version gets the same text (and the same embedding).
    """
    order: dict[str, str] = {}
    return tuple(
        _NEUTRAL_NAME.sub(lambda m: order.setdefault(m.group(), f"s{len(order)}"), line)
        for line in lines
    )
