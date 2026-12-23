"""Exact Trojan labels from a source diff of the clean and the infected design (plan WP2).

:func:`diff_lines` returns the lines of the infected version that the Trojan added or changed.
:func:`node_labels` projects them onto a digraph 2.0 through the source line of each node.

What counts as a Trojan line:

* Comments, white space, line breaks, trailing commas and semicolons, ``wire``/``reg``
  declarations of the same net, the folder of an ``include`` and directives without logic
  (``timescale`` ...) do not matter: a line that differs only in these is a host line.
* An added line, and a line changed in place, is a Trojan line. If the Trojan wraps a host
  statement (``if (a) x <= y;`` becomes three lines), the parts that are still there are host.
* A whole declaration, assignment, block or module that only moved within its module is host.
* Deleted lines do not exist in the infected version, so they are not marked. Only if the diff
  has no added or changed line at all, the code line before each deletion is marked (the line
  after it at the start of a module), so that a deletion-only Trojan still has a location.
* Files only in the infected version are fully Trojan, unless they define a module that the
  clean version has too or are mostly equal to a clean file (then they were renamed).

:func:`trusthub_trojan_lines` adds the reviewed exceptions of
``data/trusthub/label_overrides.json``.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from argus.frontend.normalize import blank_comments, tokenize
from argus.graph.digraph import Digraph, GNode
from argus.labels.wl import _CLEAN_DIFF_CACHE, diff_graphs
from argus.trusthub import Benchmark, design_files

__all__ = [
    "OVERRIDES_PATH",
    "diff_lines",
    "load_overrides",
    "node_labels",
    "trusthub_trojan_lines",
    "wl_node_labels",
]

#: Reviewed exceptions to the diff for single Trust-Hub benchmarks.
OVERRIDES_PATH = Path("data/trusthub/label_overrides.json")

#: Share of common lines from which a file without a partner counts as a renamed clean file.
_RENAMED_SIMILARITY = 0.6

#: Most host lines (``end``, ``end``, ...) that :func:`_split` looks for inside an insertion.
_MAX_SPLIT = 8

_NO_LOGIC = re.compile(
    r"\s*`(?:timescale|celldefine|endcelldefine|default_nettype|resetall|line|pragma"
    r"|unconnected_drive|nounconnected_drive|begin_keywords|end_keywords)\b"
)
_INCLUDE = re.compile(r'\s*`include\s+["<](?:[^">]*[/\\])?([^">/\\]+)[">]')
_NET_KINDS = frozenset({"wire", "reg", "logic"})
# Tokens that a host statement gains or loses when the Trojan next to it is written.
_NEUTRAL = frozenset({"begin", "end", ",", ";"})
_OPEN = frozenset({"begin", "case", "casex", "casez", "(", "[", "{", "module", "function", "task"})
_CLOSE = frozenset(
    {"end", "endcase", ")", "]", "}", "endmodule", "endfunction", "endtask", "endgenerate"}
)
_ITEM_STARTS = frozenset(
    """module input output inout wire reg logic integer genvar parameter localparam defparam assign
    always initial function task generate""".split()
)


# --------------------------------------------------------------------------------- lines
@dataclass(frozen=True)
class _Line:
    """A line with code: its number, all its tokens and the tokens that are compared."""

    number: int
    tokens: tuple[str, ...]
    key: tuple[str, ...]
    module: str | None


def _code(text: str) -> list[_Line]:
    """The lines of a file that hold logic."""
    out = []
    module: str | None = None
    text = blank_comments(text.replace("\r\n", "\n").replace("\r", "\n"))
    for number, line in enumerate(text.split("\n"), start=1):
        if not line.strip() or _NO_LOGIC.match(line):
            continue
        include = _INCLUDE.match(line)
        tokens: tuple[str, ...]
        if include:
            tokens = ("`include", include.group(1))
        else:
            tokens = tuple(
                re.sub(r"\s", "", t.text).lower() if t.kind == "number" else t.text
                for t in tokenize(line)
            )
        for this, following in zip(tokens, tokens[1:], strict=False):
            if this in ("module", "macromodule"):
                module = following
        key = tuple(t for t in tokens if t not in _NET_KINDS)
        while key and key[-1] in (",", ";"):
            key = key[:-1]
        if key:
            out.append(_Line(number, tokens, key, module))
        if "endmodule" in tokens:
            module = None
    return out


def _is_block(lines: list[_Line]) -> bool:
    """Whether the lines are complete statements: brackets closed, the last one finished."""
    depth = 0
    for line in lines:
        for token in line.tokens:
            depth += (token in _OPEN) - (token in _CLOSE)
            if depth < 0:
                return False
    last = lines[-1].tokens[-1]
    return depth == 0 and (last in (";", ",") or last.startswith("end"))


# --------------------------------------------------------------------------------- diff
_Hunk = tuple[int, int, int, int]  # clean[i1:i2] was replaced by infected[j1:j2]


def _hunks(clean: list[_Line], infected: list[_Line]) -> list[_Hunk]:
    """Changed regions, with pure insertions moved to where they are whole statements."""
    a, b = [x.key for x in clean], [x.key for x in infected]
    # The common start and end are equal in every sensible diff; skipping them is faster.
    head = 0
    while head < min(len(a), len(b)) and a[head] == b[head]:
        head += 1
    tail = 0
    while tail < min(len(a), len(b)) - head and a[-1 - tail] == b[-1 - tail]:
        tail += 1
    matcher = SequenceMatcher(
        None, a[head : len(a) - tail], b[head : len(b) - tail], autojunk=False
    )
    changed = [
        (i1 + head, i2 + head, j1 + head, j2 + head)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes()
        if tag != "equal"
    ]
    out: list[_Hunk] = []
    for n, (i1, i2, j1, j2) in enumerate(changed):
        if i1 == i2:
            low = out[-1][3] if out else 0
            high = changed[n + 1][2] if n + 1 < len(changed) else len(b)
            shift = _best_shift(infected, j1, j2, low, high)
            i1, i2, j1, j2 = i1 + shift, i2 + shift, j1 + shift, j2 + shift
            split = _split(infected, j1, j2, high)
            if split:
                middle, size = split
                out.append((i1, i1, j1, middle))
                i1, i2, j1, j2 = i1 + size, i1 + size, middle + size, j2 + size
        out.append((i1, i2, j1, j2))
    return out


def _best_shift(lines: list[_Line], start: int, end: int, low: int, high: int) -> int:
    """How far to slide the inserted ``lines[start:end]`` between ``low`` and ``high``.

    Sliding an insertion by one line gives an equally long diff if the line that leaves it is
    equal to the line that enters it. The slide that inserts whole statements wins, then one
    that starts after a blank or comment line, then the original position.
    """
    shifts = [0]
    k = 0
    while start + k - 1 >= low and lines[start + k - 1].key == lines[end + k - 1].key:
        k -= 1
        shifts.append(k)
    k = 0
    while end + k < high and lines[start + k].key == lines[end + k].key:
        k += 1
        shifts.append(k)

    def score(shift: int) -> tuple[bool, bool, int]:
        s, e = start + shift, end + shift
        after_gap = s > 0 and lines[s].number - lines[s - 1].number > 1
        return _is_block(lines[s:e]), after_gap, -abs(shift)

    return max(shifts, key=score)


def _split(lines: list[_Line], start: int, end: int, high: int) -> tuple[int, int] | None:
    """Split an insertion that took the ``end`` lines of a host block into two whole ones.

    In ``x; end`` + ``always ... y; end`` the diff may keep the last ``end`` as the host's. If
    the ``size`` lines after the insertion also occur inside it at ``middle``, those can be the
    host's instead; this is done if both remaining parts are whole statements.

    Returns:
        ``(middle, size)``, or ``None`` if the insertion is whole already or cannot be split.
    """
    if _is_block(lines[start:end]):
        return None
    for size in range(min(_MAX_SPLIT, high - end), 0, -1):
        after = [x.key for x in lines[end : end + size]]
        for middle in range(start + 1, end - size + 1):
            if (
                [x.key for x in lines[middle : middle + size]] == after
                and _is_block(lines[start:middle])
                and _is_block(lines[middle + size : end + size])
            ):
                return middle, size
    return None


def _surviving(clean: list[_Line], infected: list[_Line]) -> tuple[set[int], set[int]]:
    """Which lines of a changed region are still host code, compared token by token.

    An infected line survives if all its tokens (except ``begin``, ``end``, commas and
    semicolons) are a contiguous piece of the clean text.

    Returns:
        Offsets of surviving infected lines, and of clean lines that are gone.
    """
    a = [(n, t) for n, line in enumerate(clean) for t in line.key]
    b = [(n, t) for n, line in enumerate(infected) for t in line.key]
    matcher = SequenceMatcher(None, [t for _, t in a], [t for _, t in b], autojunk=False)
    origin: dict[int, int] = {}
    for i, j, size in matcher.get_matching_blocks():
        origin.update((j + k, i + k) for k in range(size))
    positions: dict[int, list[int]] = {}
    for j, (n, _) in enumerate(b):
        positions.setdefault(n, []).append(j)

    kept = set()
    for n, places in positions.items():
        places = [j for j in places if b[j][1] not in _NEUTRAL] or places
        if any(j not in origin for j in places):
            continue
        source = [origin[j] for j in places]
        gaps = (a[p + 1 : q] for p, q in zip(source, source[1:], strict=False))
        if all(t in _NEUTRAL for gap in gaps for _, t in gap):
            kept.add(n)
    matched = set(origin.values())
    gone = {n for i, (n, t) in enumerate(a) if i not in matched and t not in _NEUTRAL}
    return kept, gone


def _moved(
    clean: list[_Line], infected: list[_Line], deleted: set[int], added: set[int]
) -> tuple[set[int], set[int]]:
    """Items deleted in one place and added unchanged elsewhere in the same module.

    Only runs that start with a module item (declaration, ``assign``, ``always``, ...) and are
    complete count; the order of these has no meaning in Verilog. Statements that moved within
    a procedural block stay marked.

    Returns:
        Indices of the moved lines in ``clean`` and in ``infected``.
    """
    places: dict[tuple[str, ...], list[int]] = {}
    for i in sorted(deleted):
        places.setdefault(clean[i].key, []).append(i)
    from_, to = set[int](), set[int]()
    for j in sorted(added):
        if j in to or infected[j].tokens[0] not in _ITEM_STARTS:
            continue
        best = 0
        best_i = -1
        for i in places.get(infected[j].key, ()):
            size = 0
            while (
                i + size in deleted
                and i + size not in from_
                and j + size in added
                and clean[i + size].key == infected[j + size].key
                and clean[i + size].module == infected[j + size].module
            ):
                size += 1
            while size and not _is_block(infected[j : j + size]):
                size -= 1
            if size > best:
                best, best_i = size, i
        from_.update(range(best_i, best_i + best))
        to.update(range(j, j + best))
    return from_, to


def _diff_file(clean: list[_Line], infected: list[_Line]) -> tuple[list[int], list[int]]:
    """Trojan lines of one file, and the lines next to pure deletions."""
    added: set[int] = set()
    deleted: dict[int, int] = {}  # clean line -> infected line at the place of the deletion
    for i1, i2, j1, j2 in _hunks(clean, infected):
        kept: set[int] = set()
        gone = set(range(i2 - i1))
        if i1 < i2 and j1 < j2:
            kept, gone = _surviving(clean[i1:i2], infected[j1:j2])
        added.update(j for j in range(j1, j2) if j - j1 not in kept)
        deleted.update((i1 + n, j1) for n in gone)
    from_, to = _moved(clean, infected, set(deleted), added)
    anchors = set()
    for i, j in deleted.items():
        if i in from_ or not infected:
            continue
        before = max(j - 1, 0)
        same_module = infected[before].module == clean[i].module
        anchors.add(before if same_module else min(j, len(infected) - 1))
    return (
        [infected[j].number for j in sorted(added - to)],
        [infected[j].number for j in sorted(anchors)],
    )


def _partner(name: str, lines: list[_Line], clean: Mapping[str, list[_Line]]) -> str | None:
    """The clean file that ``name`` is a version of, or ``None`` if the file is new."""
    if name in clean:
        return name
    modules = {x.module for x in lines if x.module}
    shared = {c: len(modules & {x.module for x in other}) for c, other in clean.items()}
    best = max(shared, key=lambda c: shared[c], default=None)
    if best is not None and shared[best]:
        return best
    keys = Counter(x.key for x in lines)
    ratio = {
        c: 2 * (keys & Counter(x.key for x in other)).total() / max(1, len(lines) + len(other))
        for c, other in clean.items()
    }
    best = max(ratio, key=lambda c: ratio[c], default=None)
    return best if best is not None and ratio[best] >= _RENAMED_SIMILARITY else None


def diff_lines(
    clean_files: Mapping[str, str], infected_files: Mapping[str, str]
) -> dict[str, tuple[int, ...]]:
    """Trojan lines of the infected version; see the module documentation for the rules.

    Args:
        clean_files: file name to Verilog text of the clean design.
        infected_files: the same for the infected design.

    Returns:
        Infected file name to its sorted 1-based Trojan lines. Files without any are left out.
    """
    clean = {name: _code(text) for name, text in clean_files.items()}
    result: dict[str, tuple[int, ...]] = {}
    deletions: dict[str, tuple[int, ...]] = {}
    for name, text in infected_files.items():
        lines = _code(text)
        partner = _partner(name, lines, clean)
        added, anchors = _diff_file(clean[partner] if partner is not None else [], lines)
        if added:
            result[name] = tuple(added)
        if anchors:
            deletions[name] = tuple(anchors)
    return result or deletions


# --------------------------------------------------------------------------- Trust-Hub
def load_overrides(path: str | Path = OVERRIDES_PATH) -> dict[str, dict[str, Any]]:
    """Read the reviewed exceptions: benchmark id to ``exclude``, ``include`` and ``reason``.

    ``exclude`` and ``include`` map a file name to a list of 1-based lines.

    Raises:
        ValueError: an entry has no reason, an unknown field or a line that is not a number.
    """
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    overrides: dict[str, dict[str, Any]] = doc["benchmarks"]
    for bench_id, entry in overrides.items():
        if not entry.get("reason") or set(entry) - {"exclude", "include", "reason"}:
            raise ValueError(f"{path}: {bench_id}: needs a reason and only exclude/include")
        for part in ("exclude", "include"):
            for lines in entry.get(part, {}).values():
                if not all(isinstance(n, int) and n > 0 for n in lines):
                    raise ValueError(f"{path}: {bench_id}: {part} must list line numbers")
    return overrides


def trusthub_trojan_lines(
    benchmark: Benchmark, overrides_path: str | Path | None = OVERRIDES_PATH
) -> dict[str, tuple[int, ...]]:
    """Trojan lines of a Trust-Hub benchmark: the diff plus its reviewed exceptions.

    Args:
        benchmark: see :func:`argus.trusthub.load_benchmarks`.
        overrides_path: the exceptions file; ``None`` returns the plain diff.

    Raises:
        ValueError: the benchmark lacks a clean or an infected version, or an exception does
            not fit the diff (it excludes a line that is not marked, or includes one that is).
    """
    if benchmark.clean_dir is None or benchmark.infected_dir is None:
        raise ValueError(f"{benchmark.id}: needs a clean and an infected version")
    lines = diff_lines(design_files(benchmark.clean_dir), design_files(benchmark.infected_dir))
    if overrides_path is None:
        return lines
    entry = load_overrides(overrides_path).get(benchmark.id, {})
    marked = {name: set(numbers) for name, numbers in lines.items()}
    for name, numbers in entry.get("exclude", {}).items():
        stale = set(numbers) - marked.get(name, set())
        if stale:
            raise ValueError(f"{benchmark.id}: {name}: excluded but not marked: {sorted(stale)}")
        marked[name] -= set(numbers)
    for name, numbers in entry.get("include", {}).items():
        stale = set(numbers) & marked.get(name, set())
        if stale:
            raise ValueError(f"{benchmark.id}: {name}: included but marked: {sorted(stale)}")
        marked.setdefault(name, set()).update(numbers)
    return {name: tuple(sorted(numbers)) for name, numbers in marked.items() if numbers}


# ------------------------------------------------------------------------- node labels
def _signal_name(node: GNode) -> str:
    """Short name without pyverilog's ``_rn<k>_`` prefix, whose number shifts with any edit."""
    return re.sub(r"^_rn\d+_", "", node.id.rsplit(".", 1)[-1])


def node_labels(
    graph: Digraph,
    trojan_lines: Mapping[str, Iterable[int]],
    clean_graph: Digraph | None = None,
) -> npt.NDArray[np.int8]:
    """Label the nodes of an infected graph: 1 for Trojan nodes, else 0.

    A node is positive if its source line is a Trojan line (for a ``lut`` node: any line of the
    table), or if it is a signal that only the infected design has.

    Args:
        graph: graph of the infected design.
        trojan_lines: file name (as in ``graph.files``) to its Trojan lines.
        clean_graph: graph of the clean design, to find new signals without a Trojan line, such
            as undeclared nets. Signals are compared by module and short name, so a different
            instance path (``aes_128.*`` and ``top.AES.*``) does not matter; in a module that
            the clean design does not have, by short name only.

    Returns:
        Labels aligned to ``graph.nodes``.
    """
    lines = {name: frozenset(numbers) for name, numbers in trojan_lines.items()}
    known: set[tuple[str | None, str]] = set()
    if clean_graph is not None:
        known = {(n.module, _signal_name(n)) for n in clean_graph.nodes if n.type == "signal"}
    modules = {module for module, _ in known}
    names = {name for _, name in known}

    def positive(node: GNode) -> bool:
        if node.file is not None and node.line is not None:
            marked = lines.get(graph.files[node.file], frozenset())
            last = node.line_end or node.line
            if any(n in marked for n in range(node.line, last + 1)):
                return True
        if clean_graph is None or node.type != "signal":
            return False
        name = _signal_name(node)
        return (node.module, name) not in known if node.module in modules else name not in names

    return np.fromiter((positive(n) for n in graph.nodes), dtype=np.int8, count=len(graph.nodes))


def wl_node_labels(clean_graph: Digraph, graph: Digraph) -> npt.NDArray[np.int8]:
    """The Phase 1 labels (:func:`argus.labels.wl.diff_graphs`, WL-3) of a 2.0 graph.

    Only for the comparison with :func:`node_labels`. The edges are given the Phase 1 kinds:
    ``data``, ``cond`` and ``register`` were ``dataflow``, ``control_dep_v1`` was
    ``control_dep``; kinds that Phase 1 did not have are left out.
    """
    # diff_graphs caches its clean side by id(), which Python reuses once a graph is freed.
    _CLEAN_DIFF_CACHE.clear()
    labels = diff_graphs(_phase1_view(clean_graph), _phase1_view(graph))
    _CLEAN_DIFF_CACHE.clear()
    return np.fromiter((labels[n.id] for n in graph.nodes), dtype=np.int8, count=len(graph.nodes))


_PHASE1_KINDS = {
    "data": "dataflow",
    "cond": "dataflow",
    "register": "dataflow",
    "control_dep_v1": "control_dep",
}


def _phase1_view(graph: Digraph) -> dict[str, list[dict[str, Any]]]:
    return {
        "nodes": [n.to_dict() for n in graph.nodes],
        "edges": [
            {"src": e.src, "dst": e.dst, "kind": _PHASE1_KINDS[e.kind]}
            for e in graph.edges
            if e.kind in _PHASE1_KINDS
        ],
    }
