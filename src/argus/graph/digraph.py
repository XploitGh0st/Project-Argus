"""Digraph schema 2.0: the dependency graph of a design, with a source line on every node.

Differences from the Phase 1 digraph (schema 1.0, :mod:`argus.graph.merge_v1`):

* nodes carry ``file``, ``line``, ``module`` and ``width``;
* data-flow edges are split into ``data``, ``cond`` (the condition input of a branch) and
  ``register`` (into a register at a clock edge, q(t) to q(t+1)). A clock edge is ``posedge`` or
  ``negedge`` in the sensitivity list; the name of the clock does not matter;
* constant lookup tables (``case`` with constant entries) are one ``lut`` node;
* ``control_dep`` edges come from post-dominators (:mod:`argus.graph.pdg`): from the condition
  of a decision to every signal whose assignment depends on it, labelled ``direct`` or
  ``nested``. The Phase 1 edges are kept as ``control_dep_v1``;
* state machines are found by structure (:mod:`argus.graph.fsm_structural`); ``fsm_trans``
  edges run from next-state constants to the state register, without extra state nodes;
* edges are sorted, so the document does not depend on ``PYTHONHASHSEED``.

:func:`build_graph` runs the whole v2 front end; :func:`load_digraph` also reads 1.0 documents.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from argus.frontend.artifact import ASTArtifact
from argus.frontend.parser import parse_sources
from argus.frontend.source import SourceUnit
from argus.graph.dfg import build_dfg
from argus.graph.dfg_types import DFGResult
from argus.graph.fsm_structural import analyse_registers, transition_edges
from argus.graph.pdg import PDG, build_pdg, match_dependences, root_dependences, short_name

__all__ = [
    "EDGE_KINDS",
    "KIND",
    "SCHEMA_VERSION",
    "Digraph",
    "GEdge",
    "GNode",
    "GraphConfig",
    "build_graph",
    "digraph_from_artifact",
    "line_coverage",
    "load_digraph",
]

SCHEMA_VERSION = "2.0"
KIND = "digraph"
EDGE_KINDS = ("data", "cond", "register", "control_dep", "control_dep_v1", "fsm_trans")


@dataclass(frozen=True)
class GraphConfig:
    """Options of :func:`build_graph`.

    Attributes:
        collapse_tables_from: smallest constant lookup table that becomes one ``lut`` node;
            ``None`` keeps every table entry as nodes.
    """

    collapse_tables_from: int | None = 16


@dataclass(frozen=True)
class GNode:
    """A graph node. ``file`` indexes :attr:`Digraph.files`; ``None`` means unknown."""

    id: str
    type: str
    label: str
    termtype: tuple[str, ...] = ()
    file: int | None = None
    line: int | None = None
    line_end: int | None = None
    module: str | None = None
    width: int | None = None
    flat_line: int = field(default=0, compare=False)  # flattened line; not serialized

    def to_dict(self) -> dict[str, Any]:
        """JSON form; ``termtype`` only for signals, ``line_end`` only for tables."""
        doc: dict[str, Any] = {"id": self.id, "type": self.type, "label": self.label}
        if self.type == "signal":
            doc["termtype"] = list(self.termtype)
        doc.update(file=self.file, line=self.line)
        if self.line_end is not None:
            doc["line_end"] = self.line_end
        doc.update(module=self.module, width=self.width)
        return doc


@dataclass(frozen=True)
class GEdge:
    """A graph edge of one of :data:`EDGE_KINDS`."""

    src: str
    dst: str
    kind: str
    label: str = ""

    def to_dict(self) -> dict[str, Any]:
        """JSON form."""
        return {"src": self.src, "dst": self.dst, "kind": self.kind, "label": self.label}


@dataclass(frozen=True)
class Digraph:
    """A digraph 2.0 document."""

    top_module: str
    files: tuple[str, ...]
    nodes: tuple[GNode, ...]
    edges: tuple[GEdge, ...]

    def to_dict(self) -> dict[str, Any]:
        """The schema 2.0 JSON document."""
        return {
            "schema_version": SCHEMA_VERSION,
            "kind": KIND,
            "top_module": self.top_module,
            "files": list(self.files),
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
        }

    def save(self, path: str | Path) -> Path:
        """Write the document as compact JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), separators=(",", ":")), encoding="utf-8", newline="\n"
        )
        return path

    def location(self, node: GNode) -> str | None:
        """``file:line`` of a node, or ``None``."""
        if node.file is None or node.line is None:
            return None
        return f"{self.files[node.file]}:{node.line}"


def _dfg_edge_kind(label: str, sequential: bool) -> str:
    if sequential:
        return "register"
    return "cond" if label == "COND" else "data"


def _edge_order(edge: GEdge) -> tuple[int, str, str, str]:
    return (EDGE_KINDS.index(edge.kind), edge.src, edge.dst, edge.label)


def digraph_from_artifact(artifact: ASTArtifact, config: GraphConfig | None = None) -> Digraph:
    """Build the 2.0 digraph from a parsed design.

    Args:
        artifact: result of :func:`argus.frontend.parse_sources` (it needs a line map).
        config: graph options.

    Raises:
        ValueError: the artifact has no line map.
    """
    if artifact.line_map is None:
        raise ValueError("the artifact has no line map; build it with parse_sources()")
    config = config or GraphConfig()
    dfg = build_dfg(
        artifact.ast, artifact.top_module, collapse_tables_from=config.collapse_tables_from
    )
    pdg = build_pdg(artifact.ast)
    control = match_dependences(dfg, pdg, artifact.module_at)
    nodes = _place_nodes(dfg, artifact, control.branch_lines)
    registers = _register_nodes(dfg, pdg, artifact)
    edges = [
        GEdge(
            e.src,
            e.dst,
            _dfg_edge_kind(e.label, e.sequential or (e.label == "assign" and e.dst in registers)),
            e.label,
        )
        for e in dfg.edges
    ]
    transitions = transition_edges(analyse_registers(nodes, edges))
    edges += [GEdge(src, dst, "control_dep", label) for src, dst, label in control.edges]
    edges += [GEdge(src, dst, "control_dep_v1") for src, dst in root_dependences(dfg)]
    edges += [GEdge(src, dst, "fsm_trans", label) for src, dst, label in transitions]
    return Digraph(
        top_module=artifact.top_module,
        files=artifact.line_map.files,
        nodes=tuple(nodes),
        edges=tuple(sorted(edges, key=_edge_order)),
    )


def _register_nodes(dfg: DFGResult, pdg: PDG, artifact: ASTArtifact) -> set[str]:
    """Signals assigned at a clock edge, whatever the clock is called.

    The ``_rn<n>_x`` copies of blocking assignments are values within the block, not registers.
    """
    registers = pdg.registers()
    return {
        n.id
        for n in dfg.nodes
        if n.type == "signal"
        and short_name(n) == n.label
        and (artifact.module_at(n.line), n.label) in registers
    }


def _place_nodes(
    dfg: DFGResult, artifact: ASTArtifact, branch_lines: Mapping[str, int]
) -> list[GNode]:
    """Map flattened lines to files; ``branch_lines`` overrides the line of some branches."""
    line_map = artifact.line_map
    assert line_map is not None
    module_cache: dict[int, str | None] = {}
    nodes = []
    for n in dfg.nodes:
        line = branch_lines.get(n.id, n.line)
        if line not in module_cache:
            module_cache[line] = artifact.module_at(line)
        place = line_map.index(line)
        end = line_map.index(n.line_end) if n.line_end else None
        nodes.append(
            GNode(
                id=n.id,
                type=n.type,
                label=n.label,
                termtype=n.termtype,
                file=place[0] if place else None,
                line=place[1] if place else None,
                line_end=end[1] if end and place and end[0] == place[0] else None,
                module=module_cache[line],
                width=n.width,
                flat_line=line,
            )
        )
    return nodes


def build_graph(
    sources: ASTArtifact | SourceUnit | str | Path | Iterable[str | Path] | Mapping[str, str],
    top_module: str | None = None,
    *,
    include_dirs: Iterable[str | Path] = (),
    config: GraphConfig | None = None,
) -> Digraph:
    """Verilog sources (or a parsed artifact) to digraph 2.0.

    Args:
        sources: a parsed artifact, or anything :func:`argus.frontend.parse_sources` accepts.
        top_module: top module name; auto-detected when ``None``. Ignored for an artifact.
        include_dirs: directories searched for included files.
        config: graph options.
    """
    if not isinstance(sources, ASTArtifact):
        sources = parse_sources(sources, top_module, include_dirs=include_dirs)
    return digraph_from_artifact(sources, config)


def load_digraph(path: str | Path) -> Digraph:
    """Read a digraph JSON file, schema 2.0 or 1.0.

    A 1.0 document has no lines, files or widths, and its ``dataflow`` edges do not say which
    are clocked: they become ``data`` or ``cond``; its ``control_dep`` edges (root signal to
    assigned signal) become ``control_dep_v1``.

    Raises:
        ValueError: the file is not a digraph or has an unknown schema version.
    """
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or doc.get("kind") != KIND:
        raise ValueError(f"{path}: not a digraph document")
    version = doc.get("schema_version")
    if version not in ("1.0", SCHEMA_VERSION):
        raise ValueError(f"{path}: unsupported digraph schema {version!r}")
    nodes = tuple(
        GNode(
            id=n["id"],
            type=n["type"],
            label=n["label"],
            termtype=tuple(n.get("termtype", ())),
            file=n.get("file"),
            line=n.get("line"),
            line_end=n.get("line_end"),
            module=n.get("module"),
            width=n.get("width"),
        )
        for n in doc["nodes"]
    )
    edges = []
    for e in doc["edges"]:
        kind = e["kind"]
        if version == "1.0" and kind == "dataflow":
            kind = _dfg_edge_kind(e["label"], sequential=False)
        elif version == "1.0" and kind == "control_dep":
            kind = "control_dep_v1"
        edges.append(GEdge(e["src"], e["dst"], kind, e.get("label", "")))
    return Digraph(doc["top_module"], tuple(doc.get("files", ())), nodes, tuple(edges))


def line_coverage(graph: Digraph) -> dict[str, dict[str, int]]:
    """Count nodes and nodes with a line, per node type.

    Returns:
        ``{type: {"nodes": n, "with_line": m}}``.
    """
    out: dict[str, dict[str, int]] = {}
    for node in graph.nodes:
        row = out.setdefault(node.type, {"nodes": 0, "with_line": 0})
        row["nodes"] += 1
        row["with_line"] += node.line is not None
    return dict(sorted(out.items()))
