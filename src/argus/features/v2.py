"""Node features of a digraph 2.0, and the Phase 1 features computed from the same graph.

:func:`legacy_matrix` gives the 62 Phase 1 columns (:mod:`argus.features.legacy`), unchanged and
with their bugs, for a graph that is translated to schema 1.0 first: ``data``, ``cond`` and
``register`` edges become ``dataflow``, ``control_dep_v1`` becomes ``control_dep``, and the other
kinds are left out. Phase 1 also added state nodes for registers with a state-like name; they
need the AST and are missing here, which only matters for designs that contain such a machine.

:func:`node_matrix` gives the v2 columns:

* the Phase 1 columns without their ``control_dep`` part, with four repairs: ``termtype_*`` is
  one-hot per declared kind (Phase 1 put every signal in ``termtype_other``, finding F10);
  ``dist_from_input`` and ``dist_to_output`` measure the distance to the ports of the top module
  (they were 99 for every node, because no port was recognized); the percentiles give equal
  values equal ranks (ties used to be ranked by node order); and the node types that Phase 1 had
  no column for have one;
* ``rarity2_*`` (:mod:`argus.features.rarity`);
* ``struct_*`` (:mod:`argus.features.structural`);
* ``cdep_v1_*`` and ``cdep_v2_*``, derived from ``control_dep_v1`` and ``control_dep`` edges.

Every column that depends on a control-dependence edge has ``cdep`` in its name, and no other
column does. Feature groups can therefore be dropped by name.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
from scipy.stats import rankdata

from argus.features.legacy import FEATURE_COLUMNS, TERMTYPE_LIST, node_features
from argus.features.rarity import RARITY_COLUMNS, rarity_matrix
from argus.features.structural import STRUCTURAL_COLUMNS, GraphIndex, structural_matrix
from argus.graph.digraph import Digraph

__all__ = ["NODE_COLUMNS", "legacy_matrix", "node_matrix"]

FloatArray = npt.NDArray[np.float32]

_DATAFLOW = ("data", "cond", "register")
_UNREACHED = 99.0  # Phase 1's value for "no path"
_EXTRA_TYPES = ("concat", "partselect", "pointer", "lut")  # types without a Phase 1 column

#: Phase 1 columns that node_matrix keeps under their old name. The control-dependence degrees
#: move to ``cdep_v1_*``; ``rarity_up_ctrl`` is replaced by ``rarity_up`` (data flow only).
_DROPPED = {"deg_in_ctrl", "deg_out_ctrl", "log_deg_in_ctrl", "log_deg_out_ctrl"}
_RENAMED = {"rarity_up_ctrl": "rarity_up", "pct_rarity_up_ctrl": "pct_rarity_up"}
_KEPT = [c for c in FEATURE_COLUMNS if c not in _DROPPED]

_CDEP_COLUMNS = tuple(
    f"cdep_{version}_{name}"
    for version in ("v1", "v2")
    for name in ("in", "out", "rarity_up", "pct_rarity_up")
) + ("cdep_v2_rarity2",)

NODE_COLUMNS: tuple[str, ...] = (
    *(_RENAMED.get(c, c) for c in _KEPT),
    *(f"type_{t}" for t in _EXTRA_TYPES),
    *RARITY_COLUMNS,
    *STRUCTURAL_COLUMNS,
    *_CDEP_COLUMNS,
)


def _document_1_0(graph: Digraph, kinds: dict[str, str]) -> dict[str, list[dict[str, Any]]]:
    """The parts of a schema 1.0 document that ``node_features`` reads."""
    nodes: list[dict[str, Any]] = []
    for n in graph.nodes:
        node: dict[str, Any] = {"id": n.id, "type": n.type, "label": n.label}
        if n.type == "signal":
            node["termtype"] = list(n.termtype)
        nodes.append(node)
    edges = [
        {"src": e.src, "dst": e.dst, "kind": kinds[e.kind]} for e in graph.edges if e.kind in kinds
    ]
    return {"nodes": nodes, "edges": edges}


def legacy_matrix(graph: Digraph) -> tuple[FloatArray, list[str]]:
    """The 62 Phase 1 features of every node, in the order of ``graph.nodes``."""
    kinds = {**dict.fromkeys(_DATAFLOW, "dataflow"), "control_dep_v1": "control_dep"}
    matrix, columns, _ = node_features(_document_1_0(graph, kinds))
    return matrix, columns


def _percentile(values: npt.NDArray[Any]) -> FloatArray:
    return (rankdata(values, method="average") / max(len(values), 1)).astype(np.float32)


def _distances(sources: list[int], start: Any, end: Any, size: int) -> FloatArray:
    """Edges on the shortest path from any of ``sources`` along ``start -> end``."""
    distance = np.full(size, _UNREACHED, dtype=np.float32)
    if not sources:
        return distance
    step = sp.csr_matrix((np.ones(len(start), dtype=np.int32), (end, start)), (size, size))
    frontier = np.zeros(size, dtype=np.int32)
    frontier[sources] = 1
    seen = frontier.astype(bool)
    distance[seen] = 0
    hops = 0
    while frontier.any() and hops < _UNREACHED - 1:
        hops += 1
        reached = (step @ frontier > 0) & ~seen
        distance[reached] = hops
        seen |= reached
        frontier = reached.astype(np.int32)
    return distance


def _top_ports(graph: Digraph, termtype: str) -> list[int]:
    """Ports of the top module; ports of instances are inner nets."""
    prefix = f"{graph.top_module}."
    return [
        i
        for i, n in enumerate(graph.nodes)
        if n.type == "signal"
        and termtype in n.termtype
        and n.id.startswith(prefix)
        and "." not in n.id[len(prefix) :]
    ]


def _rarity_up(index: GraphIndex, own: FloatArray, *kinds: str) -> FloatArray:
    """Phase 1's rarity sum over the three hops before a node, over the given edge kinds."""
    sources, targets = index.pairs(*kinds)
    back = sp.csr_matrix(
        (np.ones(len(sources), dtype=np.float32), (targets, sources)), (index.size, index.size)
    )
    total = step = own
    for _ in range(3):
        step = back @ step
        total = total + step
    return total.astype(np.float32)


def _repaired_legacy(index: GraphIndex) -> dict[str, FloatArray]:
    """Phase 1 columns without control dependence, with the repairs of the module docstring."""
    graph = index.graph
    kinds = {**dict.fromkeys(_DATAFLOW, "dataflow"), "fsm_trans": "fsm_trans"}
    matrix, names, _ = node_features(_document_1_0(graph, kinds))
    columns: dict[str, FloatArray] = {name: matrix[:, i] for i, name in enumerate(names)}

    declared = [{t.lower() for t in n.termtype} for n in graph.nodes]
    named = set(TERMTYPE_LIST) - {"other"}
    for kind in named:
        columns[f"termtype_{kind}"] = np.array([kind in d for d in declared], dtype=np.float32)
    columns["termtype_other"] = np.array([bool(d - named) for d in declared], dtype=np.float32)

    start, end = index.pairs(*_DATAFLOW)
    columns["dist_from_input"] = _distances(_top_ports(graph, "Input"), start, end, index.size)
    columns["dist_to_output"] = _distances(_top_ports(graph, "Output"), end, start, index.size)

    columns["pct_in_deg"] = _percentile(columns["deg_in_total"])
    columns["pct_out_deg"] = _percentile(columns["deg_out_total"])
    columns["pct_rarity_up_ctrl"] = _percentile(columns["rarity_up_ctrl"])
    return columns


def _control_columns(index: GraphIndex, own: FloatArray, condition_rarity: FloatArray) -> Any:
    """The ``cdep_*`` columns, in the order of ``_CDEP_COLUMNS``."""
    out: list[FloatArray] = []
    for kind in ("control_dep_v1", "control_dep"):
        incoming, outgoing = index.degrees(kind)
        rarity_up = _rarity_up(index, own, *_DATAFLOW, kind)
        out += [np.log1p(incoming), np.log1p(outgoing), np.log1p(rarity_up), _percentile(rarity_up)]
    rarest = np.zeros(index.size, dtype=np.float32)
    sources, targets = index.pairs("control_dep")
    np.maximum.at(rarest, targets, condition_rarity[sources])
    return [*out, rarest]


def node_matrix(graph: Digraph) -> tuple[FloatArray, list[str]]:
    """The v2 features (:data:`NODE_COLUMNS`) of every node, in the order of ``graph.nodes``."""
    if not graph.nodes:
        return np.zeros((0, len(NODE_COLUMNS)), dtype=np.float32), list(NODE_COLUMNS)
    index = GraphIndex(graph)
    legacy = _repaired_legacy(index)
    types = np.array([n.type for n in graph.nodes])
    rare = rarity_matrix(index)
    matrix = np.column_stack(
        [
            *(legacy[c] for c in _KEPT),
            *(types == t for t in _EXTRA_TYPES),
            rare,
            structural_matrix(index),
            *_control_columns(index, legacy["rarity_self"], rare[:, 0]),
        ]
    ).astype(np.float32)
    return matrix, list(NODE_COLUMNS)
