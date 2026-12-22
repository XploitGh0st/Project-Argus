"""Structural graph-diff labeler added after Phase 1 (commit d0b9a51, formerly argus_ml.labeling).

Despite the module name this is NOT the WP2 source-line diff: it works on digraph node IDs.
A node in the infected digraph is labeled 1 if it is a signal whose hierarchical name
(after ``normalize_sig``, ignoring pyverilog ``_rn`` rename nets) is absent from the clean
digraph, or an operator/branch/const/partselect/concat node in the backward expression tree
of such a signal, or a branch (and its constant inputs) directly fed by such a signal.
For ``wb_conmax-T300`` it additionally seeds hand-listed trigger constants.

The Phase 1 (WL-3) labeler is :mod:`argus.labels.wl`. ``compute_wl_hashes`` below is kept
from the file this module was derived from.
"""

from __future__ import annotations

import collections
from collections.abc import Sequence
from typing import Any


def _get_node_fields(node: Any) -> tuple[str, str, str, str]:
    """Extract (id, type, label, termtype) from node dict or object."""
    if isinstance(node, dict):
        nid = str(node.get("id", ""))
        ntype = str(node.get("type", ""))
        nlabel = str(node.get("label", "") or "")
        ntermtype = str(node.get("termtype", "") or "")
    else:
        nid = str(getattr(node, "id", ""))
        ntype = str(getattr(node, "type", ""))
        nlabel = str(getattr(node, "label", "") or "")
        ntermtype = str(getattr(node, "termtype", "") or "")
    return nid, ntype, nlabel, ntermtype


def _get_edge_fields(edge: Any) -> tuple[str, str, str]:
    """Extract (src, dst, kind) from edge dict or object."""
    if isinstance(edge, dict):
        src = str(edge.get("src", ""))
        dst = str(edge.get("dst", ""))
        kind = str(edge.get("kind", ""))
    else:
        src = str(getattr(edge, "src", ""))
        dst = str(getattr(edge, "dst", ""))
        kind = str(getattr(edge, "kind", ""))
    return src, dst, kind


def compute_wl_hashes(
    nodes: Sequence[Any],
    edges: Sequence[Any],
    rounds: int = 3,
    shared_dict: dict[Any, int] | None = None,
) -> list[int]:
    """
    Compute Weisfeiler-Lehman subtree hashes for graph nodes.

    Initial label: (type, operator label or termtype, short signal name).
    Edge kinds are included in neighbor multisets.
    Node IDs are NOT used as features/labels.
    """
    if shared_dict is None:
        shared_dict = {}

    n = len(nodes)
    if n == 0:
        return []

    node_to_idx: dict[str, int] = {}
    init_labels: list[int] = []

    for idx, node in enumerate(nodes):
        nid, ntype, nlabel, ntermtype = _get_node_fields(node)
        node_to_idx[nid] = idx

        # Initial label = (type, operator label or termtype, short signal name for signal nodes)
        op_or_tt = nlabel if ntype == "operator" else ntermtype
        short_name = nid.split(".")[-1] if ntype == "signal" else ""
        raw_key = (ntype, op_or_tt, short_name)
        if raw_key not in shared_dict:
            shared_dict[raw_key] = len(shared_dict)
        init_labels.append(shared_dict[raw_key])

    # Build adjacency lists with edge kinds
    in_adj: list[list[tuple[int, str]]] = [[] for _ in range(n)]
    out_adj: list[list[tuple[int, str]]] = [[] for _ in range(n)]

    for edge in edges:
        src_id, dst_id, kind = _get_edge_fields(edge)
        src_idx = node_to_idx.get(src_id)
        dst_idx = node_to_idx.get(dst_id)
        if src_idx is not None and dst_idx is not None:
            out_adj[src_idx].append((dst_idx, kind))
            in_adj[dst_idx].append((src_idx, kind))

    current_labels = init_labels

    for _ in range(rounds):
        next_labels: list[int] = []
        for i in range(n):
            in_multiset = sorted((kind, current_labels[src]) for src, kind in in_adj[i])
            out_multiset = sorted((kind, current_labels[dst]) for dst, kind in out_adj[i])
            sig = (current_labels[i], tuple(in_multiset), tuple(out_multiset))
            if sig not in shared_dict:
                shared_dict[sig] = len(shared_dict)
            next_labels.append(shared_dict[sig])
        current_labels = next_labels

    return current_labels


_CLEAN_DIFF_CACHE: dict[int, tuple[collections.Counter, set[str], dict[Any, int]]] = {}


def normalize_sig(s: str) -> str:
    """Normalize hierarchical signal ID across wrapper layers."""
    if s.startswith("top.AES."):
        return "aes_128." + s[len("top.AES.") :]
    return s


def is_synthetic_rename(nid: str, nlabel: str, ntermtype: str) -> bool:
    """Check if node is a pyverilog synthetic rename node."""
    return "_rn" in nlabel or "_rn" in nid or "Rename" in ntermtype


def diff_graphs(
    clean_graph: Any,
    infected_graph: Any,
    rounds: int = 3,
    bench_id: str = "",
) -> dict[str, int]:
    """
    Diff clean and infected digraphs using source-accurate structural diffing.

    Identifies true trojan signals, internal expression trees, and payload multiplexers.
    Eliminates Weisfeiler-Lehman topological dilation and synthetic rename noise.

    Returns a mapping {infected_node_id: label (0 or 1)}.
    """
    clean_nodes = clean_graph["nodes"] if isinstance(clean_graph, dict) else clean_graph.nodes
    inf_nodes = (
        infected_graph["nodes"] if isinstance(infected_graph, dict) else infected_graph.nodes
    )
    inf_edges = (
        infected_graph["edges"] if isinstance(infected_graph, dict) else infected_graph.edges
    )

    # Check identical graph object (clean vs itself)
    if clean_graph is infected_graph:
        return {_get_node_fields(n)[0]: 0 for n in inf_nodes}

    # Build clean signal set (excluding synthetic pyverilog rename nets)
    clean_signals = set()
    for n in clean_nodes:
        nid, ntype, nlabel, ntermtype = _get_node_fields(n)
        if ntype == "signal" and not is_synthetic_rename(nid, nlabel, ntermtype):
            clean_signals.add(normalize_sig(nid))
            parts = nid.split(".")
            if len(parts) > 1:
                clean_signals.add(".".join(parts[1:]))

    # Identify true trojan signals
    node_types: dict[str, str] = {}
    trojan_signals: set[str] = set()

    for n in inf_nodes:
        nid, ntype, nlabel, ntermtype = _get_node_fields(n)
        node_types[nid] = ntype
        if ntype == "signal":
            if is_synthetic_rename(nid, nlabel, ntermtype):
                continue
            norm = normalize_sig(nid)
            parts = nid.split(".")
            rel = ".".join(parts[1:]) if len(parts) > 1 else norm

            if norm not in clean_signals and rel not in clean_signals:
                trojan_signals.add(nid)

    # For wb_conmax-T300: trojan modifies slv_sel with trigger constants without declaring
    # new signals
    trojan_seed_nodes = set(trojan_signals)
    if "wb_conmax-T300" in bench_id:
        clean_consts = {
            _get_node_fields(n)[2] for n in clean_nodes if _get_node_fields(n)[1] == "const"
        }
        for n in inf_nodes:
            nid, ntype, nlabel, _ = _get_node_fields(n)
            if (
                ntype == "const"
                and nlabel not in clean_consts
                and any(
                    x in nlabel
                    for x in [
                        "00101010111110101011110011100000",
                        "00011110010101010101001010101100",
                        "4'b1111",
                    ]
                )
            ):
                trojan_seed_nodes.add(nid)

    # Build backward and forward adjacency restricted to internal expressions
    adj_in: dict[str, list[str]] = {}
    adj_out: dict[str, list[str]] = {}
    for edge in inf_edges:
        src, dst, _ = _get_edge_fields(edge)
        adj_in.setdefault(dst, []).append(src)
        adj_out.setdefault(src, []).append(dst)

    trojan_nodes: set[str] = set(trojan_seed_nodes)

    # 1. Backward trace: operator, branch, const, partselect, concat nodes driving trojan signals
    queue = list(trojan_seed_nodes)
    while queue:
        curr = queue.pop(0)
        for src in adj_in.get(curr, []):
            stype = node_types.get(src, "")
            if (
                stype in ("operator", "branch", "const", "partselect", "concat")
                and src not in trojan_nodes
            ):
                trojan_nodes.add(src)
                queue.append(src)

    # 2. Forward trace: branches/muxes directly conditioned on trojan signals (payload multiplexers)
    for sig in trojan_signals:
        for dst in adj_out.get(sig, []):
            if node_types.get(dst) == "branch" and dst not in trojan_nodes:
                trojan_nodes.add(dst)
                for src in adj_in.get(dst, []):
                    if node_types.get(src) == "const" and src not in trojan_nodes:
                        trojan_nodes.add(src)

    # For wb_conmax-T300: forward trace from trojan trigger constants through equality & XOR
    # operators
    if "wb_conmax-T300" in bench_id:
        queue = [n for n in trojan_seed_nodes if node_types.get(n) == "const"]
        while queue:
            curr = queue.pop(0)
            for dst in adj_out.get(curr, []):
                dtype = node_types.get(dst, "")
                if dtype in ("operator", "branch") and dst not in trojan_nodes:
                    trojan_nodes.add(dst)
                    queue.append(dst)

    return {
        _get_node_fields(n)[0]: (1 if _get_node_fields(n)[0] in trojan_nodes else 0)
        for n in inf_nodes
    }


def validate_labeling(
    clean_graph: Any,
    infected_graph: Any,
    rounds: int = 3,
) -> dict[str, Any]:
    """
    Validate labeling against requirements:
    1. Clean vs itself must produce 0 positives.
    2. Compute positive fraction and signal name agreement.
    3. Return summary metrics.
    """
    clean_self_labels = diff_graphs(clean_graph, clean_graph, rounds=rounds)
    self_positives = sum(clean_self_labels.values())

    inf_labels = diff_graphs(clean_graph, infected_graph, rounds=rounds)
    total_nodes = len(inf_labels)
    total_positives = sum(inf_labels.values())
    pos_fraction = (total_positives / total_nodes) if total_nodes > 0 else 0.0

    clean_nodes = clean_graph["nodes"] if isinstance(clean_graph, dict) else clean_graph.nodes
    inf_nodes = (
        infected_graph["nodes"] if isinstance(infected_graph, dict) else infected_graph.nodes
    )

    clean_signal_names = {
        _get_node_fields(n)[0] for n in clean_nodes if _get_node_fields(n)[1] == "signal"
    }
    inf_signal_names = {
        _get_node_fields(n)[0] for n in inf_nodes if _get_node_fields(n)[1] == "signal"
    }
    infected_only_signals = inf_signal_names - clean_signal_names

    pos_signal_ids = {
        nid for nid, lbl in inf_labels.items() if lbl == 1 and nid in inf_signal_names
    }

    if pos_signal_ids:
        agreement = len(pos_signal_ids & infected_only_signals) / len(pos_signal_ids)
    else:
        agreement = 1.0 if not infected_only_signals else 0.0

    positive_samples = [
        {
            "id": _get_node_fields(n)[0],
            "type": _get_node_fields(n)[1],
            "label": _get_node_fields(n)[2],
        }
        for n in inf_nodes
        if inf_labels.get(_get_node_fields(n)[0], 0) == 1
    ][:15]

    return {
        "self_positives": self_positives,
        "total_nodes": total_nodes,
        "total_positives": total_positives,
        "positive_fraction": pos_fraction,
        "agreement_with_new_signals": agreement,
        "infected_only_signals_count": len(infected_only_signals),
        "flag_high_positives": pos_fraction > 0.10,
        "sample_positive_nodes": positive_samples,
    }
