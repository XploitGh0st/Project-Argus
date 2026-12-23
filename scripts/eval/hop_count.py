"""Hop count from trigger to payload in Trust-Hub Trojans, without and with control_dep (WP5).

For every benchmark with a clean and an infected version, on the graph of the infected one:

* **trigger**: the Trojan nodes with the highest ``rarity2_true`` (the condition that random
  inputs satisfy least often). A benchmark whose rarest Trojan condition has P(true) >= 1/2 has
  no trigger (always-on Trojan, or a trigger outside the Trojan lines); it is listed but not
  summarized.
* **payload targets**: the host signals whose driving expression contains a Trojan node and that
  the trigger reaches. If there are none (the Trojan leaks through its own signals), the last
  Trojan signals behind the trigger: those that feed no Trojan signal except themselves and each
  other.
* **hops**: edges on the shortest directed path from a trigger node to the nearest payload
  target, over ``data``, ``cond`` and ``register`` edges ("plain"), and with ``control_dep`` or
  ``control_dep_v1`` edges added. ``null``: no path.

Trojan nodes come from the line labels of :mod:`argus.labels.diff`. Writes
``results/hop_count.json``. Run it in the repository root, after downloading Trust-Hub.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import deque
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from argus.features.rarity import RARITY_COLUMNS, rarity_matrix
from argus.features.structural import GraphIndex
from argus.graph.digraph import Digraph
from argus.labels.diff import node_labels, trusthub_trojan_lines
from argus.trusthub import GRAPH_VERSION, Benchmark, build_cached, load_benchmarks

PLAIN = ("data", "cond", "register")
SETTINGS = {
    "plain": PLAIN,
    "control_dep_v1": (*PLAIN, "control_dep_v1"),
    "control_dep": (*PLAIN, "control_dep"),
}


def hops(graph: Digraph, kinds: Sequence[str], sources: Iterable[str]) -> dict[str, int]:
    """Shortest directed distance from any source to every node it reaches."""
    successors: dict[str, list[str]] = {}
    for edge in graph.edges:
        if edge.kind in kinds:
            successors.setdefault(edge.src, []).append(edge.dst)
    distance = dict.fromkeys(sources, 0)
    queue = deque(distance)
    while queue:
        node = queue.popleft()
        for target in successors.get(node, ()):
            if target not in distance:
                distance[target] = distance[node] + 1
                queue.append(target)
    return distance


def signal_graph(graph: Digraph) -> nx.DiGraph:
    """Signals only; an edge means that the driver of the target contains the source."""
    signals = {n.id for n in graph.nodes if n.type == "signal"}
    successors: dict[str, list[str]] = {}
    for edge in graph.edges:
        if edge.kind in PLAIN:
            successors.setdefault(edge.src, []).append(edge.dst)
    out = nx.DiGraph()
    out.add_nodes_from(signals)
    for signal in signals:
        stack = list(successors.get(signal, ()))
        while stack:  # expressions are trees, so this ends
            node = stack.pop()
            if node in signals:
                out.add_edge(signal, node)
            else:
                stack.extend(successors.get(node, ()))
    return out


def payload_targets(graph: Digraph, trojan: set[str], reached: set[str]) -> tuple[list[str], str]:
    """Signals the Trojan acts on, and whether they are ``host`` or ``trojan`` signals.

    Args:
        graph: the infected design.
        trojan: ids of the Trojan nodes.
        reached: nodes that the trigger reaches in the plain graph.
    """
    signals = signal_graph(graph)
    successors: dict[str, list[str]] = {}
    for edge in graph.edges:
        if edge.kind in PLAIN:
            successors.setdefault(edge.src, []).append(edge.dst)
    changed: set[str] = set()
    for start in trojan:
        stack = list(successors.get(start, ()))
        while stack:
            node = stack.pop()
            if node in signals:
                changed.add(node)
            else:
                stack.extend(successors.get(node, ()))
    host = (changed - trojan) & reached
    if host:
        return sorted(host), "host"
    own = signals.subgraph(trojan & reached & set(signals))
    ends = [
        component
        for component in nx.strongly_connected_components(own)
        if all(target in component for node in component for target in own.succ[node])
    ]
    return sorted(set().union(*ends)), "trojan"


def measure(benchmark: Benchmark) -> dict[str, Any]:
    """The hop counts of one benchmark."""
    assert benchmark.infected_dir is not None
    graph, _ = build_cached(benchmark.infected_dir)
    labels = node_labels(graph, trusthub_trojan_lines(benchmark))
    trojan = {n.id for n, label in zip(graph.nodes, labels, strict=True) if label == 1}
    rarity = rarity_matrix(GraphIndex(graph))[:, RARITY_COLUMNS.index("rarity2_true")]
    rarity = np.where(labels == 1, rarity, 0.0)
    rarest = float(rarity.max(initial=0.0))
    row: dict[str, Any] = {
        "id": benchmark.id,
        "family": benchmark.family,
        "trojan_nodes": len(trojan),
        "trigger_bits": round(rarest * 64, 2),
        "has_trigger": rarest * 64 > 1,
    }
    if not row["has_trigger"]:
        return row
    trigger = [n for n, r in zip(graph.nodes, rarity, strict=True) if r >= rarest - 1e-6]
    sources = [n.id for n in trigger]
    targets, kind = payload_targets(graph, trojan, set(hops(graph, PLAIN, sources)) - {*sources})
    row.update(
        trigger=sorted({loc for n in trigger if (loc := graph.location(n))}),
        targets=len(targets),
        target_kind=kind,
    )
    for name, kinds in SETTINGS.items():
        distance = hops(graph, kinds, sources)
        reached = [distance[t] for t in targets if distance.get(t)]
        row[name] = {
            "nearest": min(reached, default=None),
            "median": statistics.median(reached) if reached else None,
            "targets_reached": len(reached),
        }
    return row


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Medians over the benchmarks in which the plain graph has a path."""
    triggered = [r for r in rows if r["has_trigger"]]
    connected = [r for r in triggered if r["plain"]["nearest"] is not None]
    out: dict[str, Any] = {
        "benchmarks": len(rows),
        "with_trigger": len(triggered),
        "with_path_in_plain_graph": len(connected),
    }
    for name in SETTINGS:
        nearest = [r[name]["nearest"] for r in connected]
        out[name] = {
            "median_nearest": statistics.median(nearest) if nearest else None,
            "mean_nearest": round(statistics.mean(nearest), 3) if nearest else None,
            "max_nearest": max(nearest, default=None),
            "shorter_than_plain": sum(
                r[name]["nearest"] < r["plain"]["nearest"] for r in connected
            ),
        }
    return out


def main() -> None:
    """Measure all benchmarks, print a table and write the results file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--data", type=Path, default=Path("data/trusthub"))
    parser.add_argument("-o", "--output", type=Path, default=Path("results/hop_count.json"))
    args = parser.parse_args()
    rows = []
    for benchmark in load_benchmarks(args.data):
        if benchmark.clean_dir is None or benchmark.infected_dir is None:
            continue
        row = measure(benchmark)
        rows.append(row)
        found = {k: row[k]["nearest"] for k in SETTINGS if k in row}
        print(f"{row['id']:16s} trigger {row['trigger_bits']:5.1f} bits  {found}", flush=True)
    doc = {"graph_version": GRAPH_VERSION, "summary": summarize(rows), "benchmarks": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(doc["summary"], indent=1))


if __name__ == "__main__":
    main()
