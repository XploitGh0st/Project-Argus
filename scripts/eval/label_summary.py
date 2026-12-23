"""Compare the exact source-diff labels with the Phase 1 WL-3 labels on Trust-Hub (WP2).

For every benchmark with a clean and an infected version whose graphs build: number of Trojan
lines, positive nodes under both labelings, and the check that a clean design against itself has
none. Writes ``results/labels_summary.json`` and prints a Markdown table. Run from the
repository root; graphs come from ``.cache/graphs`` or are built.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from argus.cache import atomic_write_text
from argus.dataset import code_lines
from argus.labels.diff import diff_lines, node_labels, trusthub_trojan_lines, wl_node_labels
from argus.trusthub import GRAPH_VERSION, Benchmark, build_cached, design_files, load_benchmarks

COUNTS = (
    "nodes",
    "signal_nodes",
    "positives_diff",
    "positives_diff_signals",
    "positives_wl",
    "positives_wl_signals",
    "positives_both",
    "code_lines",
    "trojan_lines",
    "trojan_lines_with_node",
    "trojan_lines_before_overrides",
    "self_positives_diff",
    "self_trojan_lines",
    "self_positives_wl",
)


def summarize(benchmark: Benchmark) -> dict[str, Any]:
    """The counts of one clean/infected pair."""
    row: dict[str, Any] = {"id": benchmark.id, "family": benchmark.family}
    assert benchmark.clean_dir is not None and benchmark.infected_dir is not None
    try:
        clean, _ = build_cached(benchmark.clean_dir)
        infected, _ = build_cached(benchmark.infected_dir)
    except Exception as exc:  # noqa: BLE001 - the summary records every failed build
        return {**row, "error": f"{type(exc).__name__}: {exc}"[:300]}
    clean_files = design_files(benchmark.clean_dir)
    lines = trusthub_trojan_lines(benchmark)
    before = trusthub_trojan_lines(benchmark, overrides_path=None)
    diff = node_labels(infected, lines, clean)
    wl = wl_node_labels(clean, infected)
    signal = np.array([n.type == "signal" for n in infected.nodes])
    placed = {(infected.files[n.file], n.line) for n in infected.nodes if n.file is not None}
    self_lines = diff_lines(clean_files, clean_files)
    counts = {
        "nodes": len(infected.nodes),
        "signal_nodes": signal.sum(),
        "positives_diff": diff.sum(),
        "positives_diff_signals": diff[signal].sum(),
        "positives_wl": wl.sum(),
        "positives_wl_signals": wl[signal].sum(),
        "positives_both": (diff & wl).sum(),
        "code_lines": len(code_lines(design_files(benchmark.infected_dir))),
        "trojan_lines": sum(map(len, lines.values())),
        "trojan_lines_with_node": sum((f, n) in placed for f, ns in lines.items() for n in ns),
        "trojan_lines_before_overrides": sum(map(len, before.values())),
        "self_positives_diff": node_labels(clean, self_lines, clean).sum(),
        "self_trojan_lines": sum(map(len, self_lines.values())),
        "self_positives_wl": wl_node_labels(clean, clean).sum(),
    }
    return {**row, **{name: int(counts[name]) for name in COUNTS}}


def with_shares(row: dict[str, Any]) -> dict[str, Any]:
    """Add the positive shares of both labelings."""
    return {
        **row,
        "share_diff": round(row["positives_diff"] / row["nodes"], 6),
        "share_wl": round(row["positives_wl"] / row["nodes"], 6),
    }


def total(name: str, rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Sum the counts of several designs."""
    rows = list(rows)
    sums = {c: sum(r[c] for r in rows) for c in COUNTS}
    return with_shares({"id": name, "designs": len(rows), **sums})


def markdown(rows: Iterable[dict[str, Any]]) -> str:
    """The table for the paper: positives per design under both labelings."""
    out = [
        "| Design | Nodes | Code lines | Trojan lines | Positives (diff) | Positives (WL-3) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        out.append(
            f"| {r['id']} | {r['nodes']} | {r['code_lines']} | {r['trojan_lines']} "
            f"| {r['positives_diff']} ({r['share_diff']:.2%}) "
            f"| {r['positives_wl']} ({r['share_wl']:.2%}) |"
        )
    return "\n".join(out)


def main() -> int:
    """Run the comparison; exit code 1 if a clean design has positives against itself."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", default="data/trusthub")
    parser.add_argument("--output", default="results/labels_summary.json")
    parser.add_argument("--jobs", type=int, default=2, help="worker processes (default: 2)")
    args = parser.parse_args()

    pairs = [b for b in load_benchmarks(args.data_dir) if b.clean_dir and b.infected_dir]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(summarize, pairs))
    failed = [r for r in rows if "error" in r]
    built = [with_shares(r) for r in rows if "error" not in r]
    families: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in built:
        families[row["family"]].append(row)
    totals = [total(name, members) for name, members in families.items()]
    overall = total("all", built)
    self_check = all(
        r["self_positives_diff"] == r["self_trojan_lines"] == r["self_positives_wl"] == 0
        for r in built
    )
    doc = {
        "graph_version": GRAPH_VERSION,
        "pairs": len(pairs),
        "pairs_built": len(built),
        "failed": failed,
        "clean_vs_clean_zero": self_check,
        "overall": overall,
        "families": totals,
        "designs": built,
    }
    atomic_write_text(Path(args.output), json.dumps(doc, indent=1) + "\n")
    print(markdown([*built, *totals, overall]))
    print(f"\n{len(built)} of {len(pairs)} pairs; clean vs. clean has 0 positives: {self_check}")
    return 0 if built and self_check and not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
