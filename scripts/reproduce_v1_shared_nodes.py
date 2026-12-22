#!/usr/bin/env python3
"""Re-run the Phase 1 LOFO evaluation on the nodes the Phase 1 graphs had ("shared nodes only").

    PYTHONHASHSEED=0 python scripts/reproduce_v1_shared_nodes.py     # after make reproduce-v1

The committed graph builder adds isolated `signal` nodes (wires that `_add_implicit_wires`
declares by mistake, e.g. for instance names) that most Phase 1 AES graphs and the Phase 1
wb_conmax graphs did not have (CHANGELOG.md, WP0 "Known issues"). This script runs the unchanged
`scripts/v1/evaluate_lofo.py` on the reproduced `.cache/` with those nodes removed, and writes
`runs/reproduce-v1/lofo_results_shared_nodes.json`; it never writes to results/.

A node is removed only from a benchmark whose reproduced infected graph has more nodes than
`results/v1/audit.json` records for it, only if it is an isolated signal whose last name part is
one of the implicit wires the preprocessor logs for that design, and only if the number of such
nodes equals the surplus (otherwise the script stops). Features of the remaining nodes are
those of the reproduced run, i.e. they were computed on graphs that still contained the removed
nodes.
"""

from __future__ import annotations

import collections
import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "reproduce-v1" / "lofo_results_shared_nodes.json"
REMOVED = ROOT / "runs" / "reproduce-v1" / "shared_nodes_removed.json"


def _load_evaluate_lofo():  # noqa: ANN202 - returns a module
    spec = importlib.util.spec_from_file_location(
        "evaluate_lofo_v1", ROOT / "scripts" / "v1" / "evaluate_lofo.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def implicit_wires(design_dir: Path) -> set[str]:
    """Names `normalize_verilog` declares as implicit wires for a design, from its log."""
    from argus.frontend.preprocess import normalize_verilog

    audit = importlib.util.spec_from_file_location(
        "audit_v1", ROOT / "scripts" / "v1" / "audit_pipeline.py"
    )
    module = importlib.util.module_from_spec(audit)
    audit.loader.exec_module(module)
    _, log = normalize_verilog(module.load_design_files(design_dir), [str(design_dir)])
    prefix = "implicit_wire: added 'wire "
    return {line[len(prefix) :].split(";")[0] for line in log if line.startswith(prefix)}


def surplus_nodes(graph: dict, reference_nodes: int, wires: set[str]) -> list[str]:
    """IDs of the isolated implicit-wire signal nodes that explain a node surplus."""
    surplus = len(graph["nodes"]) - reference_nodes
    if surplus <= 0:
        return []
    degree: collections.Counter[str] = collections.Counter()
    for edge in graph["edges"]:
        degree[edge["src"]] += 1
        degree[edge["dst"]] += 1
    found = [
        n["id"]
        for n in graph["nodes"]
        if n["type"] == "signal" and not degree[n["id"]] and n["id"].rsplit(".", 1)[-1] in wires
    ]
    if len(found) != surplus:
        raise SystemExit(
            f"surplus of {surplus} nodes but {len(found)} isolated implicit-wire nodes; stopping"
        )
    return found


def main() -> int:
    if os.environ.get("PYTHONHASHSEED") != "0":
        print("error: run with PYTHONHASHSEED=0", file=sys.stderr)
        return 2
    import numpy as np
    import torch

    ev = _load_evaluate_lofo()
    audit = json.loads((ROOT / "results" / "v1" / "audit.json").read_text(encoding="utf-8"))
    reference_nodes = {r["id"]: r["nodes"] for r in audit if r["variant"] == "infected"}
    manifest = json.loads((ROOT / "data" / "trusthub" / "manifest.json").read_text("utf-8"))
    infected_dir = {b["id"]: b["infected_dir"] for b in manifest}
    original_load = ev.load_all_data
    removed: dict[str, dict] = {}

    def load_shared_nodes():  # noqa: ANN202 - same return type as evaluate_lofo.load_all_data
        data, columns = original_load()
        for bid, bd in data.items():
            graph = json.loads((ev.CACHE_DIGRAPH / bid / "infected.json").read_text("utf-8"))
            if len(graph["nodes"]) <= reference_nodes[bid]:
                continue
            wires = implicit_wires(ROOT / "data" / "trusthub" / "raw" / infected_dir[bid])
            drop = set(surplus_nodes(graph, reference_nodes[bid], wires))
            if not drop:
                continue
            keep = np.array([nid not in drop for nid in bd["node_ids"]])
            old_to_new = np.cumsum(keep) - 1
            ei = bd["edge_index"].numpy()
            if ei.size and not keep[ei].all():
                raise SystemExit(f"{bid}: a removed node has edges; stopping")
            removed[bid] = {
                "removed": int((~keep).sum()),
                "positives_removed": int(bd["y"][~keep].sum()),
            }
            bd["X"], bd["y"] = bd["X"][keep], bd["y"][keep]
            bd["node_ids"] = [n for n, k in zip(bd["node_ids"], keep, strict=True) if k]
            bd["edge_index"] = torch.from_numpy(old_to_new[ei]).long()
        return data, columns

    ev.load_all_data = load_shared_nodes
    ev.RESULTS_JSON = OUT
    OUT.parent.mkdir(parents=True, exist_ok=True)
    ev.main()
    REMOVED.write_text(json.dumps(removed, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"removed nodes per benchmark -> {REMOVED.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
