#!/usr/bin/env python3
"""
Test script for source-diff based ground-truth labeling.
"""

import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]

def normalize_sig(s: str) -> str:
    """Normalize hierarchical signal ID across wrapper layers."""
    # Strip leading top.AES. -> aes_128.
    if s.startswith("top.AES."):
        return "aes_128." + s[len("top.AES."):]
    # Strip top. if infected has top.risc16f84 and clean has risc16f84
    return s

def is_synthetic_rename(node: dict) -> bool:
    """Check if node is a pyverilog synthetic rename node."""
    nid = node.get("id", "")
    lbl = node.get("label", "")
    tt = str(node.get("termtype", ""))
    return "_rn" in lbl or "_rn" in nid or "Rename" in tt

def extract_trojan_nodes(bench_id: str, clean_g: dict, inf_g: dict) -> set[str]:
    """Extract precise trojan nodes for a benchmark pair."""
    # Build clean signal set
    clean_signals = set()
    for n in clean_g["nodes"]:
        if n.get("type") == "signal" and not is_synthetic_rename(n):
            clean_signals.add(normalize_sig(n["id"]))
            # Also add un-prefixed relative name
            parts = n["id"].split(".")
            if len(parts) > 1:
                clean_signals.add(".".join(parts[1:]))

    # Identify true trojan signals
    trojan_signals = set()
    inf_nodes_by_id = {n["id"]: n for n in inf_g["nodes"]}
    node_types = {n["id"]: n.get("type", "") for n in inf_g["nodes"]}

    for n in inf_g["nodes"]:
        if n.get("type") == "signal":
            if is_synthetic_rename(n):
                continue
            norm = normalize_sig(n["id"])
            parts = n["id"].split(".")
            rel = ".".join(parts[1:]) if len(parts) > 1 else norm

            # Check if this signal or relative path exists in clean
            if norm not in clean_signals and rel not in clean_signals:
                trojan_signals.add(n["id"])

    # For wb_conmax-T300: trojan modifies slv_sel with trigger constants without declaring new signals
    trojan_seed_nodes = set(trojan_signals)
    if "wb_conmax-T300" in bench_id:
        clean_consts = {n.get("label", "") for n in clean_g["nodes"] if n.get("type") == "const"}
        for n in inf_g["nodes"]:
            if n.get("type") == "const" and n.get("label", "") not in clean_consts:
                # 32'b00101010111110101011110011100000, 32'b00011110010101010101001010101100, 4'b1111
                if any(x in n.get("label", "") for x in ["00101010111110101011110011100000", "00011110010101010101001010101100", "4'b1111"]):
                    trojan_seed_nodes.add(n["id"])

    # Build backward and forward adjacency restricted to internal expressions
    adj_in = {}
    adj_out = {}
    for e in inf_g["edges"]:
        adj_in.setdefault(e["dst"], []).append(e["src"])
        adj_out.setdefault(e["src"], []).append(e["dst"])

    trojan_nodes = set(trojan_seed_nodes)

    # 1. Backward trace: all operator, branch, const, partselect, concat nodes driving trojan signals
    queue = list(trojan_seed_nodes)
    while queue:
        curr = queue.pop(0)
        for src in adj_in.get(curr, []):
            stype = node_types.get(src, "")
            # Only traverse through internal expression nodes, never through clean signals
            if stype in ("operator", "branch", "const", "partselect", "concat") and src not in trojan_nodes:
                # Do not pull in global clock or reset constants if any
                trojan_nodes.add(src)
                queue.append(src)

    # 2. Forward trace: branches/muxes directly conditioned on trojan signals (payload multiplexers)
    for sig in trojan_signals:
        for dst in adj_out.get(sig, []):
            if node_types.get(dst) == "branch" and dst not in trojan_nodes:
                trojan_nodes.add(dst)
                # Add trojan payload constants feeding this branch
                for src in adj_in.get(dst, []):
                    if node_types.get(src) == "const" and src not in trojan_nodes:
                        trojan_nodes.add(src)

    # For wb_conmax-T300: forward trace from trojan trigger constants through equality & XOR operators
    if "wb_conmax-T300" in bench_id:
        queue = [n for n in trojan_seed_nodes if node_types.get(n) == "const"]
        while queue:
            curr = queue.pop(0)
            for dst in adj_out.get(curr, []):
                dtype = node_types.get(dst, "")
                if dtype in ("operator", "branch") and dst not in trojan_nodes:
                    trojan_nodes.add(dst)
                    queue.append(dst)

    return trojan_nodes

def main():
    manifest = json.loads((ROOT / "data/trusthub/manifest.json").read_text())
    print(f"{'Benchmark':20s} {'Family':10s} {'Total N':>10s} {'Trojan N':>10s} {'Rate':>10s}")
    print("-" * 65)

    family_rates = {}
    for item in manifest:
        if item["status"] != "ok" or not item["clean_dir"]:
            continue
        b_id = item["id"]
        fam = item["family"]
        clean_p = ROOT / f".cache/digraphs/{b_id}/clean.json"
        if not clean_p.exists():
            clean_b = item["clean_dir"].split("\\")[0].split("/")[0]
            clean_p = ROOT / f".cache/digraphs/{clean_b}/clean.json"
        inf_p = ROOT / f".cache/digraphs/{b_id}/infected.json"
        if not clean_p.exists() or not inf_p.exists():
            continue

        clean_g = json.loads(clean_p.read_text())
        inf_g = json.loads(inf_p.read_text())

        trojan_nodes = extract_trojan_nodes(b_id, clean_g, inf_g)
        tot = len(inf_g["nodes"])
        pos = len(trojan_nodes)
        rate = pos / tot if tot > 0 else 0

        print(f"{b_id:20s} {fam:10s} {tot:10d} {pos:10d} {rate*100:9.3f}%")
        family_rates.setdefault(fam, []).append((pos, tot))

    print("-" * 65)
    print("Family Summary:")
    for fam, pairs in family_rates.items():
        total_pos = sum(p[0] for p in pairs)
        total_nodes = sum(p[1] for p in pairs)
        mean_rate = total_pos / total_nodes if total_nodes > 0 else 0
        print(f"  {fam:12s}: {len(pairs):2d} variants, total trojan nodes = {total_pos:,} / {total_nodes:,} ({mean_rate*100:.3f}%)")

if __name__ == "__main__":
    main()
