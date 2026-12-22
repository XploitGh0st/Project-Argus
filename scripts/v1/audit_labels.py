#!/usr/bin/env python3
"""
scripts/audit_labels.py - Comprehensive Label Audit.

Checks the positive share per design.
For RS232-T100, lists the labelled nodes and checks them against diff TjFree TjIn at source level.
Identifies any design with >5% positives as suspect.
"""

import json
from pathlib import Path
import difflib

ROOT = Path(__file__).resolve().parents[2]

def audit_labels():
    results_file = ROOT / "results/v1/lofo_results.json"
    data = json.loads(results_file.read_text())
    
    # Collect all benchmarks across families
    all_benchmarks = {}
    for fam, fam_data in data.get("families", {}).items():
        for m in fam_data.get("benchmarks", []):
            b_id = m.get("benchmark", "")
            all_benchmarks[b_id] = {
                "N": m.get("n_total", 0),
                "P": m.get("n_pos", 0),
                "family": fam,
            }

    print(f"=== STEP 1: LABEL AUDIT ACROSS {len(all_benchmarks)} BENCHMARKS ===")
    header = f"{'Benchmark':20s} {'Family':10s} {'Total N':>10s} {'Positives':>10s} {'Pos Rate':>10s} {'Status':15s}"
    print(header)
    print("-" * len(header))

    suspect_count = 0
    family_stats = {}

    for b_id, m in sorted(all_benchmarks.items()):
        n = m["N"]
        p = m["P"]
        rate = p / n if n > 0 else 0
        fam = m["family"]
        is_suspect = rate > 0.05
        if is_suspect:
            suspect_count += 1
        status = "SUSPECT (>5%)" if is_suspect else "Plausible (<=5%)"
        print(f"{b_id:20s} {fam:10s} {n:10d} {p:10d} {rate*100:9.2f}% {status:15s}")

        if fam not in family_stats:
            family_stats[fam] = {"designs": 0, "suspect": 0, "total_nodes": 0, "pos_nodes": 0}
        family_stats[fam]["designs"] += 1
        if is_suspect:
            family_stats[fam]["suspect"] += 1
        family_stats[fam]["total_nodes"] += n
        family_stats[fam]["pos_nodes"] += p

    print("-" * len(header))
    print(f"Total suspect designs: {suspect_count} / {len(all_benchmarks)} ({suspect_count/len(all_benchmarks)*100:.1f}%)")
    print("\n=== FAMILY BREAKDOWN ===")
    for fam, st in family_stats.items():
        mean_rate = st["pos_nodes"] / st["total_nodes"] if st["total_nodes"] > 0 else 0
        print(f"  {fam:12s}: {st['suspect']}/{st['designs']} suspect designs, overall mean pos rate = {mean_rate*100:.2f}%")

    print("\n=== RS232-T100 LABELED NODES VS SOURCE DIFF ===")
    # Load RS232-T100 digraph and labels
    dg_path = ROOT / ".cache/digraphs/RS232-T100/infected.json"
    lbl_path = ROOT / ".cache/labels/RS232-T100.json"
    dg = json.loads(dg_path.read_text())
    labels = json.loads(lbl_path.read_text())

    pos_nodes = [n for n in dg["nodes"] if labels.get(n["id"]) == 1]
    neg_nodes = [n for n in dg["nodes"] if labels.get(n["id"]) == 0]
    print(f"RS232-T100 Total nodes: {len(dg['nodes'])}, Positive: {len(pos_nodes)} ({len(pos_nodes)/len(dg['nodes'])*100:.2f}%), Negative: {len(neg_nodes)}")

    pos_by_type = {}
    for n in pos_nodes:
        t = n.get("type", "unknown")
        pos_by_type[t] = pos_by_type.get(t, 0) + 1
    print(f"Positive nodes by type: {pos_by_type}")

    # Inspect positive signals
    pos_signals = [n["id"] for n in pos_nodes if n.get("type") == "signal"]
    print(f"\nPositive signals ({len(pos_signals)} total):")
    for s in pos_signals[:25]:
        print(f"  {s}")
    if len(pos_signals) > 25:
        print(f"  ... and {len(pos_signals) - 25} more")

    # True source diff trojan signals
    clean_dg_path = ROOT / ".cache/digraphs/RS232-T2100/clean.json"
    clean_dg = json.loads(clean_dg_path.read_text())
    clean_signals = {n["id"] for n in clean_dg["nodes"] if n.get("type") == "signal"}
    inf_signals = {n["id"] for n in dg["nodes"] if n.get("type") == "signal"}
    real_new_signals = inf_signals - clean_signals
    print(f"\nTrue new signals in infected RS232-T100 source ({len(real_new_signals)}):")
    for s in sorted(real_new_signals):
        print(f"  {s}")

    spurious_pos_signals = set(pos_signals) - real_new_signals
    print(f"\nSpurious positive signals (signals present in clean but marked positive by WL-3): {len(spurious_pos_signals)}")
    for s in sorted(spurious_pos_signals)[:15]:
        print(f"  SPURIOUS: {s}")

if __name__ == "__main__":
    audit_labels()
