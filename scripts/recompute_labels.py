#!/usr/bin/env python3
"""
scripts/recompute_labels.py - Recompute ground-truth labels using source-diff accurate diffing.
"""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "modules/argus_ml/src"))
from argus_ml.labeling import diff_graphs

def main():
    manifest_p = ROOT / "benchmarks/manifest.json"
    manifest = json.loads(manifest_p.read_text())
    labels_dir = ROOT / ".cache/labels"
    labels_dir.mkdir(parents=True, exist_ok=True)

    print(f"Recomputing ground-truth labels for usable benchmarks...")
    count = 0
    stats = {}

    for item in manifest:
        if item.get("status") != "ok" or not item.get("clean_dir"):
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

        labels = diff_graphs(clean_g, inf_g, bench_id=b_id)
        out_p = labels_dir / f"{b_id}.json"
        out_p.write_text(json.dumps(labels))

        pos = sum(labels.values())
        tot = len(labels)
        rate = pos / tot if tot > 0 else 0
        print(f"  {b_id:20s} ({fam:10s}): {pos:6d} / {tot:6d} ({rate*100:6.3f}%) -> {out_p.name}")

        stats.setdefault(fam, []).append((pos, tot))
        count += 1

    print(f"\nDone! Successfully updated labels for {count} benchmarks.")
    print("\nSummary per family:")
    for fam, pairs in stats.items():
        fam_pos = sum(p[0] for p in pairs)
        fam_tot = sum(p[1] for p in pairs)
        print(f"  {fam:12s}: {len(pairs):2d} variants, {fam_pos:6d} / {fam_tot:7d} ({fam_pos/fam_tot*100:6.3f}%)")

if __name__ == "__main__":
    main()
