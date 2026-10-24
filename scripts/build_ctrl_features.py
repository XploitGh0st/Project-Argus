#!/usr/bin/env python3
"""
scripts/build_ctrl_features.py - Compute and cache 13 guard/control features for all 44 benchmarks.

Saves to .cache/features_ctrl/<bid>/features.npz with:
- X_ctrl: shape (N, 13), float32
- columns: list of 13 column names
- node_ids: list of node IDs matching .cache/features/<bid>/infected.npz
"""

import json
import time
from pathlib import Path
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "modules/argus_ml/src"))
from argus_ml.nodefeat_ctrl import extract_ctrl_features, CTRL_FEATURE_COLUMNS

ROOT = Path(__file__).resolve().parent.parent

def main():
    print("=== EXTRACTING 13 NEW GUARD/CONTROL FEATURES ===", flush=True)
    t0 = time.time()
    manifest = json.loads((ROOT / "benchmarks/manifest.json").read_text())
    out_dir = ROOT / ".cache/features_ctrl"
    out_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    total_nodes = 0
    nan_count = 0

    for b in manifest:
        bid = b["id"]
        digraph_p = ROOT / f".cache/digraphs/{bid}/infected.json"
        feat_p = ROOT / f".cache/features/{bid}/infected.npz"
        if not digraph_p.exists() or not feat_p.exists():
            continue

        bid_out_dir = out_dir / bid
        bid_out_dir.mkdir(parents=True, exist_ok=True)
        out_npz = bid_out_dir / "features.npz"

        # Check if already computed
        if out_npz.exists():
            data = np.load(out_npz, allow_pickle=True)
            if "X_ctrl" in data and data["X_ctrl"].shape[1] == 13:
                count += 1
                total_nodes += len(data["node_ids"])
                continue

        t_start = time.time()
        g = json.loads(digraph_p.read_text())
        X_ctrl, cols = extract_ctrl_features(g)
        node_ids = np.array([n["id"] for n in g["nodes"]])

        # Verify no NaNs
        n_nans = int(np.isnan(X_ctrl).sum())
        nan_count += n_nans

        np.savez_compressed(
            out_npz,
            X_ctrl=X_ctrl.astype(np.float32),
            columns=np.array(cols),
            node_ids=node_ids
        )
        count += 1
        total_nodes += len(node_ids)
        print(f"  [{count:2d}/44] {bid:15s}: {len(node_ids):6d} nodes, 13 features in {time.time()-t_start:.2f}s (NaNs={n_nans})", flush=True)

    print(f"\nCompleted {count} benchmarks ({total_nodes} total nodes). Total NaNs: {nan_count}. Elapsed: {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
