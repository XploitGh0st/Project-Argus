#!/usr/bin/env python3
"""
scripts/run_phase1_controls.py - Phase 1b Meaningful Controls and Baselines.

1. Shuffle control: 20 shuffles of training labels per held-out family.
2. Dummy baselines: random (20 draws), out-degree, B0_rarity (rarity_up_ctrl), T3 (depth-3 tree).
3. Single-feature table: top 10 features with largest |ROC-AUC - 0.5| per family.
Saves to results/controls.json.
"""

import json
import time
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[2]

def load_data():
    manifest = json.loads((ROOT / "data/trusthub/manifest.json").read_text())
    data = {}
    cols = []
    for b in manifest:
        bid = b["id"]
        fam = b["family"]
        npz_p = ROOT / f".cache/features/{bid}/infected.npz"
        lbl_p = ROOT / f".cache/labels/{bid}.json"
        if not npz_p.exists() or not lbl_p.exists():
            continue
        npz = np.load(npz_p, allow_pickle=True)
        lbls = json.loads(lbl_p.read_text())
        node_ids = list(npz["node_ids"])
        y = np.array([lbls.get(nid, 0) for nid in node_ids], dtype=np.int64)
        if not cols and "columns" in npz:
            cols = list(npz["columns"])
        data[bid] = {"family": fam, "X": npz["X"].astype(np.float32), "y": y, "node_ids": node_ids}
    return data, cols

def safe_roc_auc(y_true, scores):
    if len(np.unique(y_true)) < 2:
        return 0.5
    # If scores are all identical, roc_auc is exactly 0.5
    if np.all(scores == scores[0]):
        return 0.5
    try:
        return float(roc_auc_score(y_true, scores))
    except Exception:
        return 0.5

def safe_pr_auc(y_true, scores):
    if np.sum(y_true == 1) == 0:
        return 0.0
    try:
        return float(average_precision_score(y_true, scores))
    except Exception:
        return 0.0

def compute_recalls(y_true, scores):
    n_total = len(y_true)
    n_pos = int(np.sum(y_true == 1))
    if n_pos == 0:
        return {"recall_top_1%": 0.0, "recall_top_5%": 0.0}
    order = np.argsort(-scores)
    k1 = max(1, int(np.ceil(0.01 * n_total)))
    k5 = max(1, int(np.ceil(0.05 * n_total)))
    r1 = float(np.sum(y_true[order[:k1]] == 1)) / n_pos
    r5 = float(np.sum(y_true[order[:k5]] == 1)) / n_pos
    return {"recall_top_1%": round(r1, 4), "recall_top_5%": round(r5, 4)}

def main():
    print("=== PHASE 1B: MEANINGFUL CONTROLS & BASELINES ===", flush=True)
    t0 = time.time()
    data, cols = load_data()
    families = sorted(list({d["family"] for d in data.values()}))
    print(f"Loaded {len(data)} benchmarks across {families}. Features: {len(cols)}")

    rarity_col_idx = cols.index("rarity_up_ctrl") if "rarity_up_ctrl" in cols else 48
    deg_out_col_idx = cols.index("deg_out_total") if "deg_out_total" in cols else 23

    run_meta = json.loads((ROOT / "results/RUN_META.json").read_text())

    results = {
        "metadata": run_meta,
        "shuffle_control": {},
        "dummy_baselines": {},
        "single_feature_tables": {},
    }

    print("\n--- 1. Shuffle Control (20 Shuffles per Family) ---", flush=True)
    for h_fam in families:
        train_bids = [b for b, d in data.items() if d["family"] != h_fam]
        test_bids = [b for b, d in data.items() if d["family"] == h_fam]

        # Downsample train once
        rng_fixed = np.random.RandomState(42)
        X_tr_list, y_tr_list, fam_tr_list = [], [], []
        for bid in train_bids:
            bd = data[bid]
            pos_idx = np.where(bd["y"] == 1)[0]
            neg_idx = np.where(bd["y"] == 0)[0]
            s_neg = rng_fixed.choice(neg_idx, size=min(len(neg_idx), 20 * max(1, len(pos_idx))), replace=False)
            sel = np.concatenate([pos_idx, s_neg])
            rng_fixed.shuffle(sel)
            X_tr_list.append(bd["X"][sel])
            y_tr_list.append(bd["y"][sel])
            fam_tr_list.extend([bd["family"]] * len(sel))

        X_train = np.vstack(X_tr_list)
        y_train = np.concatenate(y_tr_list)
        fam_counts = {f: fam_tr_list.count(f) for f in set(fam_tr_list)}
        weights = np.array([1.0 / fam_counts[f] for f in fam_tr_list], dtype=np.float32)
        weights = weights / np.sum(weights) * len(weights)

        # 20 shuffles
        shuff_rocs, shuff_prs = [], []
        for s_idx in range(20):
            rng_s = np.random.RandomState(1000 + s_idx)
            y_shuff = rng_s.permutation(y_train)

            clf = HistGradientBoostingClassifier(max_iter=100, l2_regularization=1.0, random_state=42)
            clf.fit(X_train, y_shuff, sample_weight=weights)

            b_rocs, b_prs = [], []
            for bid in test_bids:
                bd = data[bid]
                p = clf.predict_proba(bd["X"])[:, 1]
                b_rocs.append(safe_roc_auc(bd["y"], p))
                b_prs.append(safe_pr_auc(bd["y"], p))
            shuff_rocs.append(float(np.mean(b_rocs)))
            shuff_prs.append(float(np.mean(b_prs)))

        mean_roc = float(np.mean(shuff_rocs))
        std_roc = float(np.std(shuff_rocs))
        mean_pr = float(np.mean(shuff_prs))
        std_pr = float(np.std(shuff_prs))
        print(f"  {h_fam:12s}: Shuffle ROC-AUC = {mean_roc:.4f} +/- {std_roc:.4f}, PR-AUC = {mean_pr:.4f} +/- {std_pr:.4f}")
        results["shuffle_control"][h_fam] = {
            "mean_roc_auc": round(mean_roc, 4), "std_roc_auc": round(std_roc, 4),
            "mean_pr_auc": round(mean_pr, 4), "std_pr_auc": round(std_pr, 4),
        }

    print("\n--- 2. Dummy Baselines per Family ---", flush=True)
    # Baselines: random (20 draws), out_degree, B0_rarity, T3 (depth-3 tree)
    for h_fam in families:
        test_bids = [b for b, d in data.items() if d["family"] == h_fam]
        train_bids = [b for b, d in data.items() if d["family"] != h_fam]

        # Train T3 tree
        rng_fixed = np.random.RandomState(42)
        X_tr_list, y_tr_list, fam_tr_list = [], [], []
        for bid in train_bids:
            bd = data[bid]
            pos_idx = np.where(bd["y"] == 1)[0]
            neg_idx = np.where(bd["y"] == 0)[0]
            s_neg = rng_fixed.choice(neg_idx, size=min(len(neg_idx), 20 * max(1, len(pos_idx))), replace=False)
            sel = np.concatenate([pos_idx, s_neg])
            rng_fixed.shuffle(sel)
            X_tr_list.append(bd["X"][sel])
            y_tr_list.append(bd["y"][sel])
            fam_tr_list.extend([bd["family"]] * len(sel))
        X_train = np.vstack(X_tr_list)
        y_train = np.concatenate(y_tr_list)
        fam_counts = {f: fam_tr_list.count(f) for f in set(fam_tr_list)}
        weights = np.array([1.0 / fam_counts[f] for f in fam_tr_list], dtype=np.float32)
        weights = weights / np.sum(weights) * len(weights)

        tree = DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=42)
        tree.fit(X_train, y_train, sample_weight=weights)

        fam_base = {}

        # 1. Random score (20 draws)
        rand_rocs, rand_prs, rand_r1, rand_r5 = [], [], [], []
        for draw in range(20):
            rng_draw = np.random.RandomState(2000 + draw)
            d_rocs, d_prs, d_r1, d_r5 = [], [], [], []
            for bid in test_bids:
                bd = data[bid]
                rnd_s = rng_draw.uniform(0, 1, size=len(bd["y"]))
                d_rocs.append(safe_roc_auc(bd["y"], rnd_s))
                d_prs.append(safe_pr_auc(bd["y"], rnd_s))
                rec = compute_recalls(bd["y"], rnd_s)
                d_r1.append(rec["recall_top_1%"])
                d_r5.append(rec["recall_top_5%"])
            rand_rocs.append(np.mean(d_rocs))
            rand_prs.append(np.mean(d_prs))
            rand_r1.append(np.mean(d_r1))
            rand_r5.append(np.mean(d_r5))

        fam_base["random"] = {
            "roc_auc": round(float(np.mean(rand_rocs)), 4), "roc_auc_std": round(float(np.std(rand_rocs)), 4),
            "pr_auc": round(float(np.mean(rand_prs)), 4),
            "recall_top_1%": round(float(np.mean(rand_r1)), 4),
            "recall_top_5%": round(float(np.mean(rand_r5)), 4),
        }

        # 2. Out-degree score
        d_rocs, d_prs, d_r1, d_r5 = [], [], [], []
        for bid in test_bids:
            bd = data[bid]
            s = bd["X"][:, deg_out_col_idx]
            d_rocs.append(safe_roc_auc(bd["y"], s))
            d_prs.append(safe_pr_auc(bd["y"], s))
            rec = compute_recalls(bd["y"], s)
            d_r1.append(rec["recall_top_1%"])
            d_r5.append(rec["recall_top_5%"])
        fam_base["out_degree"] = {
            "roc_auc": round(float(np.mean(d_rocs)), 4),
            "pr_auc": round(float(np.mean(d_prs)), 4),
            "recall_top_1%": round(float(np.mean(d_r1)), 4),
            "recall_top_5%": round(float(np.mean(d_r5)), 4),
        }

        # 3. B0_rarity score (rarity_up_ctrl)
        d_rocs, d_prs, d_r1, d_r5 = [], [], [], []
        for bid in test_bids:
            bd = data[bid]
            s = bd["X"][:, rarity_col_idx]
            d_rocs.append(safe_roc_auc(bd["y"], s))
            d_prs.append(safe_pr_auc(bd["y"], s))
            rec = compute_recalls(bd["y"], s)
            d_r1.append(rec["recall_top_1%"])
            d_r5.append(rec["recall_top_5%"])
        fam_base["B0_rarity"] = {
            "roc_auc": round(float(np.mean(d_rocs)), 4),
            "pr_auc": round(float(np.mean(d_prs)), 4),
            "recall_top_1%": round(float(np.mean(d_r1)), 4),
            "recall_top_5%": round(float(np.mean(d_r5)), 4),
        }

        # 4. T3 (depth-3 decision tree)
        d_rocs, d_prs, d_r1, d_r5 = [], [], [], []
        for bid in test_bids:
            bd = data[bid]
            p = tree.predict_proba(bd["X"])[:, 1]
            d_rocs.append(safe_roc_auc(bd["y"], p))
            d_prs.append(safe_pr_auc(bd["y"], p))
            rec = compute_recalls(bd["y"], p)
            d_r1.append(rec["recall_top_1%"])
            d_r5.append(rec["recall_top_5%"])
        fam_base["T3"] = {
            "roc_auc": round(float(np.mean(d_rocs)), 4),
            "pr_auc": round(float(np.mean(d_prs)), 4),
            "recall_top_1%": round(float(np.mean(d_r1)), 4),
            "recall_top_5%": round(float(np.mean(d_r5)), 4),
        }

        results["dummy_baselines"][h_fam] = fam_base
        print(f"  {h_fam:12s} Baselines:")
        for b_name, b_met in fam_base.items():
            print(f"    {b_name:12s}: ROC-AUC={b_met['roc_auc']:.4f}, PR-AUC={b_met['pr_auc']:.4f}, Rec@Top1%={b_met['recall_top_1%']*100:.2f}%, Rec@Top5%={b_met['recall_top_5%']*100:.2f}%")

    print("\n--- 3. Single-Feature Table (Top 10 |ROC - 0.5| per Family) ---", flush=True)
    for h_fam in families:
        test_bids = [b for b, d in data.items() if d["family"] == h_fam]
        feat_aucs = []

        for c_idx, col_name in enumerate(cols):
            b_aucs = []
            for bid in test_bids:
                bd = data[bid]
                s = bd["X"][:, c_idx]
                b_aucs.append(safe_roc_auc(bd["y"], s))
            mean_a = float(np.mean(b_aucs))
            feat_aucs.append((col_name, mean_a, abs(mean_a - 0.5)))

        feat_aucs.sort(key=lambda x: x[2], reverse=True)
        top10 = [{"feature": f, "roc_auc": round(a, 4), "abs_diff_05": round(d, 4)} for f, a, d in feat_aucs[:10]]
        results["single_feature_tables"][h_fam] = top10

        print(f"  {h_fam:12s} Top 5 Features:")
        for item in top10[:5]:
            print(f"    {item['feature']:25s}: ROC-AUC={item['roc_auc']:.4f} (|diff|={item['abs_diff_05']:.4f})")

    out_p = ROOT / "results/controls.json"
    out_p.write_text(json.dumps(results, indent=2))
    print(f"\nSaved results/controls.json (elapsed: {time.time()-t0:.1f}s)")

if __name__ == "__main__":
    main()
