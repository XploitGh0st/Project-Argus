#!/usr/bin/env python3
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
d = json.loads((ROOT / "results/lofo_results_v2.json").read_text())

print("=== FAMILY RESULTS (95% Bootstrap CI over Designs) ===")
for fam, f_res in d["family_results"].items():
    print(f"\n-- Family: {fam} --")
    for m in ["B0", "M1", "M2", "M3", "M4", "M5", "M1_shuffled"]:
        r = f_res[m]
        auc = r["roc_auc"]
        auc_ci = r["roc_auc_ci95"]
        pr = r["pr_auc"]
        pr_ci = r["pr_auc_ci95"]
        r1 = r["recall_top_1%"] * 100
        r5 = r["recall_top_5%"] * 100
        print(f"  {m:12s}: ROC-AUC={auc:.4f} [{auc_ci[0]:.4f}, {auc_ci[1]:.4f}] | PR-AUC={pr:.4f} [{pr_ci[0]:.4f}, {pr_ci[1]:.4f}] | Rec@Top1%={r1:5.2f}% | Rec@Top5%={r5:5.2f}%")
    print(f"  Delta M1-M2: ROC={f_res['delta_roc_auc_m1_vs_m2']:+.4f}, PR={f_res['delta_pr_auc_m1_vs_m2']:+.4f}")

print("\n=== MACRO SUMMARY ACROSS 4 FAMILIES ===")
for m in ["B0", "M1", "M2", "M3", "M4", "M5", "M1_shuffled"]:
    ms = d["macro_summary"][m]
    print(f"  {m:12s}: Macro ROC-AUC={ms['macro_roc_auc']:.4f} | Macro PR-AUC={ms['macro_pr_auc']:.4f} | Rec@Top1%={ms['macro_recall_top_1%']*100:5.2f}% | Rec@Top5%={ms['macro_recall_top_5%']*100:5.2f}%")
