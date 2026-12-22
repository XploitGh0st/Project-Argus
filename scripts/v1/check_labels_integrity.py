#!/usr/bin/env python3
"""
scripts/check_labels_integrity.py - Prefix match rate & external spreadsheet validation using openpyxl.
"""

import json
import re
from pathlib import Path
import numpy as np
import openpyxl

ROOT = Path(__file__).resolve().parents[2]

def check_prefix_match():
    manifest = json.loads((ROOT / "data/trusthub/manifest.json").read_text())
    rates_by_fam = {}
    pair_rates = {}

    for b in manifest:
        if b.get("status") != "ok" or not b.get("clean_dir"):
            continue
        bid = b["id"]
        fam = b["family"]

        clean_p = ROOT / f".cache/digraphs/{bid}/clean.json"
        if not clean_p.exists():
            clean_b = b["clean_dir"].split("\\")[0].split("/")[0]
            clean_p = ROOT / f".cache/digraphs/{clean_b}/clean.json"
        inf_p = ROOT / f".cache/digraphs/{bid}/infected.json"
        if not clean_p.exists() or not inf_p.exists():
            continue

        c_g = json.loads(clean_p.read_text())
        i_g = json.loads(inf_p.read_text())

        # Clean signals (excluding _rn rename nets)
        c_sigs = set()
        for n in c_g["nodes"]:
            if n.get("type") == "signal" and not ("_rn" in n.get("label", "") or "Rename" in str(n.get("termtype", ""))):
                nid = n["id"]
                parts = nid.split(".")
                c_sigs.add(".".join(parts[1:]) if len(parts) > 1 else nid)

        # Infected signals (excluding _rn rename nets)
        i_sigs = set()
        for n in i_g["nodes"]:
            if n.get("type") == "signal" and not ("_rn" in n.get("label", "") or "Rename" in str(n.get("termtype", ""))):
                nid = n["id"]
                if nid.startswith("top.AES."):
                    rel = nid[len("top.AES."):]
                else:
                    parts = nid.split(".")
                    rel = ".".join(parts[1:]) if len(parts) > 1 else nid
                i_sigs.add(rel)

        match_count = sum(1 for s in c_sigs if s in i_sigs)
        rate = match_count / max(1, len(c_sigs))
        rates_by_fam.setdefault(fam, []).append(rate)
        pair_rates[bid] = (match_count, len(c_sigs), rate)

    print("=== PREFIX MATCH RATES (Clean Signals Found in Infected) ===")
    for fam, rates in sorted(rates_by_fam.items()):
        min_r = min(rates) * 100
        mean_r = np.mean(rates) * 100
        print(f"  {fam:12s}: Min = {min_r:6.2f}%, Mean = {mean_r:6.2f}% (N={len(rates)})")

    return pair_rates, rates_by_fam


def check_external_sheet():
    sheet_p = ROOT / "benchmarks/external/Benchmark Feature Extraction.xlsx"
    if not sheet_p.exists():
        sheet_p = ROOT / "benchmarks/external/Benchmark_Feature_Extraction.xlsx"
    if not sheet_p.exists():
        print("External spreadsheet NOT FOUND. Skipping external check.")
        return None

    print(f"\nLoading external sheet: {sheet_p.name}...")
    wb = openpyxl.load_workbook(sheet_p, data_only=True)
    ws = wb["Main List"]

    # Header is at row 3
    headers = [ws.cell(row=3, column=c).value for c in range(1, ws.max_column + 1)]
    col_map = {}
    for idx, h in enumerate(headers):
        h_str = str(h).strip().lower() if h else ""
        if "benchmark" in h_str and "id" in h_str:
            col_map["bench_id"] = idx + 1
        elif "trojan" in h_str:
            col_map["trojan"] = idx + 1
        elif "trigger" in h_str:
            col_map["trigger"] = idx + 1
        elif "note" in h_str:
            col_map["note"] = idx + 1

    print(f"Column mappings found: {col_map}")

    manifest = json.loads((ROOT / "data/trusthub/manifest.json").read_text())
    our_benches = {b["id"]: b for b in manifest if b.get("status") == "ok" and b.get("clean_dir")}

    keywords = {"if", "else", "blck", "req", "efct", "cntr", "leak", "dos", "obf", "init", "reg", "wire", "assign", "always"}

    # WB fuzzy mapping
    wb_map = {
        "WB-T200": "wb_conmax-T200",
        "WB-T300": "wb_conmax-T300",
        "WB-Conmax-T200": "wb_conmax-T200",
        "WB-Conmax-T300": "wb_conmax-T300",
        "WB_conmax-T200": "wb_conmax-T200",
        "WB_conmax-T300": "wb_conmax-T300",
    }
    print(f"WB Mapping used: {wb_map}")

    # Forward fill bench_id
    last_bench = None
    tokens_by_bench = {}

    for r in range(4, ws.max_row + 1):
        b_val = ws.cell(row=r, column=col_map["bench_id"]).value
        if b_val is not None and str(b_val).strip() != "":
            last_bench = str(b_val).strip()
        
        tr_val = ws.cell(row=r, column=col_map["trojan"]).value
        # Ignore stray value 82 or blank
        if tr_val not in (1, "1", 1.0):
            continue

        if not last_bench:
            continue

        raw_id = last_bench
        bid = wb_map.get(raw_id, raw_id)
        if bid not in our_benches:
            # Fuzzy match
            cand = [b for b in our_benches if b.lower() == bid.lower() or b.lower().replace("-", "") == bid.lower().replace("-", "")]
            if cand:
                bid = cand[0]
            else:
                continue

        trig_text = str(ws.cell(row=r, column=col_map["trigger"]).value or "")
        note_text = str(ws.cell(row=r, column=col_map["note"]).value or "")
        full_text = f"{trig_text} {note_text}"

        tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", full_text)
        clean_tokens = [t for t in tokens if t.lower() not in keywords and len(t) > 2]
        tokens_by_bench.setdefault(bid, set()).update(clean_tokens)

    results_by_fam = {}

    for bid, tokens in sorted(tokens_by_bench.items()):
        b_info = our_benches.get(bid)
        if not b_info:
            continue
        fam = b_info["family"]

        clean_p = ROOT / f".cache/digraphs/{bid}/clean.json"
        if not clean_p.exists():
            clean_b = b_info["clean_dir"].split("\\")[0].split("/")[0]
            clean_p = ROOT / f".cache/digraphs/{clean_b}/clean.json"
        inf_p = ROOT / f".cache/digraphs/{bid}/infected.json"
        lbl_p = ROOT / f".cache/labels/{bid}.json"

        if not clean_p.exists() or not inf_p.exists() or not lbl_p.exists():
            continue

        c_g = json.loads(clean_p.read_text())
        i_g = json.loads(inf_p.read_text())
        labels = json.loads(lbl_p.read_text())

        clean_sig_labels = {n.get("label", "") for n in c_g["nodes"] if n.get("type") == "signal"}
        inf_sig_nodes = [n for n in i_g["nodes"] if n.get("type") == "signal"]

        trojan_only_tokens = []
        host_tokens = []

        for tok in tokens:
            matching_inf_sigs = [n for n in inf_sig_nodes if tok.lower() == n.get("label", "").lower() or tok.lower() in n.get("id", "").lower().split(".")]
            if not matching_inf_sigs:
                continue
            if any(tok.lower() == cl.lower() for cl in clean_sig_labels):
                host_tokens.append(tok)
            else:
                trojan_only_tokens.append((tok, matching_inf_sigs))

        tok_hits = 0
        tok_total = len(trojan_only_tokens)
        hit_details = []

        for tok, matched_nodes in trojan_only_tokens:
            is_pos = any(labels.get(n["id"], 0) == 1 for n in matched_nodes)
            if is_pos:
                tok_hits += 1
            hit_details.append({"token": tok, "labeled_positive": is_pos, "node_ids": [n["id"] for n in matched_nodes[:3]]})

        recall = tok_hits / max(1, tok_total) if tok_total > 0 else 1.0
        results_by_fam.setdefault(fam, []).append({
            "benchmark": bid,
            "trojan_tokens_total": tok_total,
            "trojan_tokens_hit": tok_hits,
            "recall": recall,
            "host_tokens": host_tokens,
            "details": hit_details,
        })

    print("\n=== EXTERNAL SHEET TROJAN-TOKEN LABEL RECALL ===")
    summary_report = {}
    for fam, b_list in sorted(results_by_fam.items()):
        tot_tok = sum(x["trojan_tokens_total"] for x in b_list)
        hit_tok = sum(x["trojan_tokens_hit"] for x in b_list)
        rec = hit_tok / max(1, tot_tok) if tot_tok > 0 else 1.0
        print(f"  {fam:12s}: Found {hit_tok}/{tot_tok} trojan-only signals labeled positive ({rec*100:6.2f}%) across {len(b_list)} benchmarks")
        summary_report[fam] = {
            "benchmarks_checked": len(b_list),
            "tokens_total": tot_tok,
            "tokens_hit": hit_tok,
            "recall": round(rec, 4),
            "benchmarks": b_list,
        }

    (ROOT / "results/label_checks.json").write_text(json.dumps(summary_report, indent=2))
    print(f"Saved results/label_checks.json")
    return summary_report


if __name__ == "__main__":
    check_prefix_match()
    check_external_sheet()
