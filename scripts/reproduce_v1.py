#!/usr/bin/env python3
"""Reproduce the Phase 1 (v1) LOFO results from scratch and compare them with results/v1/.

    PYTHONHASHSEED=0 python scripts/reproduce_v1.py            # what `make reproduce-v1` runs

Steps (the Phase 1 pipeline of commit f44ace2, run with the unchanged scripts in scripts/v1/):

1. check data/trusthub/raw against data/trusthub/SHA256SUMS;
2. audit_pipeline.py            -> .cache/digraphs/, results/v1/audit.json
3. generate_labels_and_features.py -> .cache/labels/ (WL-3), .cache/features/
4. evaluate_lofo.py             -> results/v1/lofo_results.json

The committed results/v1/ files are the reference: they are copied aside first, the
regenerated files are moved to runs/reproduce-v1/, and the committed files are put back
byte for byte. The comparison (every summary.macro_average metric and
summary.delta_roc_auc_macro, tolerance 0.005, plan WP0) is written to
results/v1_reproduction.json.

The scripts write to <repo>/.cache/. To make the run "from scratch", this driver stops if
those cache folders already hold files, unless --clean-cache (delete them first) or
--reuse-cache (keep them; the run is then not from scratch) is given.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "scripts" / "v1"
RESULTS_V1 = ROOT / "results" / "v1"
RUN_DIR = ROOT / "runs" / "reproduce-v1"
CACHE_DIRS = [ROOT / ".cache" / d for d in ("digraphs", "labels", "features")]
REFERENCE_FILES = ["lofo_results.json", "audit.json"]
OUT_JSON = ROOT / "results" / "v1_reproduction.json"
TOLERANCE = 0.005
STEPS = ["audit_pipeline.py", "generate_labels_and_features.py", "evaluate_lofo.py"]
PACKAGES = ["pyverilog", "networkx", "numpy", "scipy", "scikit-learn", "torch", "torch_geometric"]


def _git(*args: str) -> str:
    out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)
    return out.stdout.strip()


def _versions() -> dict[str, str | None]:
    found: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


def design_sets(doc: dict) -> dict[str, list[str]]:
    """Benchmarks evaluated per family in a v1 lofo_results.json document."""
    return {
        family: sorted({row["benchmark"] for row in data["benchmarks"]})
        for family, data in sorted(doc["families"].items())
    }


def compare_designs(reference: dict, reproduced: dict) -> dict:
    """Design set and per-benchmark node/positive counts of two lofo_results.json documents."""
    ref_sets, new_sets = design_sets(reference), design_sets(reproduced)
    ref_rows = {r["benchmark"]: r for d in reference["families"].values() for r in d["benchmarks"]}
    new_rows = {r["benchmark"]: r for d in reproduced["families"].values() for r in d["benchmarks"]}
    counts = []
    for bench in sorted(ref_rows.keys() & new_rows.keys()):
        a, b = ref_rows[bench], new_rows[bench]
        if (a["n_total"], a["n_pos"]) != (b["n_total"], b["n_pos"]):
            counts.append(
                {
                    "benchmark": bench,
                    "n_total": [a["n_total"], b["n_total"]],
                    "n_pos": [a["n_pos"], b["n_pos"]],
                }
            )
    return {
        "equal": ref_sets == new_sets,
        "reference_count": sum(len(v) for v in ref_sets.values()),
        "reproduced_count": sum(len(v) for v in new_sets.values()),
        "only_in_reference": sorted(ref_rows.keys() - new_rows.keys()),
        "only_in_reproduced": sorted(new_rows.keys() - ref_rows.keys()),
        "per_family": {
            f: [len(ref_sets.get(f, [])), len(new_sets.get(f, []))]
            for f in sorted(ref_sets.keys() | new_sets.keys())
        },
        "count_differences": counts,
    }


def print_comparison(designs: dict, rows: list[dict]) -> None:
    """Human-readable comparison table."""
    print(
        f"design set equal: {designs['equal']} "
        f"({designs['reference_count']} reference, {designs['reproduced_count']} reproduced)"
    )
    for fam, (a, b) in designs["per_family"].items():
        print(f"  {fam:10} {a:3} / {b:3}")
    for key in ("only_in_reference", "only_in_reproduced"):
        if designs[key]:
            print(f"  {key}: {', '.join(designs[key])}")
    print(f"benchmarks whose node or positive count differs: {len(designs['count_differences'])}")
    for c in designs["count_differences"]:
        print(
            f"  {c['benchmark']:16} n_total {c['n_total'][0]} -> {c['n_total'][1]}  "
            f"n_pos {c['n_pos'][0]} -> {c['n_pos'][1]}"
        )
    print(f"\n{'metric':34} {'reference':>10} {'reproduced':>10} {'diff':>9}  within {TOLERANCE}")
    for r in rows:
        new = "missing" if r["reproduced"] is None else f"{r['reproduced']:.4f}"
        diff = "" if r["diff"] is None else f"{r['diff']:+.4f}"
        print(
            f"{r['metric']:34} {r['reference']:>10.4f} {new:>10} {diff:>9}  "
            f"{'PASS' if r['pass'] else 'FAIL'}"
        )
    failed = sum(not r["pass"] for r in rows)
    print(f"\n{len(rows) - failed}/{len(rows)} metrics within {TOLERANCE}")


def compare(reference: dict, reproduced: dict, tol: float = TOLERANCE) -> list[dict]:
    """Compare the macro metrics of two v1 lofo_results.json documents."""
    rows = []
    ref_macro = reference["summary"]["macro_average"]
    new_macro = reproduced["summary"].get("macro_average", {})
    for model, metrics in ref_macro.items():
        for metric, ref_value in metrics.items():
            new_value = new_macro.get(model, {}).get(metric)
            rows.append(_row(f"macro_average.{model}.{metric}", ref_value, new_value, tol))
    rows.append(
        _row(
            "delta_roc_auc_macro",
            reference["summary"]["delta_roc_auc_macro"],
            reproduced["summary"].get("delta_roc_auc_macro"),
            tol,
        )
    )
    return rows


def _row(name: str, ref: float, new: float | None, tol: float) -> dict:
    if new is None:
        return {"metric": name, "reference": ref, "reproduced": None, "diff": None, "pass": False}
    diff = round(new - ref, 6)
    return {
        "metric": name,
        "reference": ref,
        "reproduced": new,
        "diff": diff,
        "pass": abs(diff) <= tol + 1e-12,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = ap.add_mutually_exclusive_group()
    group.add_argument(
        "--clean-cache", action="store_true", help="delete .cache/{digraphs,labels,features} first"
    )
    group.add_argument("--reuse-cache", action="store_true", help="keep existing cache files")
    group.add_argument(
        "--compare",
        nargs=2,
        metavar=("REFERENCE", "REPRODUCED"),
        help="only compare two lofo_results.json files and print the table",
    )
    args = ap.parse_args()

    if args.compare:
        ref_doc, new_doc = (json.loads(Path(f).read_text(encoding="utf-8")) for f in args.compare)
        designs, rows = compare_designs(ref_doc, new_doc), compare(ref_doc, new_doc)
        print_comparison(designs, rows)
        return 0 if designs["equal"] and all(r["pass"] for r in rows) else 1

    if os.environ.get("PYTHONHASHSEED") != "0":
        print(
            "error: run with PYTHONHASHSEED=0 (control_dep edge order depends on it)",
            file=sys.stderr,
        )
        return 2

    from argus.data import verify

    check = verify(ROOT / "data" / "trusthub")
    if not check.ok:
        print(
            f"error: data/trusthub/raw does not match SHA256SUMS ({len(check.missing)} "
            f"missing, {len(check.mismatched)} mismatched); see data/trusthub/README.md",
            file=sys.stderr,
        )
        return 2

    busy = [d for d in CACHE_DIRS if d.is_dir() and any(d.iterdir())]
    if busy and args.clean_cache:
        for d in busy:
            shutil.rmtree(d)
    elif busy and not args.reuse_cache:
        print(
            f"error: cache not empty: {', '.join(str(d) for d in busy)}; pass --clean-cache "
            "or --reuse-cache",
            file=sys.stderr,
        )
        return 2

    ref_dir = RUN_DIR / "reference"
    ref_dir.mkdir(parents=True, exist_ok=True)
    for name in REFERENCE_FILES:
        shutil.copy2(RESULTS_V1 / name, ref_dir / name)

    started = dt.datetime.now(dt.timezone.utc)
    timings: dict[str, float] = {}
    failed_step = None
    try:
        for step in STEPS:
            t0 = time.time()
            log = RUN_DIR / f"{Path(step).stem}.log"
            print(f"[reproduce-v1] {step} (log: {log.relative_to(ROOT)})", flush=True)
            with log.open("w", encoding="utf-8") as fh:
                proc = subprocess.run(
                    [sys.executable, str(V1 / step)],
                    cwd=ROOT,
                    stdout=fh,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            timings[step] = round(time.time() - t0, 1)
            if proc.returncode != 0:
                failed_step = step
                break
    finally:
        for name in REFERENCE_FILES:
            produced = RESULTS_V1 / name
            if produced.exists() and produced.read_bytes() != (ref_dir / name).read_bytes():
                shutil.move(str(produced), RUN_DIR / name)
            shutil.copy2(ref_dir / name, RESULTS_V1 / name)

    record: dict = {
        "what": "make reproduce-v1: Phase 1 (f44ace2) LOFO re-run vs results/v1/lofo_results.json",
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "started_utc": started.isoformat(timespec="seconds"),
        "finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "step_seconds": timings,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": _versions(),
        "tolerance": TOLERANCE,
        "dataset_files_verified": check.checked,
    }
    if failed_step:
        record.update({"status": "failed", "failed_step": failed_step})
    else:
        reference = json.loads((ref_dir / "lofo_results.json").read_text(encoding="utf-8"))
        produced_path = RUN_DIR / "lofo_results.json"
        if not produced_path.exists():  # identical bytes: nothing was moved
            produced_path = ref_dir / "lofo_results.json"
        reproduced = json.loads(produced_path.read_text(encoding="utf-8"))
        rows = compare(reference, reproduced)
        designs = compare_designs(reference, reproduced)
        print_comparison(designs, rows)
        audit_ref = json.loads((ref_dir / "audit.json").read_text(encoding="utf-8"))
        audit_path = RUN_DIR / "audit.json"
        audit_new = json.loads(
            (audit_path if audit_path.exists() else ref_dir / "audit.json").read_text(
                encoding="utf-8"
            )
        )
        ok_stages = ("complete", "cached")
        record.update(
            {
                "status": "pass" if designs["equal"] and all(r["pass"] for r in rows) else "fail",
                "design_set": designs,
                "metrics_checked": len(rows),
                "metrics_failed": sum(not r["pass"] for r in rows),
                "max_abs_diff": max(
                    (abs(r["diff"]) for r in rows if r["diff"] is not None), default=None
                ),
                "audit_builds_reference": sum(r["stage"] in ok_stages for r in audit_ref),
                "audit_builds_reproduced": sum(r["stage"] in ok_stages for r in audit_new),
                "audit_runs": len(audit_new),
                "metrics": rows,
            }
        )
    OUT_JSON.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"[reproduce-v1] status: {record['status']} -> {OUT_JSON.relative_to(ROOT)}")
    return 0 if record["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
