#!/usr/bin/env python3
"""Quick smoke test: one design pair."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "modules/verilog_ast_parser/src"))
sys.path.insert(0, str(ROOT / "modules/ast_to_cfg/src"))
sys.path.insert(0, str(ROOT / "modules/ast_to_dfg/src"))
sys.path.insert(0, str(ROOT / "modules/dependency_digraph/src"))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_pipeline import run_one
TRUSTHUB = ROOT / "TrustHub - Dataset"

for variant, d in [("clean", "AES-T100/src/TjFree"), ("infected", "AES-T100/src/TjIn")]:
    r = run_one("AES-T100", variant, TRUSTHUB / d)
    print(f"AES-T100 {variant:10s}: stage={r['stage']} N={r['nodes']} E={r['edges']} ctrl={r['control_dep']} {r['seconds']:.1f}s {r['error'][:80]}")
