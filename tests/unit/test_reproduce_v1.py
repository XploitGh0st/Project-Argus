"""Tests for the comparison in scripts/reproduce_v1.py (the make reproduce-v1 check)."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "reproduce_v1.py"
_spec = importlib.util.spec_from_file_location("reproduce_v1", SCRIPT)
reproduce_v1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reproduce_v1)


def _doc() -> dict:
    def row(bench: str) -> dict:
        return {"benchmark": bench, "n_total": 100, "n_pos": 5, "roc_auc": 0.5}

    return {
        "families": {
            "A": {"benchmarks": [row("A-T100"), row("A-T200")]},
            "B": {"benchmarks": [row("B-T100")]},
        },
        "summary": {
            "macro_average": {"M1": {"roc_auc": 0.6925, "pr_auc": 0.6607}},
            "delta_roc_auc_macro": -0.0083,
        },
    }


def test_identical_documents_pass():
    rows = reproduce_v1.compare(_doc(), _doc())
    assert len(rows) == 3
    assert all(r["pass"] for r in rows)
    assert reproduce_v1.compare_designs(_doc(), _doc())["equal"]


def test_difference_above_tolerance_fails_and_at_tolerance_passes():
    new = _doc()
    new["summary"]["macro_average"]["M1"]["roc_auc"] = 0.6925 + 0.0051
    new["summary"]["macro_average"]["M1"]["pr_auc"] = 0.6607 - 0.005
    rows = {r["metric"]: r for r in reproduce_v1.compare(_doc(), new)}
    assert not rows["macro_average.M1.roc_auc"]["pass"]
    assert rows["macro_average.M1.pr_auc"]["pass"]


def test_missing_metric_fails():
    new = _doc()
    del new["summary"]["macro_average"]["M1"]["pr_auc"]
    rows = {r["metric"]: r for r in reproduce_v1.compare(_doc(), new)}
    assert rows["macro_average.M1.pr_auc"]["reproduced"] is None
    assert not rows["macro_average.M1.pr_auc"]["pass"]


def test_design_set_and_count_differences_reported():
    new = copy.deepcopy(_doc())
    new["families"]["A"]["benchmarks"].pop()  # A-T200 missing
    new["families"]["B"]["benchmarks"][0]["n_total"] = 297
    designs = reproduce_v1.compare_designs(_doc(), new)
    assert not designs["equal"]
    assert designs["only_in_reference"] == ["A-T200"]
    assert designs["count_differences"] == [
        {"benchmark": "B-T100", "n_total": [100, 297], "n_pos": [5, 5]}
    ]


def _family_doc() -> dict:
    def fam(roc: float) -> dict:
        model = {"roc_auc": roc, "pr_auc": 0.5, "precision": 0.5, "recall": 0.5, "f1": 0.5}
        return {
            "metrics": {"M1": dict(model), "delta_roc_auc_m1_vs_m2": 0.0},
            "benchmarks": [{"benchmark": f"{roc}", "n_total": 10, "n_pos": 1}],
        }

    doc = {
        "families": {
            name: fam(roc)
            for name, roc in (("AES", 0.39), ("PIC16F84", 0.9), ("RS232", 0.86), ("wb_conmax", 0.6))
        },
        "summary": {"macro_average": {"M1": {"roc_auc": 0.69}}, "delta_roc_auc_macro": 0.0},
    }
    return doc


def test_aes_and_macro_differences_do_not_decide_the_verdict():
    new = _family_doc()
    new["families"]["AES"]["metrics"]["M1"]["roc_auc"] = 0.45
    new["summary"]["macro_average"]["M1"]["roc_auc"] = 0.70
    verdict = reproduce_v1.evaluate(_family_doc(), new, show=False)
    assert verdict["status"] == "pass"
    assert not verdict["report_only"][0]["pass"]
    assert verdict["strict_checked"] == 15  # 3 families x 1 model x 5 metrics


def test_strict_family_difference_fails():
    new = _family_doc()
    new["families"]["wb_conmax"]["metrics"]["M1"]["f1"] = 0.5 + 0.006
    verdict = reproduce_v1.evaluate(_family_doc(), new, show=False)
    assert verdict["status"] == "fail"
    assert verdict["strict_failed"] == 1
