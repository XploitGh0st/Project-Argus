"""Tests for argus.scan against the pre-restructure golden output."""

from __future__ import annotations

import collections
import json
import platform
import sys
from pathlib import Path

import pytest
from digraph_compare import canonical_digraph

from argus.scan import build_digraph, load_target_files, scan

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
TROJAN_V = FIXTURES / "verilog" / "trojan_trigger.v"
GOLDEN = FIXTURES / "golden" / "v1" / "scan"


def _golden(name: str) -> dict:
    return json.loads((GOLDEN / name).read_text(encoding="utf-8"))


def test_digraph_matches_pre_restructure_golden():
    digraph, top = build_digraph(load_target_files(TROJAN_V))
    assert top == "trojan_demo"
    assert canonical_digraph(digraph) == canonical_digraph(_golden("trojan_trigger.digraph.json"))


def test_digraph_counts():
    digraph, _ = build_digraph(load_target_files(TROJAN_V))
    kinds = collections.Counter(e["kind"] for e in digraph["edges"])
    assert len(digraph["nodes"]) == 14
    assert kinds == {"dataflow": 14, "control_dep": 3}


@pytest.mark.skipif(
    sys.platform == "darwin" and platform.machine() == "arm64",
    reason="Phase 1 features rank ties by an unstable sort, whose order differs on ARM (CHANGELOG)",
)
def test_scan_matches_pre_restructure_golden():
    report, digraph = scan(TROJAN_V)
    expected = _golden("trojan_trigger.scan.json")
    assert report.pop("target") == str(TROJAN_V.resolve())
    got_nodes = report.pop("flagged_nodes")
    exp_nodes = expected.pop("flagged_nodes")
    assert report == expected
    assert [n["id"] for n in got_nodes] == [n["id"] for n in exp_nodes]
    for got, exp in zip(got_nodes, exp_nodes, strict=True):
        assert got["probability"] == pytest.approx(exp["probability"], abs=1e-4)
        assert {k: v for k, v in got.items() if k != "probability"} == {
            k: v for k, v in exp.items() if k != "probability"
        }
    assert canonical_digraph(digraph) == canonical_digraph(_golden("trojan_trigger.digraph.json"))


def test_load_target_files_skips_testbenches(tmp_path: Path):
    (tmp_path / "top.v").write_text("module top; endmodule\n", encoding="utf-8")
    (tmp_path / "top_tb.v").write_text("module top_tb; endmodule\n", encoding="utf-8")
    (tmp_path / "tb_top.v").write_text("module tb_top; endmodule\n", encoding="utf-8")
    assert [Path(p).name for p in load_target_files(tmp_path)] == ["top.v"]


def test_load_target_files_errors(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_target_files(tmp_path / "missing.v")
    (tmp_path / "only_tb.v").write_text("module only_tb; endmodule\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_target_files(tmp_path)


def test_scan_without_model_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        scan(TROJAN_V, model_path=tmp_path / "missing.joblib")
