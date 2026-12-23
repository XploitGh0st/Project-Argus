"""Tests for the `argus` command line (parse, graph build, scan)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from digraph_compare import canonical_digraph

from argus import __version__
from argus.cli import main

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
TROJAN_V = FIXTURES / "verilog" / "trojan_trigger.v"
GOLDEN = FIXTURES / "golden" / "v1" / "scan"
V1 = ["--engine", "v1"]


def _golden_digraph() -> dict:
    golden = json.loads((GOLDEN / "trojan_trigger.digraph.json").read_text(encoding="utf-8"))
    return canonical_digraph(golden)


def test_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_parse_writes_artifact(tmp_path: Path, capsys):
    assert main(["parse", str(TROJAN_V), "--out", str(tmp_path)]) == 0
    assert (tmp_path / "ast.pkl").is_file()
    assert "top module : trojan_demo" in capsys.readouterr().out


def test_parse_missing_file(tmp_path: Path, capsys):
    assert main(["parse", str(tmp_path / "missing.v")]) == 2
    assert "error:" in capsys.readouterr().err


def test_graph_build_matches_golden(tmp_path: Path):
    out = tmp_path / "graph.json"
    assert main(["graph", "build", str(TROJAN_V), "--schema", "1.0", "-o", str(out)]) == 0
    assert canonical_digraph(json.loads(out.read_text(encoding="utf-8"))) == _golden_digraph()


def test_graph_stages_compose_to_the_same_digraph(tmp_path: Path):
    assert main(["parse", str(TROJAN_V), "--out", str(tmp_path)]) == 0
    assert main(["graph", "dfg", str(tmp_path / "ast.pkl"), "--out", str(tmp_path)]) == 0
    assert main(["graph", "fsm", str(tmp_path / "ast.pkl"), "--out", str(tmp_path)]) == 0
    cfg, dfg = str(tmp_path / "cfg.json"), str(tmp_path / "dfg.json")
    assert main(["graph", "merge", cfg, dfg, "--out", str(tmp_path)]) == 0
    digraph = json.loads((tmp_path / "digraph.json").read_text(encoding="utf-8"))
    assert len(digraph["nodes"]) == 14
    assert {e["kind"] for e in digraph["edges"]} == {"dataflow", "control_dep"}


def test_scan_json_and_graph_out(tmp_path: Path, capsys):
    graph_out = tmp_path / "graph.json"
    code = main(["scan", str(TROJAN_V), *V1, "--format", "json", "--graph-out", str(graph_out)])
    assert code == 1  # Phase 1 exit code: 1 = Trojan suspect
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "trojan_suspect"
    assert report["total_nodes"] == 14
    assert canonical_digraph(json.loads(graph_out.read_text(encoding="utf-8"))) == _golden_digraph()


def test_scan_text_output(capsys):
    assert main(["scan", *V1, "--target", str(TROJAN_V)]) == 1
    out = capsys.readouterr().out
    assert "ARGUS HARDWARE TROJAN SCANNER REPORT" in out
    assert "Total Nodes:  14" in out


def test_scan_missing_model(tmp_path: Path, capsys):
    assert main(["scan", str(TROJAN_V), *V1, "--model", str(tmp_path / "none.joblib")]) == 2
    assert "Model file not found" in capsys.readouterr().err


def test_scan_options_of_the_other_engine_are_errors(tmp_path: Path, capsys):
    assert main(["scan", str(TROJAN_V), *V1, "--confirm"]) == 2
    assert "--engine v2" in capsys.readouterr().err
    assert main(["scan", str(TROJAN_V), "--graph-out", str(tmp_path / "g.json")]) == 2
    assert "--engine v1" in capsys.readouterr().err


def test_python_dash_m_argus():
    env = {"SYSTEMROOT": os.environ.get("SYSTEMROOT", "")}
    proc = subprocess.run(
        [sys.executable, "-m", "argus", "--version"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert __version__ in proc.stdout
