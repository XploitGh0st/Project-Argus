"""Exact labels from source diffs: line rules, node projection, overrides and the CLI."""

import argparse
import json
from pathlib import Path

import numpy as np
import pytest

from argus.graph.digraph import build_graph
from argus.labels.cli import add_cli
from argus.labels.diff import (
    OVERRIDES_PATH,
    diff_lines,
    load_overrides,
    node_labels,
    trusthub_trojan_lines,
    wl_node_labels,
)
from argus.trusthub import Benchmark, load_benchmarks

FIXTURES = Path(__file__).parents[2] / "fixtures" / "verilog" / "labels"
DATA_DIR = Path(__file__).parents[3] / "data" / "trusthub"
OVERRIDES = DATA_DIR / OVERRIDES_PATH.name

BASE = """\
module m (input clk, input a, input b, output reg q, output reg r);
  always @(posedge clk) begin
    if (a) begin
      q <= b;
    end
  end
  always @(posedge clk) begin
    if (b) begin
      r <= a;
    end
  end
endmodule
"""


def read(name):
    return (FIXTURES / name).read_text(encoding="utf-8")


def diff(clean, infected):
    """Trojan lines of a one-file design."""
    return diff_lines({"m.v": clean}, {"m.v": infected}).get("m.v", ())


def insert(text, after, new):
    """``text`` with ``new`` inserted after line ``after``, and the line numbers of ``new``."""
    lines = text.splitlines()
    added = new.splitlines()
    out = "\n".join([*lines[:after], *added, *lines[after:]]) + "\n"
    return out, tuple(range(after + 1, after + 1 + len(added)))


# ------------------------------------------------------------------------------- lines
def test_clean_against_itself_has_no_trojan_lines():
    files = {"host.v": read("host.v"), "trigger.v": read("trigger.v")}
    assert diff_lines(files, files) == {}


def test_one_inserted_line_is_exactly_that_line():
    infected, expected = insert(BASE, 6, "  assign leak = q & b;")
    assert diff(BASE, infected) == expected


def test_fixture_marks_only_trojan_logic():
    """Re-wrapped, re-ordered and re-declared host lines stay host lines."""
    infected = {"host.v": read("host_trojan.v"), "trigger.v": read("trigger.v")}
    lines = diff_lines({"host.v": read("host.v")}, infected)
    text = infected["host.v"].splitlines()
    assert [text[n - 1].strip() for n in lines["host.v"]] == [
        "reg [3:0] count;",
        "assign valid = enable & ~armed;",
        "always @(posedge clk) begin",
        "if (rst) begin",
        "count <= 0;",
        "end",
        "else begin",
        "count <= count + 1;",
        "end",
        "end",
        "if (count == 4'd9)",
        "q <= 8'hFF;",
        "else",
        "trigger t0 (count, armed);",
    ]
    assert lines["trigger.v"] == (3, 5, 6)  # no directive, comment or blank line


@pytest.mark.parametrize(
    ("after", "new"),
    [
        (6, "  always @(posedge clk) begin\n    if (q) begin\n      t <= b;\n    end\n  end"),
        (1, "  always @(posedge clk) begin\n    if (a) begin\n      t <= b;\n    end\n  end"),
        (11, "  always @(posedge clk) begin\n    if (b) begin\n      t <= a;\n    end\n  end"),
        (4, "      if (r) begin\n        q <= 0;\n      end"),
        (5, "    else begin\n      q <= 0;\n    end"),
        (5, "    if (r) begin\n      q <= 0;\n    end"),
    ],
)
def test_inserted_blocks_are_not_shifted_onto_host_lines(after, new):
    infected, expected = insert(BASE, after, new)
    assert diff(BASE, infected) == expected


def test_two_insertions_around_host_end_lines():
    clean = "module m;\n always @(a) begin\n  if (b) begin\n   x = 1;\n  end\n end\nendmodule\n"
    first, one = insert(clean, 4, "   y = c;")
    infected, two = insert(first, 7, " always @(c) begin\n  if (c) begin\n   z = 1;\n  end\n end")
    assert diff(clean, infected) == one + two


def test_changed_line_is_marked():
    assert diff(BASE, BASE.replace("q <= b;", "q <= b ^ r;")) == (4,)


def test_removed_condition_is_marked():
    clean = "module m;\n assign y = (a & b) | c;\nendmodule\n"
    assert diff(clean, "module m;\n assign y = (a) | c;\nendmodule\n") == (2,)


def test_formatting_changes_are_not_marked():
    clean = "module m (a, y);\n input a;\n output y;\n assign y = a ? 4'hF : 0;\nendmodule\n"
    infected = (
        "module m (\n  a,\n  y\n);\n input a; output wire y; // comment\n\n"
        " assign y = a\n   ? 4'hf\n   : 0;\nendmodule\n"
    )
    assert diff(clean, infected) == ()
    assert diff(clean, clean.replace("\n", "\r\n")) == ()


def test_statement_moved_in_a_procedural_block_is_marked():
    clean = "module m;\n always @(a) begin\n  if (a) x = 1;\n  y = 2;\n  z = 3;\n end\nendmodule\n"
    infected = (
        "module m;\n always @(a) begin\n  y = 2;\n  z = 3;\n  if (a) x = 1;\n end\nendmodule\n"
    )
    assert diff(clean, infected) == (5,)


def test_moved_items_are_host_only_within_their_module():
    clean = "module m;\n assign x = a;\n assign y = b;\nendmodule\nmodule n;\nendmodule\n"
    swapped = "module m;\n assign y = b;\n assign x = a;\nendmodule\nmodule n;\nendmodule\n"
    assert diff(clean, swapped) == ()
    elsewhere = "module m;\n assign y = b;\nendmodule\nmodule n;\n assign x = a;\nendmodule\n"
    assert diff(clean, elsewhere) == (5,)


def test_deletion_only_trojan_marks_the_line_before():
    clean = "module m;\n always @(a) begin\n  x = 0;\n  if (a) x = 1;\n end\nendmodule\n"
    assert diff(clean, clean.replace("  x = 0;\n", "")) == (2,)
    # With an added line the deletion itself is not marked.
    changed = clean.replace("  x = 0;\n", "").replace("endmodule", " assign z = t;\nendmodule")
    assert diff(clean, changed) == (5,)


def test_deletion_at_the_start_of_a_module_marks_the_line_after():
    clean = "module n;\nendmodule\nmodule m;\n assign x = a;\nendmodule\n"
    infected = "module n;\nendmodule\n assign x = a;\nendmodule\n"
    assert diff(clean, infected) == (3,)


def test_files_are_paired_by_module_name_then_by_content():
    host = read("host.v")
    assert diff_lines({"a/host.v": host}, {"b/renamed.v": host}) == {}
    defines = "`define A 1\n`define B 2\n`define C 3\n"
    assert diff_lines({"d.v": defines}, {"e.v": defines + "`define T 4\n"}) == {"e.v": (4,)}
    assert diff_lines({"d.v": defines}, {"t.v": "`define T 4\n"}) == {"t.v": (1,)}


def test_empty_designs():
    assert diff_lines({}, {}) == {}
    assert diff_lines({"m.v": BASE}, {"m.v": "// nothing\n"}) == {}


# ------------------------------------------------------------------------------- nodes
def graphs():
    clean = {"host.v": read("host.v").replace('`include "defs/params.vh"', "")}
    infected = {
        "host.v": read("host_trojan.v").replace('`include "/other/place/params.vh"', ""),
        "trigger.v": read("trigger.v"),
    }
    return clean, infected, build_graph(clean, "host"), build_graph(infected, "host")


def test_node_labels_follow_lines_and_new_signals():
    clean, infected, clean_graph, graph = graphs()
    lines = diff_lines(clean, infected)
    labels = node_labels(graph, lines, clean_graph)
    assert labels.dtype == np.int8 and len(labels) == len(graph.nodes)
    signals = {n.id: int(v) for n, v in zip(graph.nodes, labels, strict=True) if n.type == "signal"}
    assert {name for name, label in signals.items() if label} == {
        "host.count", "host.armed", "host.t0.count", "host.t0.armed",
    }  # fmt: skip
    marked = {(f, n) for f, numbers in lines.items() for n in numbers}
    for node, label in zip(graph.nodes, labels, strict=True):
        if node.type != "signal":
            assert label == ((graph.files[node.file], node.line) in marked)
    # `armed` is an undeclared net: only the comparison with the clean graph finds it.
    without = node_labels(graph, lines)
    found = {n.id for n, a, b in zip(graph.nodes, labels, without, strict=True) if a != b}
    assert found == {"host.armed"}


def test_clean_graph_has_no_positives():
    clean, _, clean_graph, _ = graphs()
    assert not node_labels(clean_graph, diff_lines(clean, clean), clean_graph).any()
    assert not wl_node_labels(clean_graph, clean_graph).any()


def test_wrapper_does_not_make_host_signals_positive():
    """The same module under another instance path is the same host (AES: aes_128 in top)."""
    clean = {"m.v": BASE}
    wrapper = "module top (input clk, input a, input b, output q, output r);\n"
    wrapper += " m HOST (clk, a, b, q, r);\nendmodule\n"
    infected = {"m.v": BASE, "top.v": wrapper}
    clean_graph, graph = build_graph(clean, "m"), build_graph(infected, "top")
    assert not node_labels(graph, {}, clean_graph).any()
    assert node_labels(graph, diff_lines(clean, infected), clean_graph).sum() == 5  # the ports
    signals = sum(n.type == "signal" for n in graph.nodes)
    assert wl_node_labels(clean_graph, graph).sum() >= signals  # the Phase 1 defect


def test_lut_node_is_positive_if_any_entry_is():
    entries = "\n".join(f"   5'd{i}: y <= 8'd{i * 7 % 251};" for i in range(20))
    table = (
        "module t (input clk, input [4:0] s, output reg [7:0] y);\n"
        " always @(posedge clk)\n  case (s)\n"
        f"{entries}\n   default: y <= 0;\n  endcase\nendmodule\n"
    )
    graph = build_graph({"t.v": table})
    (lut,) = (i for i, n in enumerate(graph.nodes) if n.type == "lut")
    assert node_labels(graph, {"t.v": [12]})[lut] == 1
    assert node_labels(graph, {"t.v": [1]})[lut] == 0


def test_wl_labels_do_not_depend_on_earlier_calls():
    """The Phase 1 labeller caches by id(); reused ids must not mix up designs."""
    _, _, clean_graph, graph = graphs()
    expected = wl_node_labels(clean_graph, graph)
    other = build_graph({"m.v": BASE})
    for _ in range(5):
        wl_node_labels(other, other)
        assert (wl_node_labels(clean_graph, graph) == expected).all()


# --------------------------------------------------------------------------- overrides
def benchmark(tmp_path):
    for name, text in (("clean", BASE), ("infected", insert(BASE, 6, " assign t = q;\n")[0])):
        (tmp_path / name).mkdir()
        (tmp_path / name / "m.v").write_text(text, encoding="utf-8")
    return Benchmark("X-T1", "X", "ok", tmp_path / "clean", tmp_path / "infected")


def overrides(tmp_path, **entry):
    path = tmp_path / "overrides.json"
    path.write_text(json.dumps({"benchmarks": {"X-T1": entry}}), encoding="utf-8")
    return path


def test_overrides_add_and_remove_lines(tmp_path):
    bench = benchmark(tmp_path)
    path = overrides(tmp_path, reason="r", exclude={"m.v": [7]}, include={"m.v": [4]})
    assert trusthub_trojan_lines(bench, None) == {"m.v": (7,)}
    assert trusthub_trojan_lines(bench, path) == {"m.v": (4,)}
    path = overrides(tmp_path, reason="r", exclude={"m.v": [7]})
    assert trusthub_trojan_lines(bench, path) == {}


@pytest.mark.parametrize(
    "entry",
    [
        {"exclude": {"m.v": [7]}},
        {"reason": "r", "remove": {}},
        {"reason": "r", "exclude": {"m.v": ["7"]}},
        {"reason": "r", "exclude": {"m.v": [3]}},
        {"reason": "r", "include": {"m.v": [7]}},
    ],
)
def test_bad_overrides_are_rejected(tmp_path, entry):
    with pytest.raises(ValueError, match="X-T1"):
        trusthub_trojan_lines(benchmark(tmp_path), overrides(tmp_path, **entry))


def test_benchmark_without_clean_version_is_rejected():
    with pytest.raises(ValueError, match="needs a clean"):
        trusthub_trojan_lines(Benchmark("Y", "Y", "no_clean", None, None), None)


def test_committed_overrides_are_well_formed():
    known = {b.id for b in load_benchmarks(DATA_DIR)}
    assert set(load_overrides(OVERRIDES)) <= known


@pytest.mark.skipif(not (DATA_DIR / "raw").exists(), reason="Trust-Hub files not downloaded")
def test_trusthub_overrides_fit_the_diff():
    pairs = [b for b in load_benchmarks(DATA_DIR) if b.clean_dir and b.infected_dir]
    lines = {b.id: trusthub_trojan_lines(b, OVERRIDES) for b in pairs}
    assert all(lines.values())
    assert set(lines["AES-T2300"]) == {"aes_128.v", "TSC_and.v"}


# --------------------------------------------------------------------------------- CLI
def run(*argv):
    parser = argparse.ArgumentParser()
    add_cli(parser.add_subparsers(required=True))
    args = parser.parse_args(["label", "diff", *map(str, argv)])
    return args.func(args)


def test_cli_writes_and_prints_labels(tmp_path, capsys):
    bench = benchmark(tmp_path)
    out = tmp_path / "out" / "labels.json"
    argv = ("--clean", bench.clean_dir, "--infected", bench.infected_dir)
    assert run(*argv, "-o", out) == 0
    assert "trojan lines : 1" in capsys.readouterr().out
    assert run(*argv) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed == json.loads(out.read_text(encoding="utf-8"))
    assert printed["trojan_lines"] == {"m.v": [7]}
    single = ("--clean", bench.clean_dir / "m.v", "--infected", bench.infected_dir / "m.v")
    assert run(*single) == 0


def test_cli_reports_missing_input(tmp_path, capsys):
    (tmp_path / "empty").mkdir()
    assert run("--clean", tmp_path / "none", "--infected", tmp_path) == 2
    assert run("--clean", tmp_path / "empty", "--infected", tmp_path) == 2
    assert capsys.readouterr().err.count("error:") == 2
