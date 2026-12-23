"""Control dependence: CFG and post-dominators, digraph edges, and the Phase 1 edges."""

from functools import cache
from pathlib import Path

import pytest

from argus.frontend import parse_sources
from argus.graph.dfg import build_dfg
from argus.graph.digraph import GraphConfig, build_graph
from argus.graph.merge_v1 import merge_graphs
from argus.graph.pdg import build_pdg, root_dependences
from argus.trusthub import design_files, load_benchmarks

ROOT = Path(__file__).parents[3]
VERILOG = ROOT / "tests" / "fixtures" / "verilog"
TRUSTHUB = ROOT / "data" / "trusthub"

#: Fixture -> {(condition, its line, controlled signal, label)}. A signal's line is its
#: declaration.
EXPECTED = {
    "nested_if": {
        ("rst", 2, "q", "direct"),
        ("rst", 2, "seen", "nested"),
        ("arm", 2, "seen", "direct"),
        ("arm", 2, "q", "nested"),
        ("Eq", 9, "q", "direct"),
    },
    "case_default": {
        ("Eq", 7, "y", "direct"),
        ("Eq", 8, "y", "direct"),
        ("Eq", 7, "z", "direct"),
        ("Eq", 8, "z", "direct"),
    },
    "ternary_chain": {
        ("Eq", 4, "y", "direct"),
        ("GreaterThan", 5, "y", "direct"),
        ("en", 2, "r", "direct"),
        ("alt", 2, "r", "direct"),
    },
    "two_always": {
        ("go", 2, "a", "direct"),
        ("stop", 2, "b", "direct"),
        ("go", 2, "b", "direct"),
    },
    "renamed": {
        ("rst", 2, "foo", "direct"),
        ("Eq", 11, "foo_n", "direct"),
        ("Eq", 12, "foo_n", "direct"),
        ("go", 2, "foo_n", "direct"),
        ("done", 2, "foo_n", "direct"),
        ("go", 2, "shadow", "direct"),
    },
    "counter_trigger": {
        ("rst", 2, "ticks", "direct"),
        ("fire", 4, "q", "direct"),
    },
}


@cache  # parsing dominates the time of these tests
def parsed(path):
    return parse_sources(VERILOG / path)


def control_edges(graph):
    at = {n.id: n for n in graph.nodes}
    return [
        (at[e.src].label, at[e.src].line, at[e.dst].label, e.label)
        for e in graph.edges
        if e.kind == "control_dep"
    ]


def pairs(text):
    """{(decision line, assignment line, direct)} of a design."""
    pdg = build_pdg(parse_sources({"t.v": text}).ast)
    return {(d.decision.line, d.assignment.line, d.direct) for d in pdg.dependences()}


@pytest.mark.parametrize("name", EXPECTED)
def test_fixture_edges(name):
    found = control_edges(build_graph(parsed(f"pdg/{name}.v")))
    assert set(found) == EXPECTED[name]
    assert len(found) == len(EXPECTED[name]), "duplicate edges"


def test_branches_on_a_signal_get_the_line_of_their_decision():
    graph = build_graph(parsed("pdg/two_always.v"))
    assert sorted(n.line for n in graph.nodes if n.type == "branch") == [5, 9, 11]


def test_repeated_condition_gets_the_line_inside_its_case_item():
    text = """module t(input clk, input [1:0] s, input a, b, output reg [1:0] n);
always @(posedge clk)
  case (s)
    2'd0: if (a) n <= 2'd1;
          else if (b) n <= 2'd2;
    2'd1: if (b) n <= 2'd3;
    2'd2: n <= a ? 2'd0 :
               b ? 2'd1 : 2'd2;
  endcase
endmodule"""
    graph = build_graph({"t.v": text})
    condition = {e.dst: e.src for e in graph.edges if e.kind == "cond"}
    tested = {
        name: sorted(n.line for n in graph.nodes if condition.get(n.id) == f"t.{name}")
        for name in ("a", "b")
    }
    assert tested == {"a": [4, 7], "b": [5, 6, 8]}


def test_statement_after_a_decision_does_not_depend_on_it():
    text = """module t(input clk, input a, output reg x, output reg y);
always @(posedge clk) begin
  if (a)
    x <= 1;
  y <= 1;
end
endmodule"""
    assert pairs(text) == {(3, 4, True)}


def test_leaving_a_named_block_makes_the_rest_dependent():
    text = """module t(input clk, input a, output reg x, output reg y);
always @(posedge clk) begin
  begin : work
    if (a)
      disable work;
    x <= 1;
  end
  y <= 1;
end
endmodule"""
    assert pairs(text) == {(4, 6, True)}


def test_case_with_default_and_loop():
    text = """module t(input clk, input [1:0] a, output reg [3:0] x, output reg y);
integer i;
always @(posedge clk) begin
  casez (a)
    2'b1?: y <= 1;
    default: y <= 0;
  endcase
  for (i = 0; i < 4; i = i + 1)
    if (a[0])
      x[i] <= 1;
end
endmodule"""
    found = pairs(text)
    assert {(4, 5, True), (4, 6, True), (8, 10, False), (9, 10, True)} <= found
    assert not {p for p in found if p[0] == 4 and p[1] >= 8}


def test_every_cfg_node_has_a_line():
    pdg = build_pdg(parsed("pdg/nested_if.v").ast)
    [block] = pdg.blocks
    assert all(line > 0 for _, line in block.cfg.nodes(data="line"))
    assert (block.module, block.kind, block.line) == ("nested_if", "always", 4)


def test_function_and_instance_argument():
    text = """module t(input c, input [3:0] a, output [3:0] y, output [3:0] z);
function [3:0] f;
  input [3:0] v;
  if (v[0]) f = 4'd1;
  else f = v;
endfunction
assign y = f(a);
leaf u(.p(c ? a : 4'd2), .q(z));
endmodule
module leaf(input [3:0] p, output [3:0] q);
assign q = p;
endmodule"""
    graph = build_graph({"t.v": text})
    found = {(line, target) for _, line, target, _ in control_edges(graph)}
    assert found == {(4, "f"), (1, "p")}


def test_edges_in_every_instance():
    text = """module top(input clk, input [1:0] g, input d, output [1:0] q);
leaf u0(clk, g[0], d, q[0]);
leaf u1(clk, g[1], d, q[1]);
endmodule
module leaf(input clk, input en, input d, output reg r);
always @(posedge clk) if (en) r <= d;
endmodule"""
    graph = build_graph({"t.v": text})
    edges = {(e.src, e.dst) for e in graph.edges if e.kind == "control_dep"}
    assert edges == {("top.u0.en", "top.u0.r"), ("top.u1.en", "top.u1.r")}


def test_collapsed_table_depends_on_its_selector():
    graph = build_graph(parsed("provenance/case_big.v"))
    assert [(s, t) for s, _, t, _ in control_edges(graph)] == [("sel", "y")]


def phase_1_edges(dfg):
    merged = merge_graphs({"fsms": []}, dfg.to_dict())
    return sorted((e.src, e.dst) for e in merged.edges if e.kind == "control_dep")


@pytest.mark.parametrize(
    "path",
    [
        "fsm_traffic_light.v",
        "trojan_trigger.v",
        "provenance/case_big.v",
        *(f"pdg/{name}.v" for name in EXPECTED),
    ],
)
def test_root_dependences_equal_phase_1(path):
    artifact = parsed(path)
    dfg = build_dfg(artifact.ast, artifact.top_module)
    assert root_dependences(dfg) == phase_1_edges(dfg)


@pytest.mark.skipif(
    not (TRUSTHUB / "raw" / "RS232-T100").is_dir(), reason="Trust-Hub benchmarks not downloaded"
)
def test_root_dependences_equal_phase_1_on_rs232():
    [folder] = [b.infected_dir for b in load_benchmarks(TRUSTHUB) if b.id == "RS232-T100"]
    artifact = parse_sources(design_files(folder), include_dirs=[folder])
    dfg = build_dfg(artifact.ast, artifact.top_module)
    expected = phase_1_edges(dfg)
    assert expected and root_dependences(dfg) == expected
    graph = build_graph(artifact, config=GraphConfig(collapse_tables_from=None))
    stored = sorted((e.src, e.dst) for e in graph.edges if e.kind == "control_dep_v1")
    assert stored == expected
