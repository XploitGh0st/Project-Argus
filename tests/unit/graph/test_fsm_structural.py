"""State registers and counters found by structure."""

from pathlib import Path

import pytest

from argus.frontend import parse_sources
from argus.graph.digraph import build_graph
from argus.graph.fsm import build_cfg
from argus.graph.fsm_structural import analyse_registers, parse_constant

VERILOG = Path(__file__).parents[2] / "fixtures" / "verilog"


def registers(source):
    graph = build_graph(source)
    found = analyse_registers(graph.nodes, graph.edges)
    states = {r.split(".", 1)[1] for r, info in found.items() if info.is_fsm_state}
    counters = {r.split(".", 1)[1] for r, info in found.items() if info.is_counter}
    return states, counters


def test_renamed_state_register_is_found_and_phase_1_misses_it():
    path = VERILOG / "pdg" / "renamed.v"
    artifact = parse_sources(path)
    assert build_cfg(artifact.ast, artifact.top_module).fsms == ()
    assert registers(artifact) == ({"foo"}, set())
    graph = build_graph(artifact)
    transitions = {(e.src, e.dst, e.label) for e in graph.edges if e.kind == "fsm_trans"}
    assert transitions == {
        (f"renamed.{new}", "renamed.foo", f"{old}->{new}")
        for old, new in [
            ("*", "IDLE"), ("IDLE", "IDLE"), ("IDLE", "RUN"), ("RUN", "RUN"), ("RUN", "STOP"),
        ]
    }  # fmt: skip


def test_clock_name_does_not_matter():
    text = (VERILOG / "pdg" / "renamed.v").read_text(encoding="utf-8")
    graph = build_graph({"t.v": text.replace("clk", "tick")})
    before = build_graph({"t.v": text})
    kinds = [[(e.kind, e.label) for e in g.edges] for g in (before, graph)]
    assert kinds[0] == kinds[1] and ("register", "assign") in kinds[0]


def test_one_process_machine_with_literal_states():
    states, _ = registers(VERILOG / "fsm_traffic_light.v")
    assert states == {"state"}


def test_counter_is_not_a_state_machine():
    assert registers(VERILOG / "pdg" / "counter_trigger.v") == (set(), {"ticks"})


def test_wrapping_counter_and_down_counter():
    text = """module t(input clk, input rst, output reg [3:0] up, output reg [3:0] down);
wire [3:0] next = down - 4'd1;
always @(posedge clk)
  if (rst) up <= 0; else if (up == 4'd9) up <= 0; else up <= 1 + up;
always @(posedge clk) down <= next;
endmodule"""
    assert registers({"t.v": text}) == (set(), {"up", "down"})


@pytest.mark.parametrize("clock", ["clk", "tick"])
def test_counter_with_blocking_assignments(clock):
    text = f"""module t(input {clock}, input rst, output reg [3:0] n);
always @(posedge {clock}) begin
  if (rst) n = 4'd0;
  else n = n + 4'd1;
end
endmodule"""
    assert registers({"t.v": text}) == (set(), {"n"})


def test_level_sensitive_counter():
    text = """module t(input clk, input rst, output reg [3:0] n, output reg [3:0] m);
always @(rst, clk) begin
  if (rst == 1) n <= 0;
  else n <= n + 1;
end
always @(*) m = n;
endmodule"""
    assert registers({"t.v": text}) == (set(), {"n"})


def test_constants_without_reading_itself_are_not_a_machine():
    text = """module t(input clk, input [1:0] a, output reg [1:0] r);
always @(posedge clk) case (a) 2'd0: r <= 2'd1; 2'd1: r <= 2'd2; default: r <= 2'd3; endcase
endmodule"""
    assert registers({"t.v": text}) == (set(), set())


def test_big_two_process_machine_with_collapsed_table():
    items = " ".join(f"s == 5'd{i} ? 5'd{(i * 7) % 20} :" for i in range(20))
    text = f"""module t(input clk, output reg [4:0] s);
wire [4:0] n = {items} 5'd0;
always @(posedge clk) s <= n;
endmodule"""
    artifact = parse_sources({"t.v": text})
    assert [n.type for n in build_graph(artifact).nodes if n.type == "lut"] == ["lut"]
    assert registers(artifact) == ({"s"}, set())


@pytest.mark.parametrize(
    ("label", "value", "width", "unknown"),
    [
        ("12", 12, None, 0),
        ("8'hF_f", 255, 8, 0),
        ("4'b1x0?", 8, 4, 0b0101),
        ("'d7", 7, None, 0),
        ("8'bz", 0, 8, 0xFF),
        ("6'o17", 15, 6, 0),
    ],
)
def test_parse_constant(label, value, width, unknown):
    constant = parse_constant(label)
    assert (constant.value, constant.width) == (value, width)
    assert ~constant.care == unknown


def test_parse_constant_rejects_other_labels():
    assert parse_constant("some text") is None and parse_constant("1.5") is None
