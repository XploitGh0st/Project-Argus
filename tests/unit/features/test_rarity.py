"""Rarity v2: P(true) of conditions."""

import numpy as np
import pytest

from argus.features.rarity import RARITY_COLUMNS, Probabilities, rarity, rarity_matrix
from argus.features.structural import GraphIndex
from argus.graph.digraph import build_graph

PORTS = """input clk, input [3:0] a, input [3:0] b, input [2:0] c, input e, input [31:0] w,
input [127:0] k, input [1:0] i, input [29:0] v"""

#: Expression -> (P(true), exact). The counts were checked by hand or with a truth table.
EXPRESSIONS = {
    "a == 4'd3": (1 / 16, True),
    "a != 4'd3": (15 / 16, True),
    "w == 32'hDEADBEEF": (2.0**-32, True),
    "k == 128'h1": (2.0**-128, True),
    "w[15:8] == 8'h7F": (2.0**-8, True),
    "k[7:0] == 8'h7F && k[15:8] == 8'h01": (2.0**-16, True),
    "a < 4'd3": (3 / 16, True),
    "a >= b": (136 / 256, True),
    "a == a": (1.0, True),
    "a > 4'd3 && a[0]": (6 / 16, True),  # 5, 7, 9, 11, 13, 15
    "a == 4'd1 || a == 4'd2": (2 / 16, True),
    "a == 4'd1 && a == 4'd2": (0.0, True),
    "&a": (1 / 16, True),
    "^a": (1 / 2, True),
    "!(|c)": (1 / 8, True),
    "a + 4'd1 == 4'd0": (1 / 16, True),
    "a + 1 == 0": (0.0, True),  # 32-bit sum, no overflow
    "{a, b} == 8'd9": (1 / 256, True),
    "(e ? a : b) == 4'd0": (1 / 16, True),
    "a[i]": (1 / 2, True),
    "a[i] && a == 4'd1": (1 / 64, True),
    "(a >> 2) == 4'd0": (4 / 16, True),
    "a": (15 / 16, True),
    "(v == 30'd5) || (v == 30'd6)": (2 * 2.0**-30 - 2.0**-60, False),  # cone above 20 bits
}


@pytest.fixture(scope="module")
def conditions():
    """The condition node of ``if (<expression>)`` for every expression."""
    outputs = ", ".join(f"output reg y{i}" for i in range(len(EXPRESSIONS)))
    blocks = "\n".join(
        f"always @(posedge clk) if ({text}) y{i} <= e;" for i, text in enumerate(EXPRESSIONS)
    )
    graph = build_graph({"t.v": f"module t({PORTS}, {outputs});\n{blocks}\nendmodule"})
    index = GraphIndex(graph)
    probabilities = Probabilities(index)
    found = {}
    for i, text in enumerate(EXPRESSIONS):
        [branch] = index.next_values[index.position[f"t.y{i}"]]
        condition = index.operand(branch, "COND")
        assert condition is not None
        found[text] = probabilities(condition)
    return found


@pytest.mark.parametrize("text", EXPRESSIONS)
def test_probability(conditions, text):
    true, false, exact = conditions[text]
    expected, is_exact = EXPRESSIONS[text]
    assert exact == is_exact
    assert true == pytest.approx(expected, rel=1e-9, abs=0)
    assert true + false == pytest.approx(1.0)


def test_rarity_scale():
    assert rarity(1.0) == 0.0
    assert rarity(2.0**-32) == 0.5
    assert rarity(2.0**-200) == 1.0
    assert rarity(0.0) == 1.0


def column(graph, name):
    values = rarity_matrix(GraphIndex(graph))[:, RARITY_COLUMNS.index(name)]
    return {n.id: float(v) for n, v in zip(graph.nodes, values, strict=True)}


def test_nested_rare_conditions_add_up_on_the_path():
    text = """module t(input clk, input [7:0] a, input [7:0] b, output reg q, output reg [7:0] s);
parameter ON = 1;
wire hit = (a == 8'd1) & (b == 8'd2);
always @(posedge clk) if (a == 8'd3) begin if (b != 8'd4) s <= a; else s <= 8'd77; end
always @(posedge clk) if (ON) q <= hit;
endmodule"""
    graph = build_graph({"t.v": text})
    true = column(graph, "rarity2_true")
    assert true["t.hit"] == pytest.approx(16 / 64)
    assert true["t.ON"] == 0.0  # a parameter is not an event
    path = column(graph, "rarity2_path")
    [rare] = [n.id for n in graph.nodes if n.label == "8'd77"]
    assert path[rare] == pytest.approx(16 / 64, rel=1e-6)
    update = column(graph, "rarity2_update")
    assert update["t.s"] == pytest.approx(16 / 64, rel=1e-6)
    assert update["t.q"] == 0.0


def test_enumeration_and_propagation_agree_when_operands_are_independent():
    text = """module t(input clk, input [9:0] a, input [9:0] b, output reg q);
always @(posedge clk) if ((a < 10'd100) && !(b > 10'd1000)) q <= 1;
endmodule"""
    index = GraphIndex(build_graph({"t.v": text}))
    [branch] = index.next_values[index.position["t.q"]]
    condition = index.operand(branch, "COND")
    for limit in (0, 20):
        true, _, exact = Probabilities(index, max_cone_bits=limit)(condition)
        assert exact and true == pytest.approx(100 / 1024 * 1001 / 1024)


def test_combinational_loop_and_latch_do_not_hang():
    text = """module t(input en, input d, output q, output reg l);
wire r, s;
assign s = !(r | en);
assign r = !(s | d);
assign q = s && r;
always @(*) if (en) l = d;
endmodule"""
    values = rarity_matrix(GraphIndex(build_graph({"t.v": text})))
    assert np.isfinite(values).all() and values.max() <= 1.0 and values.min() >= 0.0


@pytest.mark.parametrize("declared, part", [("[8:1]", "[8:5]"), ("[1:48]", "[43:48]")])
def test_part_select_of_a_range_that_does_not_start_at_zero(declared, part):
    # The declared range is not in the graph; the result must be a guess, not a crash or a huge
    # table.
    text = f"""module t(input clk, input {declared} a, input {declared} b, output reg q);
wire {declared} w;
assign w = a ^ b;
always @(posedge clk) if (w{part} == 4'h5 && w{part} != 4'h3) q <= 1;
endmodule"""
    values = rarity_matrix(GraphIndex(build_graph({"t.v": text})))
    assert np.isfinite(values).all() and values.max() <= 1.0 and values.min() >= 0.0
