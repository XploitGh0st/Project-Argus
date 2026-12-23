import pytest

from argus.datagen.design import DesignError, Reset, analyze, parse_design


def info(text):
    return analyze(parse_design({"d.v": text}))


def test_interface_of_the_fixture(meter_info):
    assert (meter_info.clock, meter_info.clock_edge) == ("clk", "posedge")
    assert meter_info.resets == (Reset("rst_n", active_high=False),)
    assert {p.name: p.width for p in meter_info.outputs} == {"total": 24, "over": 1, "lanes": 4}
    assert [p.name for p in meter_info.data_inputs] == ["take", "sample"]
    assert meter_info.registers == {"total", "last", "state"}


@pytest.mark.parametrize(
    ("test", "expected"),
    [("clear_all", True), ("!clear_all", False), ("clear_all == 1'b0", False)],
)
def test_synchronous_reset_polarity(test, expected):
    text = f"""module m(input c, input clear_all, input [3:0] d, output reg [3:0] q);
      always @(negedge c) if ({test}) q <= 0; else q <= d; endmodule"""
    found = info(text)
    assert found.clock_edge == "negedge"
    assert found.resets == (Reset("clear_all", expected),)


def test_an_enable_is_not_a_reset():
    text = """module m(input c, input en, input [3:0] d, output reg [3:0] q);
      always @(posedge c) if (en) q <= d; endmodule"""
    assert info(text).resets == ()


def test_reset_known_only_by_name():
    text = """module m(input c, input rst_n, input [3:0] d, output reg [3:0] q, output r);
      assign r = rst_n; always @(posedge c) q <= d; endmodule"""
    assert info(text).resets == (Reset("rst_n", False),)


def test_non_ansi_ports_memories_and_body_parameters():
    text = """module m(c, a, q); parameter A = 2; localparam D = 1 << A;
      input c; input [A-1:0] a; output [7:0] q; reg [7:0] q; reg [7:0] mem [0:D-1];
      always @(posedge c) q <= mem[a]; endmodule"""
    found = info(text)
    assert {p.name: p.width for p in found.ports} == {"c": 1, "a": 2, "q": 8}
    assert found.memories == {"mem"}
    assert "mem" not in found.widths


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ("input a, output b); assign b = a;", "no_clock"),
        ("input c, input k, output reg q, r); always @(posedge c) q <= 1; always @(posedge k)"
         " r <= 1;", "multi_clock"),
        ("input c, output reg q); wire g = c; always @(posedge g) q <= 1;", "derived_clock"),
        ("input c, inout q, output reg r); always @(posedge c) r <= q;", "inout_port"),
        ("input c, input d); reg q; always @(posedge c) q <= d;", "no_output"),
        ("input c, output reg [X:0] q); always @(posedge c) q <= 1;", "constant_expression"),
    ],
)  # fmt: skip
def test_designs_the_testbench_cannot_drive(body, reason):
    with pytest.raises(DesignError) as caught:
        info(f"module m({body} endmodule")
    assert caught.value.reason == reason
