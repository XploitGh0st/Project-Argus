"""VCD reader."""

import pytest

from argus.formal.vcd import parse_vcd, to_literal

TEXT = """$timescale 1ns $end
$var integer 32 t smt_step $end
$scope module top $end
$var wire 1 ! clk $end
$scope module dut $end
$var wire 4 " count [3:0] $end
$upscope $end
$upscope $end
$enddefinitions $end
$dumpvars
#0
b0 t
0!
b1 "
#10
b1 t
1!
b0 "
b1010 "
#20
bx "
r1.5 q
"""


def test_values_over_time():
    trace = parse_vcd(TEXT)
    assert trace.widths == {"smt_step": 32, "top.clk": 1, "top.dut.count": 4}
    assert trace.names() == ["smt_step", "top.clk", "top.dut.count"]
    assert trace.times == [0, 10, 20]
    assert trace.value("top.dut.count", 5) == "0001"
    assert trace.value("top.dut.count", 10) == "1010"  # the last change at a time wins
    assert trace.value("top.dut.count", 25) == "xxxx"
    assert trace.value("top.clk", -1) is None
    assert trace.first_time("top.clk", "1") == 10
    assert trace.first_time("top.dut.count", "111") is None


def test_errors():
    with pytest.raises(ValueError, match="not a VCD"):
        parse_vcd("hello")
    with pytest.raises(KeyError):
        parse_vcd(TEXT).value("nosuch", 0)


def test_literals():
    assert to_literal("1") == "1'b1"
    assert to_literal("1011111011101111") == "16'hbeef"
    assert to_literal("00001") == "5'h01"
    assert to_literal("1x10") == "4'b1x10"
