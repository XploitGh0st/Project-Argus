"""Script generation and cone analysis, without running any tool."""

import pytest

from argus.formal import Condition, FormalConfig
from argus.formal.design import (
    Cone,
    Hit,
    abstract_script,
    analyze_cone,
    elaborate_script,
    harness,
    instrument,
    parse_hits,
    smt_script,
)
from argus.frontend import parse_sources
from argus.frontend.source import load_sources

TWO = "module a(input x); b u(x); endmodule module b(input [3:0] y); reg r; endmodule\n"


def _condition(module, expr):
    return Condition("t.v", 1, module, expr)


def test_instrument_puts_wires_into_the_right_module():
    artifact = parse_sources({"t.v": TWO}, "a")
    done = instrument(artifact, [_condition("b", "y == 3 && r"), _condition("a", "x")])
    first, second = done.text.split("endmodule")[:2]
    assert "argus_cond_1 = (x ) ? 1'b1 : 1'b0;" in first and "argus_cond_0" not in first
    assert "argus_cond_0 = (y == 3 && r ) ? 1'b1 : 1'b0;" in second
    assert "wire [$bits(y )-1:0] argus_sig_0_0 = y ;" in second
    assert done.signals == (("y", "r"), ("x",))
    assert done.text.count("\n") == artifact.text.count("\n") + 1


def test_instrument_expands_macros_of_the_source():
    unit = load_sources({"t.v": "`define KEY 8'hA5\nmodule m(input [7:0] k);\nendmodule"})
    artifact = parse_sources(unit)
    done = instrument(artifact, [_condition("m", "k == `KEY")], unit.text)
    assert "(k == 8'hA5 )" in done.text


def test_instrument_unknown_module():
    with pytest.raises(KeyError):
        instrument(parse_sources({"t.v": TWO}, "a"), [_condition("nosuch", "1")])


def test_system_tasks_are_removed():
    text = """module m(input c, input [31:0] a);
reg [7:0] rom [0:3]; reg [31:0] r;
initial begin $readmemh("a;b.hex", rom);
  $display("x", a); end
always @(posedge c) if (a) $display("a"); else r <= $signed(a);
endmodule"""
    done = instrument(parse_sources({"m.v": text}), [_condition("m", "a")])
    assert "$display" not in done.text and "$readmemh" not in done.text
    assert "$signed(a)" in done.text
    assert done.notes == ("memory image not loaded",)


def test_parse_hits():
    text = "top/argus_cond_0\ntop/u1.g[0].u2.argus_cond_12\ntop/other\n"
    assert parse_hits(text) == [Hit(0, "top", ""), Hit(12, "top", "u1.g[0].u2")]
    assert parse_hits(text)[1].prefix == "u1.g[0].u2."


def test_scripts_mention_every_hit():
    script = abstract_script([Hit(3, "t", ""), Hit(3, "t", "u1")], 1, 10)
    assert "add -output argus_hits 2" in script
    assert "connect -set argus_hits[1] \\u1.argus_cond_3" in script
    assert "sat -timeout 10 -prove argus_hits 0 -show \\argus_sig_3_0" in script
    elaborate = elaborate_script("top$1", ["vendor"])
    assert "hierarchy -top \\top$1" in elaborate and "delete t:vendor" in elaborate


# ---- a hand-written netlist: two resets, an inverter, an enable that is not a reset
def _cell(kind, inputs, outputs, **parameters):
    return {
        "type": kind,
        "parameters": {k: format(v, "032b") for k, v in parameters.items()},
        "port_directions": {**dict.fromkeys(inputs, "input"), **dict.fromkeys(outputs, "output")},
        "connections": {**inputs, **outputs},
    }


def _netlist(cells, ports, init=None):
    wires = {"state": {"bits": [20, 21], "attributes": {"init": init} if init else {}}}
    return {
        "modules": {
            "top": {
                "ports": {n: {"direction": "input", "bits": b} for n, b in ports.items()},
                "cells": {str(i): c for i, c in enumerate(cells)},
                "netnames": wires,
            }
        }
    }


def test_analyze_async_and_sync_resets():
    cells = [
        _cell("$not", {"A": [3]}, {"Y": [10]}),
        _cell(
            "$adff", {"CLK": [2], "ARST": [10], "D": [5]}, {"Q": [30]},
            CLK_POLARITY=1, ARST_POLARITY=1,
        ),
        _cell(
            "$sdff", {"CLK": [2], "SRST": [4], "D": [5]}, {"Q": [31]},
            CLK_POLARITY=1, SRST_POLARITY=1,
        ),
        _cell("$dff", {"CLK": [2], "D": [5, 5]}, {"Q": [20, 21]}, CLK_POLARITY=1),
    ]  # fmt: skip
    ports = {"clk": [2], "rst_n": [3], "soft_reset": [4], "d": [5]}
    cone = analyze_cone(_netlist(cells, ports))
    assert cone.clock == "clk" and cone.single_clock and cone.other_clocks == ()
    assert cone.resets == {"rst_n": 0, "soft_reset": 1}
    assert cone.state_bits == 4 and cone.unset_bits == 2
    preset = analyze_cone(_netlist(cells, ports, init="1x"))
    assert preset.unset_bits == 1 and preset.preset_bits == 1


def test_load_enable_is_not_taken_for_a_reset():
    def flop(srst, bit):
        pins = {"CLK": [2], "SRST": [srst], "D": [5]}
        return _cell("$sdff", pins, {"Q": [bit]}, CLK_POLARITY=1, SRST_POLARITY=1)

    ports = {"clk": [2], "load": [3], "burst": [4], "d": [5]}
    many = [
        flop(3, 30),
        *(_cell("$dff", {"CLK": [2], "D": [5]}, {"Q": [b]}) for b in range(40, 45)),
    ]
    assert analyze_cone(_netlist(many, ports)).resets == {}
    # If it initializes at least half of the state, it is the design's reset whatever its name.
    assert analyze_cone(_netlist([flop(3, 30), flop(3, 31)], ports)).resets == {"load": 1}


def test_latch_reset_and_second_clock():
    cells = [
        _cell("$or", {"A": [3], "B": [6]}, {"Y": [10]}),
        _cell("$mux", {"A": [5], "B": ["0"], "S": [3]}, {"Y": [11]}),
        _cell("$dlatch", {"EN": [10], "D": [11]}, {"Q": [20]}, EN_POLARITY=1),
        _cell("$dff", {"CLK": [2], "D": [5]}, {"Q": [21]}, CLK_POLARITY=1),
        _cell("$dff", {"CLK": [7], "D": [5]}, {"Q": [22]}, CLK_POLARITY=1),
    ]
    ports = {"clk": [2], "rst": [3], "d": [5], "en": [6], "clk2": [7]}
    cone = analyze_cone(_netlist(cells, ports))
    assert not cone.single_clock
    assert {cone.clock, *cone.other_clocks} == {"clk", "clk2"}
    assert cone.resets == {"rst": 1}


def test_harness_single_clock():
    cone = Cone("t", {"clk": 1, "rst": 1, "d": 8}, "clk", (), True, {"rst": 1}, 8, 0, 0, 0)
    code = harness(cone, 2, 3)
    assert "input [7:0] argus_in_2" in code and "wire [1:0] hits;" in code
    assert "argus_step < 16'd3" in code
    assert "if (in_reset) assume (argus_in_1 == 1'b1);" in code
    assert "argus_held" not in code
    assert "async2sync" in smt_script(cone) and "write_smt2" in smt_script(cone)
    assert "write_smt2" not in smt_script(cone, sby=True)


def test_harness_several_clocks():
    cone = Cone("t", {"c1": 1, "c2": 1, "d": 8}, "c1", ("c2",), False, {}, 8, 0, 0, 0)
    code = harness(cone, 1, 2)
    assert "argus_step < 16'd4" in code  # two steps per cycle
    assert "assume (argus_in_0 == argus_step[0]);" in code
    assert "argus_data = {argus_in_2};" in code  # c2 may change in every step
    assert "clk2fflogic" in smt_script(cone)


@pytest.mark.parametrize(
    "bad", [{"depth": 0}, {"reset_cycles": -1}, {"timeout": 0}, {"max_conditions": 0}]
)
def test_config_is_validated(bad):
    with pytest.raises(ValueError):
        FormalConfig(**bad)
