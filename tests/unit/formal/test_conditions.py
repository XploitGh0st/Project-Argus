"""Mapping source lines to conditions."""

from pathlib import Path

import pytest

from argus.formal import Condition, conditions_at, expr_text, guards_at
from argus.formal.conditions import blocking_hazard, declared_signals, missing_modules
from argus.frontend import parse_sources

FIXTURES = Path(__file__).parents[2] / "fixtures" / "verilog"


@pytest.fixture(scope="module")
def guards():
    return parse_sources({"g.v": (FIXTURES / "formal" / "guards.v").read_text()})


def _exprs(found):
    return [c.expr for c in found]


def _line(artifact, text):
    return next(n for n, s in enumerate(artifact.text.split("\n"), 1) if text in s)


def test_if_condition(guards):
    line = _line(guards, "8'h7F")
    found = conditions_at(guards, line)
    assert found == [Condition("g.v", line, "guards", "(a == 8'h7F)")]


def test_payload_line_has_a_guard_but_no_condition(guards):
    line = _line(guards, "y <= ~a")
    assert conditions_at(guards, line) == []
    assert _exprs(guards_at(guards, line)) == ["(a == 8'h7F)"]


def test_case_items(guards):
    wildcard = _exprs(conditions_at(guards, _line(guards, "8'b1???_0001")))
    assert wildcard == ["(((a) | 8'b01110000) == 8'b11110001)"]
    assert _exprs(guards_at(guards, _line(guards, "y <= 8'd1"))) == wildcard
    assert _exprs(conditions_at(guards, _line(guards, "8'd4, 8'd5"))) == [
        "((a) == (8'd4)) || ((a) == (8'd5))"
    ]
    default = _exprs(guards_at(guards, _line(guards, "y <= 8'd3")))
    assert default == [f"!({wildcard[0]} || ((a) == (8'd4)) || ((a) == (8'd5)))"]


def test_else_branch_is_negated():
    text = "module e(input a, output reg q);\nalways @*\nif (a)\nq = 0;\nelse\nq = 1;\nendmodule"
    parsed = parse_sources({"e.v": text})
    assert _exprs(conditions_at(parsed, 3)) == ["a"]
    assert _exprs(guards_at(parsed, 4)) == ["a"]
    assert _exprs(guards_at(parsed, 6)) == ["!(a)"]


def test_assigned_bits_and_ternaries(guards):
    (bits,) = _exprs(conditions_at(guards, _line(guards, "assign w")))
    assert "a[3:0] == 4'd2" in bits
    first = _line(guards, "assign z")
    assert _exprs(conditions_at(guards, first)) == ["(b ^ c)"]
    assert _exprs(guards_at(guards, first + 1)) == ["!((b ^ c))"]


@pytest.mark.parametrize("text", ["v == 8'd9", "i == 3", "assign plain"])
def test_conditions_that_are_not_valid_at_module_scope_are_skipped(guards, text):
    # Function argument, loop variable, indexed part select (misread by pyverilog).
    assert conditions_at(guards, _line(guards, text)) == []


def test_line_outside_any_module(guards):
    assert conditions_at(guards, 10_000) == []
    assert guards_at(guards, 10_000) == []


def test_locations_refer_to_the_original_file():
    files = {
        "a.v": "module a(input x);\nb u(x);\nendmodule\n",
        "b.v": "module b(input x);\n\nwire y = !x;\nassign z = !x;\nendmodule\n",
    }
    parsed = parse_sources(files, "a")
    flat = parsed.line_map.flat_lines("b.v", 4)[0]
    assert conditions_at(parsed, flat) == [Condition("b.v", 4, "b", "(!x)")]


def test_expr_text_round_trips(guards):
    module = guards.ast.description.definitions[0]
    assigns = [i for i in module.items if type(i).__name__ == "Assign"]
    assert expr_text(assigns[1].right) == "((b ^ c)? a[0] : a[1])"


def test_declared_signals(guards):
    found = declared_signals(guards, "guards")
    assert found["b"] is True and found["a"] is False and found["i"] is False
    assert declared_signals(guards, "nosuch") == {}
    memory = parse_sources({"m.v": "module m;\nreg [7:0] mem [0:3];\nreg r;\nendmodule"})
    assert declared_signals(memory, "m") == {"r": True}


def test_missing_modules():
    text = "module t(input a, output b);\nand g(b, a, a);\nvendor_cell u(.i(a));\nendmodule"
    assert missing_modules(parse_sources({"t.v": text})) == ["vendor_cell"]


def test_blocking_hazard():
    text = """module h(input [3:0] a, output reg y);
reg [3:0] t;
always @* begin
  t = a;
  y = 0;
  if (t == 3) y = 1;
  t = 0;
end
endmodule"""
    parsed = parse_sources({"h.v": text})
    (condition,) = conditions_at(parsed, 6)
    assert blocking_hazard(parsed, condition) == {"t"}
    assert blocking_hazard(parsed, Condition("h.v", 6, "h", "a == 3")) == set()
