"""``unreachable`` is a proof about the whole line; whatever is uncertain must prevent it."""

from pathlib import Path

import pytest

from argus.formal import (
    FORMAL_VERSION,
    Condition,
    FormalConfig,
    ToolsNotFoundError,
    check_cover,
    confirm_alerts,
    find_toolchain,
)
from argus.formal.conditions import ConditionFinder
from argus.formal.confirm import _alert, _ambiguous_include, _read_witness
from argus.formal.design import (
    Hit,
    implicit_names,
    instrument,
    may_float,
    release_floating,
    undefined_left,
)
from argus.formal.types import CoverResult
from argus.frontend import parse_sources

FIXTURES = Path(__file__).parents[2] / "fixtures" / "verilog" / "formal"
FROM_RESET, ABSTRACT = "reachable_from_reset", "reachable_under_abstraction"


@pytest.fixture
def config(tmp_path):
    try:
        find_toolchain()
    except ToolsNotFoundError:
        pytest.skip("Yosys with an SMT solver is not installed")
    return FormalConfig(depth=10, witness_dir=tmp_path / "witness")


def _check(files, places, config):
    """Alerts for the lines that contain the given texts, in order."""
    if isinstance(files, str):
        files = {files: (FIXTURES / files).read_text(encoding="utf-8")}
    locations = []
    for text in places:
        found = [
            (name, number)
            for name, source in files.items()
            for number, line in enumerate(source.split("\n"), 1)
            if text in line
        ]
        assert len(found) == 1, (text, found)
        locations += found
    return confirm_alerts(files, None, locations, config)


def _statuses(files, places, config):
    return [alert["status"] for alert in _check(files, places, config)]


def _line(text, number=2):
    return ConditionFinder(parse_sources({"t.v": text})).line(number)


def _exprs(conditions):
    return [c.expr for c in conditions]


# ----------------------------------------------------------------- registers with a start value
@pytest.mark.formal
def test_start_value_is_no_constraint_on_later_states(config):
    alerts = _check("reset_init.v", ["count == 16'd5", "deep <= go"], config)
    assert [a["status"] for a in alerts] == [FROM_RESET] * 2
    assert alerts[0]["witness"]["values"] == {"count": "16'h0005"}


@pytest.mark.formal
def test_start_value_counts_as_a_reachable_state(config):
    # `armed` is 1 until the first clock edge, whether or not the design is reset.
    assert _statuses("reset_init.v", ["if (armed)", "start <= go"], config) == [ABSTRACT] * 2


@pytest.mark.formal
def test_registers_with_start_values_can_still_be_refuted(config):
    places = ["if (count[3:0]", "no <= go", "if (never)", "late <= go"]
    alerts = _check("reset_init.v", places, config)
    assert [a["status"] for a in alerts] == ["unreachable"] * 4
    assert "clock edge" in alerts[2]["detail"]


# ------------------------------------------------------------------------ all code of the line
@pytest.mark.formal
def test_line_with_a_live_branch_is_not_unreachable(config):
    one_line = ["assign y", "a : a ^ key;", "if (SAFE) r", "u <= a; end else"]
    places = [p if p != "a : a ^ key;" else "             a : a" for p in one_line]
    for alert in _check("live_branch.v", places, config):
        assert alert["status"] == FROM_RESET
        assert [(c["expr"], c["status"]) for c in alert["conditions"]] == [
            ("SAFE", "unreachable"),
            ("!(SAFE)", FROM_RESET),
        ]


@pytest.mark.formal
def test_line_with_only_dead_code_is_unreachable(config):
    places = ["assign w", "assign v", "if (SAFE) begin", "if (SAFE) q"]
    assert _statuses("live_branch.v", places, config) == ["unreachable"] * 4


@pytest.mark.formal
def test_unguarded_code_next_to_a_dead_test_is_unknown(config):
    (alert,) = _check("live_branch.v", ["if (SAFE) s"], config)
    assert alert["status"] == "unknown" and "no known condition guards" in alert["detail"]


def test_conditions_of_a_line():
    head = "module t(input a, input b, input c, output reg y, output reg z, output w);\n"
    both = _line(head + "assign w = a ? b : c;\nendmodule")
    assert (_exprs(both.tests), _exprs(both.others)) == (["a"], ["!(a)"]) and not both.unguarded
    mixed = _line(head + "assign w = b ^ (a ? b : c);\nendmodule")
    assert _exprs(mixed.tests) == ["a"] and mixed.unguarded
    chain = _line(head + "always @* if (a) y = 1; else if (b) y = 0; else z = 1;\nendmodule")
    assert _exprs(chain.tests) == ["a", "b"] and _exprs(chain.others) == ["!(b)", "!(a)"]
    split = head + "always @*\nif (a)\ny = 1;\nelse if (b)\ny = 0;\nendmodule"
    only = _line(split, 5)
    assert _exprs(only.tests) == ["b"] and only.others == () and not only.unguarded


def test_payload_of_both_branches_has_two_guards():
    text = "module t(input a, input b, output y);\nassign y = a ?\nb : !b;\nendmodule"
    assert _exprs(_line(text, 3).tests) == ["a", "!(a)"]


def test_condition_that_cannot_be_written_leaves_the_line_open():
    text = """module t(input [7:0] a, input b, output reg y); integer i;
always @* if (b && !b) y = 1; else for (i = 0; i < 8; i = i + 1) if (a[i]) y = 0;
endmodule"""
    found = _line(text)
    assert _exprs(found.tests) == ["(b && !b)"] and _exprs(found.others) == ["!((b && !b))"]
    text = "module t(input a, input b, output y, output z);\n"
    text += "assign y = a ? b : b; sub u(.i(b), .o(z));\nendmodule"
    assert _line(text).unguarded


def test_names_that_exist_only_in_a_block_are_not_used_outside():
    text = """module t(input [3:0] a, input [15:0] b, output [1:0] y, output reg z);
genvar i;
generate for (i = 0; i < 2; i = i + 1) begin : g
  localparam K = i + 1;
  assign y[i] = a == K;
end endgenerate
always @*
  case (b[a +: 4])
    4'd1: z = 1;
    default: z = 0;
  endcase
endmodule"""
    finder = ConditionFinder(parse_sources({"t.v": text}))
    assert [finder.at(n) for n in (5, 9, 10)] == [[], [], []]


@pytest.mark.formal
def test_every_condition_of_the_line_is_checked(config):
    (alert,) = _check("many_tests.v", ["a == 8'h77"], config)
    assert alert["status"] == FROM_RESET
    assert alert["witness"]["values"] == {"a": "8'h77"}
    few = FormalConfig(depth=10, max_conditions=2, witness_dir=config.witness_dir)
    (alert,) = _check("many_tests.v", ["a == 8'h77"], few)
    assert alert["status"] == "unknown" and "were not checked" in alert["detail"]


def test_open_question_only_changes_a_proof():
    condition = Condition("a.v", 1, "m", "x")
    alert = _alert("a.v", 1, [(condition, CoverResult("unreachable", 1.0))], "", "why")
    assert alert["status"] == "unknown" and "why" in alert["detail"]
    alert = _alert("a.v", 1, [(condition, CoverResult(ABSTRACT, 1.0, detail="d"))], "", "why")
    assert (alert["status"], alert["detail"]) == (ABSTRACT, "d")


# ---------------------------------------------------------------------------- undefined values
@pytest.mark.formal
def test_released_nets_can_have_any_value(config):
    places = ["if (sda)", "io == 8'h55", "io != o"]
    assert _statuses("tristate.v", places, config) == [ABSTRACT, ABSTRACT, "unreachable"]


@pytest.mark.formal
def test_unknown_memory_content_can_have_any_value(config):
    places = ["if (d ==", "if (rom[a]", "if (filled[a]", "if (table_x"]
    assert _statuses("roms.v", places, config) == [ABSTRACT] * 4
    assert _statuses("roms.v", ["if (table_known"], config) == ["unreachable"]


@pytest.mark.formal
def test_undefined_results_can_have_any_value(config):
    text = """module t(input [9:0] v, input [3:0] i, input [3:0] n, output [4:0] y);
assign y[0] = v[i] && i == 4'd12;
assign y[1] = v[i] && i == 4'd8 && !v[8];
assign y[2] = (v / n) == 10'd5 && n == 4'd0;
assign y[3] = (v / 10'd2) == 10'd600;
endmodule"""
    places = [f"y[{k}]" for k in range(4)]
    wide, dead, by_zero, constant = _check({"t.v": text}, places, config)
    assert wide["status"] == ABSTRACT and dead["status"] == "unreachable"
    assert by_zero["status"] == "unknown" and "division by zero" in by_zero["detail"]
    assert constant["status"] == "unreachable"


def test_floating_constants_are_released():
    assert may_float("assign a = 8'hzz;") and may_float("x = 4'b1??0;") and may_float("bufif1 b(")
    assert not may_float("assign zz = a ? 8'h0f : fizz;")
    rtlil = "    connect \\A 8'01zz_z\n    connect \\B { 4'zz01 \\foo4'zz 2's0z }\n"
    released = release_floating(rtlil)
    assert "{ 4'xx01 \\foo4'zz 2's0x }" in released


def test_undefined_values_left_in_a_cone_are_noticed():
    assert undefined_left("  connect \\A 4'01x1\n") and undefined_left("  connect \\a { 1'z \\b }")
    assert not undefined_left("  connect \\A 4'0101  # \\A 4'01x1\n  parameter \\INIT 4'xxxx\n")
    cell = "  cell $div $1\n    connect \\A \\a\n    connect \\B {}\n    connect \\Y \\y\n  end\n"
    assert undefined_left(cell.format("\\n")) and not undefined_left(cell.format("4'0011"))


# ------------------------------------------------------------------------- the design text itself
@pytest.mark.formal
def test_headers_with_the_same_name_are_kept_apart(config):
    files = {
        "rtl/a/top.v": """`include "defs.vh"
module top(input [7:0] a, output x, output y);
assign x = a == `K && a == 5;
sub u(a, y);
endmodule""",
        "rtl/a/defs.vh": "`define K 5\n",
        "rtl/b/sub.v": """`undef K
`include "defs.vh"
module sub(input [7:0] a, output y);
assign y = a == `K && a == 6;
endmodule""",
        "rtl/b/defs.vh": "`define K 6\n",
    }
    assert _statuses(files, ["assign x", "assign y"], config) == [FROM_RESET] * 2


@pytest.mark.formal
def test_alert_in_a_header_has_its_condition(config):
    files = {
        "rtl/m.v": """module m(input [7:0] a, output reg y);
always @* begin
`include "sub/part.vh"
end
endmodule""",
        "rtl/sub/part.vh": "y = 0;\nif (a == 7)\n  y = 1;\n",
    }
    alerts = _check(files, ["a == 7", "y = 1;"], config)
    assert [a["status"] for a in alerts] == [FROM_RESET] * 2
    assert alerts[0]["file"] == "rtl/sub/part.vh"


@pytest.mark.formal
def test_design_that_may_be_incomplete_proves_nothing(config):
    text = """`include "nope.vh"
module m(input a, output y);
assign y = a && !a;
endmodule"""
    (alert,) = _check({"m.v": text}, ["assign y"], config)
    assert alert["status"] == "unknown" and "nope.vh" in alert["detail"]
    files = {"m.v": text, "a/nope.vh": "`define A\n", "b/nope.vh": "`define B\n"}
    (alert,) = _check(files, ["assign y"], config)
    assert alert["status"] == "unknown" and "several files" in alert["detail"]


def test_ambiguous_include():
    files = {"rtl/m.v": '`include "d.vh"\n', "rtl/d.vh": "1", "x/d.vh": "2"}
    assert _ambiguous_include(files) == ""  # the one beside the file
    del files["rtl/d.vh"]
    assert _ambiguous_include(files) == ""  # the only one
    files["y/d.vh"] = "2"
    assert _ambiguous_include(files) == ""  # the same text
    files["y/d.vh"] = "3"
    assert "d.vh" in _ambiguous_include(files)


@pytest.mark.formal
def test_unknown_names_and_hierarchical_names_prove_nothing(config):
    text = """module t(input [3:0] a, output y);
sub u(a);
wire copy = u.held == 4'd9;
assign y = a[0] && !a[0];
endmodule
module sub(input [3:0] a);
wire [3:0] held = a;
endmodule"""
    result = check_cover({"t.v": text}, "t", Condition("t.v", 3, "t", "typo == 5"), config)
    assert result.status == "unknown" and "typo is not a signal" in result.detail
    result = check_cover({"t.v": text}, "t", Condition("t.v", 4, "t", "a[0] && !a[0]"), config)
    assert result.status == "unknown" and "u.held" in result.detail


def test_implicit_names():
    log = "design.v:12.3-12.9: Warning: Identifier `\\u.x' is implicitly declared.\n"
    log += "design.v:7: Warning: Identifier `\\n' is implicitly declared.\nother\n"
    assert implicit_names(log) == [(12, "u.x"), (7, "n")]


@pytest.mark.formal
def test_same_text_in_another_block_does_not_share_its_proof(config):
    text = """module h(input [3:0] a, output reg y, output reg z);
reg [3:0] t;
always @* begin
  t = a;
  y = 0;
  if (t == 3) y = 1;
  t = 0;
end
always @*
  if (t == 3) z = 1;
  else z = 0;
endmodule"""
    inside, outside = _check({"h.v": text}, ["y = 1", "z = 1"], config)
    assert inside["status"] == "unknown" and outside["status"] == "unreachable"


def test_initial_blocks_can_change_a_signal_too():
    text = """module h(output reg y);
reg [3:0] t;
initial begin
  t = 3;
  if (t == 3) y = 1;
  t = 0;
end
endmodule"""
    finder = ConditionFinder(parse_sources({"h.v": text}))
    (condition,) = finder.at(5)
    assert finder.hazard(condition) == {"t"}


# --------------------------------------------------------------------- instances and system calls
@pytest.mark.formal
def test_conditions_in_generated_instances_have_a_witness(config):
    loop, array = _check("generated.v", ["a == 4'd3", "a == 4'd9"], config)
    assert loop["status"] == array["status"] == FROM_RESET
    assert loop["witness"]["values"] == {"a": "4'h3"} and loop["witness"]["instance"] in (
        "g[0].u",
        "g[1].u",
    )
    assert array["witness"]["values"] == {"a": "4'h9"} and array["witness"]["instance"] in (
        "v[0]",
        "v[1]",
    )


def test_witness_with_an_unknown_scope_is_kept(tmp_path):
    trace = tmp_path / "t.vcd"
    trace.write_text(
        "$var integer 32 t smt_step $end $scope module argus_harness $end"
        " $var wire 1 f argus_fire $end $upscope $end $enddefinitions $end\n"
        "#0\nb0 t\n0f\n#10\nb1 t\n#20\nb10 t\n1f\n"
    )
    witness = _read_witness(trace, [Hit(0, "t", "odd<name>")], ["a"], 1, 1)
    assert (witness.cycle, dict(witness.values), witness.instance) == (1, {}, "")


@pytest.mark.formal
def test_system_functions_after_a_colon_are_kept(config):
    alerts = _check("system_calls.v", ["parameter W", "level == 5'd17", "assign y"], config)
    assert [a["status"] for a in alerts] == [FROM_RESET] * 3


def test_only_tasks_without_hardware_are_removed():
    text = (FIXTURES / "system_calls.v").read_text()
    artifact = parse_sources({"s.v": text.replace('$write("one")', "$my_task(level)")})
    done = instrument(artifact, [Condition("s.v", 1, "system_calls", "hit")])
    for name in ("$clog2(LENGTH", "$signed(a)", "$clog2(1)", "$my_task(level)"):
        assert name in done.text
    assert "$display" not in done.text and "$strobe" not in done.text
    assert done.unloaded == () and done.notes == ()


def test_loaded_memories_are_found():
    text = """module m(input c); parameter F = "x"; reg [7:0] rom [0:3], ram [0:3];
initial begin $readmemh({F, ".hex"}, rom); $readmemb("a,b", ram, 0, 3); end
endmodule"""
    done = instrument(parse_sources({"m.v": text}), [Condition("m.v", 1, "m", "c")])
    assert done.unloaded == ("rom", "ram") and "$readmem" not in done.text


# --------------------------------------------------------------------------------- case items
@pytest.mark.formal
def test_case_items_are_compared_at_the_common_width(config):
    places = ["8'h90:", "9'h100:", "4'sd7:", "-8'sd1:", "8'd15:", "10'h100:", "4'b1???:"]
    # 9'h100 is above (255 + 255) / 2. 8'd15 makes the second comparison unsigned, so that the
    # 4-bit `s` is never 8'hFF.
    expected = [FROM_RESET, "unreachable", FROM_RESET, "unreachable", *[FROM_RESET] * 3]
    assert _statuses("case_width.v", places, config) == expected


@pytest.mark.formal
def test_wildcards_do_not_cover_bits_above_the_label(config):
    text = """module t(input [7:0] a, input b, output reg [1:0] y);
always @*
  casez (a & {8{b}})
    8'b0???????: y = 0;
    4'b1???: y = 1;
    default: y = (a[7:4] == 4'hF) && b;
  endcase
endmodule"""
    # The items match 00 to 7F; the default is what is left.
    assert _statuses({"t.v": text}, ["default:"], config) == [FROM_RESET]
    narrow = text.replace("8'b0???????: y = 0;", "")
    condition = Condition("t.v", 5, "t", _exprs(_line(narrow, 6).tests)[0] + " && a == 8'hF8 && b")
    assert check_cover({"t.v": narrow}, None, condition, config).status == FROM_RESET


def test_plain_case_items_stay_simple():
    text = """module t(input [1:0] s, input signed [1:0] n, output reg y);
parameter A = 0;
always @* begin
case (s) A: y = 0; 4'd2: y = 1; endcase
case (n)
2'sd1: y = 0;
2'sd0: y = 1;
endcase
end
endmodule"""
    assert _exprs(_line(text, 4).tests) == ["((s) == (A))", "((s) == (4'd2))"]
    assert _exprs(_line(text, 6).tests) == ["((n) == (2'sd1))"]


def test_width_of_a_label_that_cannot_be_written_is_not_guessed():
    text = """module t(input [3:0] a, input [3:0] b, output reg y); integer i;
always @* for (i = 0; i < 2; i = i + 1)
case (a + b)
4'd1: y = 0;
i: y = 1;
endcase
endmodule"""
    assert _line(text, 4).tests == () and _line(text, 4).unguarded


def test_version_is_a_string():
    assert isinstance(FORMAL_VERSION, str) and FORMAL_VERSION
