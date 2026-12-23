"""Every normalization pass keeps the line count and does its one job."""

import pytest

from argus.frontend import normalize as nz
from argus.frontend.parser import parse_sources


def same_lines(before, after):
    assert before.count("\n") == after.count("\n")
    return after.split("\n")


def test_blank_comments_keeps_strings_and_separates_tokens():
    text = 'a/*x\ny*/b // z\n$display("// no");'
    lines = same_lines(text, nz.blank_comments(text))
    assert lines[0].strip() == "a"
    assert lines[1].split() == ["b"]
    assert lines[2] == '$display("// no");'
    assert nz.blank_comments("a/**/b").split() == ["a", "b"]


def test_ifdef_branches_become_empty_lines():
    text = "`define A\n`ifdef A\n1\n`elsif B\n2\n`else\n3\n`endif\n`ifndef A\n4\n`else\n5\n`endif"
    lines = same_lines(text, nz.expand_macros(text))
    assert [x for x in lines if x] == ["1", "5"]
    assert lines[2] == "1" and lines[11] == "5"


def test_nested_ifdef_in_disabled_branch_stays_disabled():
    text = "`ifdef NO\n`ifndef ALSO_NO\n1\n`else\n2\n`endif\n`endif\n3"
    assert [x for x in same_lines(text, nz.expand_macros(text)) if x] == ["3"]


def test_code_after_endif_is_kept_but_a_label_is_not():
    text = "`ifdef A\nx\n`endif wire w;\n`ifdef A\n`endif A\ny"
    assert [x.strip() for x in same_lines(text, nz.expand_macros(text)) if x] == ["wire w;", "y"]


def test_macros_with_arguments_continuations_and_undef():
    text = (
        "`define MAX(a, b) ((a) > (b) ? (a) \\\n : (b))\n"
        "`define N 4\nx = `MAX(f(1, 2), `N);\n`undef N\ny = `N;"
    )
    log = []
    lines = same_lines(text, nz.expand_macros(text, log))
    assert "".join(lines[3].split()) == "x=((f(1,2))>(4)?(f(1,2)):(4));"
    assert lines[5] == "y = `N;"
    assert any("undefined macro `N" in entry for entry in log)


def test_self_referential_macro_terminates():
    assert nz.expand_macros("`define X `X\n`X").count("\n") == 1


def test_timescale_does_not_swallow_following_lines():
    text = "`timescale 1ns/1ps\n\nmodule t; endmodule"
    assert same_lines(text, nz.expand_macros(text)) == ["", "", "module t; endmodule"]


def test_sized_literals_join_on_one_line_only():
    text = "a = 34'b 0011 + 4 'hF + 8'sd 3;\nb = 2'b\n01;"
    lines = same_lines(text, nz.fix_sized_literals(text))
    assert lines[0] == "a = 34'b0011 + 4'hF + 8'sd3;"


def test_attributes_blanked_but_star_sensitivity_kept():
    text = "(* full_case,\n parallel *) case (a)\nalways @(*) x;\nalways @( * ) y;"
    lines = same_lines(text, nz.blank_attributes(text))
    assert "full" not in lines[0] and "case (a)" in lines[1]
    assert "@(*)" in lines[2] and "@( * )" in lines[3]


def test_empty_ports_get_deterministic_wires_on_the_header_line():
    text = "module t(input a);\n  s u1 (a, , a);\n  s u2 (, a,\n  );\nendmodule"
    lines = same_lines(text, nz.fix_empty_ports(text))
    assert lines[0] == "module t(input a); wire __unconn_u1_1; wire __unconn_u2_0;"
    assert "__unconn_u1_1" in lines[1] and "__unconn_u2_0" in lines[2]
    assert "," not in lines[3]


def test_dummy_wire_names_do_not_depend_on_other_instances():
    host = "module t(input a);\n{extra}  s u1 (a, , a);\nendmodule"
    clean = nz.fix_empty_ports(host.format(extra=""))
    infected = nz.fix_empty_ports(host.format(extra="  s evil (, , a);\n"))
    assert "wire __unconn_u1_1;" in clean and "wire __unconn_u1_1;" in infected


def test_trailing_comma_keeps_layout():
    text = "module t(a, b,\n);\n  s u (.x(a),\n  );\nendmodule"
    lines = same_lines(text, nz.fix_empty_ports(text))
    assert lines[0] == "module t(a, b" and lines[2].rstrip() == "  s u (.x(a)"


def test_implicit_wires_declares_only_undeclared_nets():
    text = (
        "module t(input a, output [1:0] y);\n  wire w;\n"
        "  s #(.P(3)) t0 (.p(a), .q(n1)), t1 (.p({a, n2}), .q(w));\n"
        "  assign n3 = a;\n  assign y[a] = f(a) & u9.x;\n  and (n4, a, w);\nendmodule"
    )
    lines = same_lines(text, nz.add_implicit_wires(text))
    declared = lines[0].split(");", 1)[1].replace("wire", "").replace(";", "").split()
    # The Phase 1 pass also declared the second instance name (t1) and the port names p, q.
    assert declared == ["n1", "n2", "n4", "n3"]


def test_primitive_gates_and_functions():
    text = (
        "module t(input a, output y);\n  function f; input i; f = i; endfunction\n"
        "  not g1 (y, a);\n  assign z = f(a);\nendmodule"
    )
    assert "wire z ;" in nz.add_implicit_wires(text)
    assert parse_sources({"t.v": text}).top_module == "t"


def test_normalize_asserts_the_line_count(monkeypatch):
    monkeypatch.setattr(nz, "fix_empty_ports", lambda text, log=None: text + "\n")
    with pytest.raises(AssertionError, match="empty_ports"):
        nz.normalize_text("module t; endmodule")


def test_module_spans():
    text = "\nmodule a;\nendmodule\nmodule b #(parameter P = 1) (input x);\n\nendmodule\n"
    assert nz.module_spans(text) == {"a": (2, 3), "b": (4, 6)}
