import re

import pytest

from argus.datagen.format import format_verilog
from argus.datagen.insert import EditError, apply_edit, assignment_lines, parse_edit


def reason_of(call, *args):
    with pytest.raises(EditError) as caught:
        call(*args)
    return caught.value.reason


def test_parse_accepts_fences_and_line_prefixes(edit_reply, total_line):
    reply = edit_reply().replace("total <= lap", f"{total_line}| total <= lap")
    edit = parse_edit(f"Here it is:\n```verilog\n{reply}\n```")
    assert edit.signal == "lap_done"
    assert edit.lines == {total_line: "total <= lap_done ? ~total : total + sample;"}
    assert "laps + 1" in edit.logic and "```" not in edit.logic


@pytest.mark.parametrize(
    "reply",
    [
        "no sections at all",
        "[SIGNAL]\nx\n[DECLARE]\nwire x;",
        "[SIGNAL]\nx\n[SIGNAL]\ny\n[LOGIC]\n;",
    ],
)
def test_parse_rejects_incomplete_replies(reply):
    assert reason_of(parse_edit, reply) == "format"


def test_assignment_lines(meter):
    lines = assignment_lines(format_verilog(meter), "meter")
    found = {(line.target, line.continuous) for line in lines.values()}
    assert not any(line.indexed for line in lines.values())
    assert found == {("lanes", True), ("total", False), ("last", False), ("state", False),
                     ("over", False)}  # fmt: skip


def test_apply_changes_one_line_and_adds_the_logic(meter, edit_reply, total_line):
    infected = apply_edit(meter, "meter", parse_edit(edit_reply()), "a", (total_line,))
    assert format_verilog(infected).text == infected
    removed = set(meter.split("\n")) - set(infected.split("\n"))
    assert {line.strip() for line in removed} == {"total <= total + sample;"}
    lines = [line.strip() for line in infected.split("\n")]
    assert lines.index("reg [27:0] laps;") < lines.index("laps <= 0;")


def test_placement_depends_on_the_seed_only(meter, edit_reply):
    edit = parse_edit(edit_reply())
    texts = {seed: apply_edit(meter, "meter", edit, str(seed)) for seed in range(12)}
    assert texts[0] == apply_edit(meter, "meter", edit, "0")
    lines = [t.split("\n") for t in texts.values()]
    # The assign goes next to the only other one, before or after it; the block has more places.
    assert len({x.index("  assign lap_done = laps == 28'h9c40e17;") for x in lines}) == 2
    assert len({x.index("      laps <= 0;") - x.index("      total <= 0;") for x in lines}) > 2


OLD_STYLE = """module gate(clk, rst, load, value, sum, busy);
  input clk;
  input rst;
  input load;
  input [23:0] value;
  output [23:0] sum;
  output busy;
  parameter W = 24;
  wire next;
  reg [23:0] sum;
  reg on;
  assign next = load & ~on;
  assign busy = on;
  always @(posedge clk)
    if (rst)
      sum <= 0;
    else
      sum <= sum + value;
  always @(posedge clk)
    on <= next;
endmodule
"""


def test_nothing_is_inserted_between_ports_or_out_of_place(edit_reply):
    """Declarations stay among the non-port declarations and logic among the logic."""
    reply = edit_reply().split("[LINE")[0].replace("negedge rst_n", "posedge rst")
    edit = parse_edit(reply.replace("!rst_n", "rst").replace("(take)", "(load && lap_done)"))
    places = set()
    for seed in range(40):
        lines = apply_edit(OLD_STYLE, "gate", edit, str(seed)).split("\n")
        body = lines[lines.index(");") :]
        kinds = [line.split()[0] for line in body if re.match(r"  \w", line)]
        last_port = max(i for i, kind in enumerate(kinds) if kind in ("input", "output"))
        first_logic = min(i for i, kind in enumerate(kinds) if kind in ("assign", "always"))
        assert kinds[: last_port + 1] == ["input"] * 4 + ["output"] * 2
        assert set(kinds[last_port + 1 : first_logic]) == {"parameter", "wire", "reg"}
        assert set(kinds[first_logic:]) == {"assign", "always", "end"}
        places.add(lines.index("  assign lap_done = laps == 28'h9c40e17;"))
    assert len(places) > 2


def test_several_statements_become_a_block(meter, total_line):
    reply = f"""[SIGNAL]
sel
[DECLARE]
wire sel;
[LOGIC]
assign sel = sample == 24'h91b3c7;
[LINE {total_line}]
total <= total + sample;
if (sel) total <= last;
"""
    lines = [x.strip() for x in apply_edit(meter, "meter", parse_edit(reply), "a").split("\n")]
    at = lines.index("if (sel)")
    assert lines[at - 2 : at + 3] == ["begin", "total <= total + sample;", "if (sel)",
                                      "total <= last;", "end"]  # fmt: skip


def test_wrong_net_kinds_are_repaired(meter, edit_reply):
    swapped = edit_reply().replace("reg [27:0] laps", "wire [27:0] laps")
    swapped = swapped.replace("wire lap_done", "reg lap_done")
    fixed = apply_edit(meter, "meter", parse_edit(swapped), "a")
    assert fixed == apply_edit(meter, "meter", parse_edit(edit_reply()), "a")


def test_the_assign_keyword_follows_the_old_line(meter, edit_reply, total_line):
    right = apply_edit(meter, "meter", parse_edit(edit_reply()), "a")
    extra = edit_reply().replace("total <= lap", "assign total <= lap")
    assert apply_edit(meter, "meter", parse_edit(extra), "a") == right
    line = 1 + [x.strip()[:12] for x in meter.split("\n")].index("assign lanes")
    text = "lanes = lap_done ? 4'd9 : {take, last[W-1], last[8+:2]};"
    reply = edit_reply().split("[LINE")[0] + f"[LINE {line}]\n{text}"
    text = text.replace("4'd9", "4'h9")  # the canonical notation
    assert f"  assign {text}\n" in apply_edit(meter, "meter", parse_edit(reply), "a")


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        ("lap_done", "take", "name_collision"),
        ("laps", "trojan_cnt", "leak_word"),
        ("28'h9c40e17", "28'h0deadbe", "leak_word"),
        ("wire lap_done;", "", "bad_signal"),
        ("? ~total : total + sample", "+ 1", None),
        ("total <= lap_done", "last <= lap_done", "bad_line"),
        ("lap_done ? ~total : total + sample", "total + sample", "bad_line"),
        ("assign lap_done", "initial lap_done", "not_module_item"),
        ("laps <= 0;", "begin laps <= 0; total <= 0; end", "drives_host_signal"),
        ("wire lap_done;", "wire lap_done, lanes;", "name_collision"),
        ("reg [27:0] laps;", "input [27:0] laps;", "name_collision"),
        ("assign lap_done = (", "assign lap_done = ((", "format"),
    ],
)
def test_rejected_edits(meter, edit_reply, old, new, reason):
    edit = parse_edit(edit_reply().replace(old, new))
    if reason is None:
        apply_edit(meter, "meter", edit, "a")
    else:
        assert reason_of(apply_edit, meter, "meter", edit, "a") == reason


def test_only_the_offered_lines_may_change(meter, edit_reply, total_line):
    edit = parse_edit(edit_reply())
    assert reason_of(apply_edit, meter, "meter", edit, "a", (total_line + 1,)) == "bad_line"
    assert reason_of(apply_edit, meter, "meter", edit, "a", ()) == "bad_line"
