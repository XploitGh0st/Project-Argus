"""Name-free normalization: leakage, bijection, line map and independence of the names."""

import random
import re
from pathlib import Path

import pytest

from argus.dataset import code_lines
from argus.frontend.normalize import KEYWORDS, blank_comments
from argus.text.normalize import localize_names, module_segments, normalize_design

NAMES_V = "text/names.v"
FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "verilog"
# names.v has strings and escaped names, which the simple renamer below does not handle.
FIXTURE_FILES = sorted(
    p.relative_to(FIXTURES).as_posix() for p in FIXTURES.rglob("*.v") if p.name != "names.v"
)
WORD = re.compile(r"\\\S+|[`$]?[A-Za-z_][\w$]*")


@pytest.fixture()
def names_files(fixtures_dir):
    return {"names.v": (fixtures_dir / NAMES_V).read_text(encoding="utf-8")}


def design_of(text):
    return normalize_design({"a.v": text})


def test_golden_output(names_files):
    assert normalize_design(names_files).text == (
        "`timescale 1 ns / 1 ps\n"
        '`include ""\n'
        "`define s0(s1)(s1 == 8'ha5)\n"
        "`default_nettype none\n"
        "module s2 #(parameter s3 = 8)(\n"
        "input wire s4,\n"
        "input wire [s3 - 1:0] s5,\n"
        "output reg [7:0] s6\n"
        ");\n"
        '(* s7 = "" *) wire s8 = & s5 & ~| s5[3:0];\n'
        "reg [7:0] s9;\n"
        "always @(posedge s4 or negedge s8) begin: s10\n"
        "if (`s0(s5)) s9 <= {s9[6:0], 1'h1};\n"
        "else case (s9)\n"
        "8'h0, 8'h1: s6 <= #1 s9[4+:4] ? 1.5e3: - 1;\n"
        "default:;\n"
        "endcase\n"
        "end\n"
        "initial begin\n"
        '$display(""\n'
        '"", s9);\n'
        "$s11(s9);\n"
        "#10 s12.s13[3].s14 = $random;\n"
        "end\n"
        "s15 s12(.s4(s4), .s16(s5), .s17());\n"
        "endmodule module s15(input s4, input [7:0] s16, output s17);\n"
        "assign s17 = ^ s16; endmodule\n"
        "`ifdef s18\n"
        "wire ? s19;\n"
        "`endif\n"
    )


def test_nothing_but_the_language_survives(names_files):
    text = normalize_design(names_files).text
    allowed = KEYWORDS | {"ns", "ps", "none", "$display", "$random"}
    allowed |= {"`timescale", "`include", "`define", "`default_nettype", "`ifdef", "`endif"}
    text = re.sub(r"'[bdh][0-9a-f]+|\d+\.\d+e\d+", "", text)
    words = {w for w in WORD.findall(text) if not re.fullmatch(r"[`$]?s\d+", w)}
    assert words <= allowed


def test_renaming_is_a_bijection_and_unifies_escaped_names(names_files):
    names = normalize_design(names_files).names
    assert len(set(names.values())) == len(names)
    assert sorted(names.values(), key=lambda s: int(s[1:])) == [f"s{i}" for i in range(len(names))]
    assert "Trigger" in names and "\\Trigger" not in names
    assert "\\leak+out" in names


def test_line_map_is_code_lines(fixtures_dir):
    files = {
        p.name: p.read_text(encoding="utf-8")
        for p in sorted(fixtures_dir.rglob("*.v"))
        if p.name != "names.v"
    }
    files["names.v"] = (fixtures_dir / NAMES_V).read_text(encoding="utf-8")
    files["crlf.v"] = "module a;\r\n\r\n  wire b; // c\r\nendmodule\r"
    files["bom.v"] = "\ufeffmodule b;\n\ufeff\nendmodule"
    files["empty.v"] = "// nothing\n"
    design = normalize_design(files)
    assert list(design.line_map) == code_lines(files)
    assert len(design.lines) == len(design.line_map)
    assert all(line.strip() for line in design.lines)
    assert not any("\n" in line for line in design.lines)


def test_blank_continuation_of_a_string_is_not_a_line():
    text = 'initial $display("a\\\n\\\n   \\\n b");\nwire \\w ;'
    design = design_of(text)
    assert list(design.line_map) == code_lines({"a.v": text})


def _spellings(rng, count):
    first = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_"
    pool = {"trojan", "s0", "s1", "s7", "design", "cell", "config", "use", "ns", "none", "x"}
    while len(pool) < 2 * count:
        pool.add("".join(rng.choice(first + "0123456789$") for _ in range(rng.randint(2, 9))))
    ok = [p for p in sorted(pool) if re.match(r"[A-Za-z_]", p) and p not in KEYWORDS - {
        "design", "cell", "config", "use"}]  # fmt: skip
    return rng.sample(ok, count)


@pytest.mark.parametrize("name", FIXTURE_FILES)
def test_output_does_not_depend_on_names_comments_or_layout(fixtures_dir, name):
    """Rename every identifier at random and change layout and comments: same text."""
    rng = random.Random(name)
    source = blank_comments((fixtures_dir / name).read_text(encoding="utf-8"))
    source = "\n".join(line for line in source.split("\n") if line.strip())
    reference = design_of(source)
    assert len(reference.names) >= 3
    new = dict(zip(reference.names, _spellings(rng, len(reference.names)), strict=True))

    def rename(match):
        word = match.group()
        if word[0] == "`" and word[1:] in new:
            return f"`{new[word[1:]]}"
        if word not in new:  # numbers, keywords, directives, system tasks
            return word
        return new[word] if rng.random() < 0.7 else f"\\{new[word]} "

    lines = []
    for line in source.split("\n"):
        line = re.sub(r"\d*'[a-zA-Z][0-9a-fA-FxzXZ_?]+|[`$]?\w[\w$]*", rename, line)
        line = "\t" * rng.randint(0, 3) + line.replace(" ", " " * rng.randint(1, 3))
        lines.append(line + rng.choice(["", "  // Trojan trigger", " /* tsc */"]))
        lines.extend(["", "// payload"][: rng.randint(0, 2)])
    changed = design_of("\n".join(lines))
    assert changed.lines == reference.lines
    assert changed.sha256 == reference.sha256


def test_normalization_is_idempotent(names_files):
    once = normalize_design(names_files)
    assert normalize_design({"x.v": once.text}).lines == once.lines


def test_literals_and_parentheses_get_one_notation():
    """A published design reads like a generated one, without moving a line."""
    design = design_of(
        "module m(input [27:0] n, output hit);\n"
        "assign hit = (n == 28'd163843607);\n"
        "always @(posedge n) if ((n[0])) q <= (n <= (3'b1?0)) ? (16'HFF_00) : (8'd05);\n"
        "endmodule\n"
    )
    assert design.lines[1] == "assign s2 = s1 == 28'h9c40e17;"
    assert design.lines[2] == (
        "always @(posedge s1) if (s1[0]) s3 <= s1 <= (3'b1z0) ? 16'hff00: 8'h5;"
    )


def test_expressions_over_several_lines_keep_one_output_line_per_line():
    text = """assign a = (b &
  c);
assign d = (
  e | f
);
assign g = ((h
  ));
assign k = l
  <= (m == n);
`define SUM (x) = (y); \\
  z = (y);
assign p = `SUM((q), r);
assign t = (
  u
)
;
"""
    design = design_of(text)
    assert list(design.line_map) == code_lines({"a.v": text})
    assert design.lines == (
        "assign s0 = s1 &",
        "s2;",
        "assign s3 =",
        "s4 | s5",
        ";",
        "assign s6 = s7",
        ";",
        "assign s8 = s9",
        "<= (s10 == s11);",  # a comparison, although the line looks like an assignment
        "`define s12(s13) = (s14); \\",
        "s15 = (s14);",
        "assign s16 = `s12((s17), s18);",
        "assign s19 = (",  # without the parentheses, one line would be empty
        "s20",
        ")",
        ";",
    )
    assert design_of(design.text).lines == design.lines


@pytest.mark.parametrize("name", FIXTURE_FILES)
def test_a_second_pass_changes_nothing(fixtures_dir, name):
    once = design_of((fixtures_dir / name).read_text(encoding="utf-8"))
    assert design_of(once.text).lines == once.lines


def test_names_are_shared_across_files():
    design = normalize_design(
        {"b.v": "module top; sub u(.p(q)); endmodule", "a.v": "module sub(p); input p; endmodule"}
    )
    assert design.lines == (
        "module s0; s1 s2(.s3(s4)); endmodule",
        "module s1(s3); input s3; endmodule",
    )


def test_segments_cover_all_lines(names_files):
    design = normalize_design(names_files)
    bounds = design.segments
    assert bounds[0][0] == 0 and bounds[-1][1] == len(design.lines)
    assert all(a[1] == b[0] for a, b in zip(bounds, bounds[1:], strict=False))
    # Preamble, module (its last line also opens the second one), trailing directives.
    assert [design.lines[start].split()[0] for start, _ in bounds] == [
        "`timescale",
        "module",
        "`ifdef",
    ]


@pytest.mark.parametrize(
    ("lines", "expected"),
    [
        ([], ()),
        (["module s0;", "endmodule", "module s1;", "endmodule"], ((0, 2), (2, 4))),
        (["wire s0;"], ((0, 1),)),
        (["module s0; endmodule module s1; endmodule"], ((0, 1),)),
        (["module s0;", "wire s1;"], ((0, 2),)),
        (["endmodule", "wire s1;"], ((0, 1), (1, 2))),
    ],
)
def test_module_segments(lines, expected):
    assert module_segments(lines) == expected


def test_localized_modules_do_not_depend_on_their_position():
    module = "module cell_a(input x, output y);\nassign y = 4'sd3 & x;\nendmodule\n"
    alone = design_of(module)
    after = design_of("module other(input p, q, r);\nendmodule\n" + module)
    start, stop = after.segments[1]
    assert after.lines[start:stop] != alone.lines
    assert localize_names(after.lines[start:stop]) == localize_names(alone.lines)
    assert localize_names(["s7 = $s3(`s7, 4'sd3);"]) == ("s0 = $s1(`s0, 4'sd3);",)
