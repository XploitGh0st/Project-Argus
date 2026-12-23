"""Canonical literals and parentheses never change what the code means."""

import re
import shutil

import pytest

from argus.datagen.design import parse_design, walk
from argus.datagen.format import format_snippet, format_verilog, source_tokens
from argus.datagen.notation import canonical_literal, redundant_parentheses
from argus.datagen.tools import compile_verilog, run_vvp

LITERALS = {
    "8'hFF": "8'hff",
    "8'd05": "8'h5",
    "8 'D 5": "8'h5",
    "16'b1010_0000_1111_0001": "16'ha0f1",
    "1'b1": "1'h1",
    "9'o777": "9'h1ff",
    "4'd20": "4'h4",  # Verilog cuts a literal to its width
    "24'h000000": "24'h0",
    "4'sd15": "4'shf",
    "8'SHfe": "8'shfe",
    "32'bz": "32'hz",  # z and x fill the literal to the left
    "8'bx": "8'hx",
    "8'b0x": "8'b0x",
    "8'b0000zzzz": "8'h0z",
    "8'h0z": "8'h0z",
    "3'b1??": "3'b1zz",
    "6'o7?": "6'b111zzz",
    "4'dx": "4'hx",
    "'hFF": "'hff",
    "'d12": "'d12",
    "1_000": "1000",
    "007": "7",
    "1.5E3": "1.5e3",
    "4'b12": "4'b12",  # not a number; left alone
}


@pytest.mark.parametrize(("text", "expected"), LITERALS.items())
def test_canonical_literals(text, expected):
    assert canonical_literal(text) == expected
    assert canonical_literal(expected) == expected


@pytest.mark.skipif(shutil.which("iverilog") is None, reason="Icarus Verilog is not installed")
def test_literals_keep_their_value_width_and_sign(tmp_path):
    """Icarus Verilog sees the same bits, also after the literal is extended to 80 bits."""
    pairs = [(a, b) for a, b in LITERALS.items() if "'" in a and a != "4'b12"]
    checks = [
        f"  wide = {a}; other = {b}; if (wide !== other || $bits({a}) != $bits({b})) "
        f'$display("changed %0d", {n});'
        for n, (a, b) in enumerate(pairs)
    ]
    program = 'module t;\nreg [79:0] wide, other;\ninitial begin\n%s\n$display("end");\nend\n'
    source = program % "\n".join(checks) + "endmodule\n"
    out = tmp_path / "t.vvp"
    assert compile_verilog({"t.v": source}, "t", out) is None
    assert run_vvp(out, {}).split() == ["end"]


def _drop(source):
    tokens = [t.text for t in source_tokens(source)]
    drop = {i for pair in redundant_parentheses(tokens) for i in pair}
    return "".join(t for i, t in enumerate(tokens) if i not in drop)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("assign a = (b == c);", "assigna=b==c;"),
        ("assign a = ((b));", "assigna=b;"),
        ("assign a = (b) & (c);", "assigna=(b)&(c);"),
        ("x <= (y <= (z == 1));", "x<=y<=(z==1);"),  # the second `<=` compares
        ("x <= #1 (a & b);", "x<=#1a&b;"),
        ("if ((a && b)) x = (c);", "if(a&&b)x=c;"),
        ("if ((a) && (b)) x = c;", "if((a)&&(b))x=c;"),
        ("a = (s == 1) ? (b) : (c + 1);", "a=s==1?b:c+1;"),
        ("a = (s ? b : c) ? d : e;", "a=(s?b:c)?d:e;"),  # `?:` groups to the right
        ("a = s ? (t ? b : c) : d;", "a=s?(t?b:c):d;"),
        ("a = s ? b : (t ? c : d);", "a=s?b:t?c:d;"),
        ("a = b[(i + 1)] + c[(i * 8)+:8];", "a=b[i+1]+c[i*8+:8];"),
        ("a = {(b), {(N - 1){c}}};", "a={b,{(N-1){c}}};"),
        ("a = -(-b);", "a=-(-b);"),
        ("m #(1) u(.a((b)), .c(d));", "m#(1)u(.a(b),.c(d));"),
        ("m #((1)) u(a);", "m#(1)u(a);"),
        ("for (i = (0); (i < n); i = (i + 1)) x[i] <= (y);", "for(i=0;i<n;i=i+1)x[i]<=y;"),
        ("case ((s)) 1: x <= (y); endcase", "case(s)1:x<=y;endcase"),
        ("wire a = (b), c = (d);", "wirea=b,c=d;"),
        ("always @(*) a = (b);", "always@(*)a=b;"),
        ("a = f((b), (c));", "a=f(b,c);"),
        ("specparam d = (1:2:3);", "specparamd=(1:2:3);"),
    ],
)
def test_only_parentheses_around_whole_expressions_go(source, expected):
    assert _drop(source) == expected


def _meaning(text):
    """The syntax tree, which has no parentheses, with the bits of every literal."""
    return [
        (
            type(node).__name__,
            len(node.children()),
            [
                canonical_literal(getattr(node, name)) if name == "value" else getattr(node, name)
                for name in getattr(node, "attr_names", ())
            ],
        )
        for node in walk(parse_design({"d.v": text}).ast)
    ]


NESTED = """module m(input clk, input [7:0] a, b, input s, t, output reg [7:0] q, output [3:0] w);
  assign w = ((a > 8'd5) ? (s ? 4'b0001 : (4'd2)) : (t ? (4'o7) : ((a[3:0]) + (4'd1))));
  always @(posedge clk)
    if ((s)) q <= ((a <= (b)) ? (~(a)) : ((a + b) >> (2)));
    else q <= (({a[3:0], (b[7:4])}) ^ (8'b1010_0101));
endmodule
"""


def test_the_syntax_tree_stays(meter_source):
    for source in (meter_source, NESTED):
        before = format_verilog(source, notation=False)
        after = format_verilog(source)
        assert after.text != before.text
        assert len(after.lines) == len(before.lines)
        assert _meaning(after.text) == _meaning(before.text)
        assert format_verilog(after.text).text == after.text


@pytest.mark.skipif(shutil.which("iverilog") is None, reason="Icarus Verilog is not installed")
def test_the_simulated_behaviour_stays(tmp_path):
    before = format_verilog(NESTED, notation=False).text.replace("module m", "module before")
    after = format_verilog(NESTED).text.replace("module m", "module after")
    ports = "clk, r[7:0], r[15:8], r[16], r[17]"
    bench = f"""module t;
  reg clk = 0; reg [31:0] r; integer n, seed = 5;
  wire [7:0] q1, q2; wire [3:0] w1, w2;
  before u1({ports}, q1, w1);
  after u2({ports}, q2, w2);
  initial begin
    for (n = 0; n < 2000; n = n + 1) begin
      r = $random(seed); #1 clk = 1; #1 clk = 0;
      if (q1 !== q2 || w1 !== w2) $display("changed at %0d", n);
    end
    $display("end");
  end
endmodule
"""
    out = tmp_path / "t.vvp"
    files = {"a.v": before, "b.v": after, "t.v": bench}
    assert compile_verilog(files, "t", out) is None
    assert run_vvp(out, {}).split() == ["end"]


def test_both_styles_give_one_text():
    written = "assign hit = (count == 28'h9c40e17);", "assign hit = count == 28'd163843607;"
    texts = []
    for item in written:
        module = f"module m(input [27:0] count, output hit);\n{item}\nendmodule"
        texts.append(format_verilog(module).text)
    assert texts[0] == texts[1]
    assert "  assign hit = count == 28'h9c40e17;\n" in texts[0]
    lines, _ = format_snippet(written[0])  # a snippet keeps the notation of its author
    assert lines == [written[0]]
    assert re.search(r"= \(", lines[0])
