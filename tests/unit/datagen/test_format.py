import shutil

import pytest

from argus.datagen.format import FormatError, format_snippet, format_verilog, source_tokens
from argus.datagen.tools import compile_verilog


def _tokens(text):
    return [t.text for t in source_tokens(text)]


def test_layout_keeps_the_token_stream(meter_source, meter):
    plain = format_verilog(meter_source, notation=False)
    assert _tokens(plain.text) == _tokens(meter_source)
    assert format_verilog(plain.text, notation=False).text == plain.text
    assert len(plain.lines) == meter.count("\n")  # the notation moves no line
    assert format_verilog(plain.text).text == meter
    assert format_verilog(meter).text == meter  # a fixed point


def test_layout_ignores_the_authors_style(meter):
    squeezed = " ".join(_tokens(meter)).replace("* )", "*)").replace("( *", "(*")
    assert format_verilog(squeezed).text == meter


def test_one_statement_per_line(meter):
    lines = [line.strip() for line in meter.split("\n")]
    assert "total <= total + sample;" in lines
    assert "assign lanes = {take, last[W-1], last[8+:2]};" in lines
    assert "over = total > 24'h100000;" in lines  # the macro is expanded
    assert not any("//" in line or "`" in line for line in lines)


def test_items_cover_the_module_body(meter_source):
    layout = format_verilog(meter_source)
    items = layout.modules["meter"]
    assert [i.kind for i in items] == ["reg", "reg", "localparam", "assign", "always", "always"]
    assert all(a.end == b.start for a, b in zip(items, items[1:], strict=False))
    assert layout.lines[items[-1].end] == "endmodule"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("assign a=b?c:-d;", ["assign a = b ? c : -d;"]),
        ("assign y=&a ^ ~|b;", ["assign y = &a ^ ~|b;"]),
        ("wire [ 7 : 0 ] m [ 0 : 3 ] ;", ["wire [7:0] m[0:3];"]),
        ("assign x = 4 'HF ;", ["assign x = 4'hf;"]),
        ("fifo #(.D(4)) u(.a(b),.c());", ["fifo #(.D(4)) u(", "  .a(b),", "  .c()", ");"]),
        (
            "always@(posedge c)if(a)x<=1;else if(b)begin x<=2;end else x<=3;",
            [
                "always @(posedge c)",
                "  if (a)",
                "    x <= 1;",
                "  else if (b) begin",
                "    x <= 2;",
                "  end",
                "  else",
                "    x <= 3;",
            ],
        ),
    ],
)
def test_snippets(source, expected):
    lines, _ = format_snippet(source)
    if source.startswith("fifo"):
        assert "".join(line.strip() for line in lines) == "".join(line.strip() for line in expected)
    else:
        assert lines == expected


@pytest.mark.parametrize(
    "source",
    ["assign a = (b;", "always @(posedge c) begin x <= 1;", "assign a = `NOPE;", "wire \\a+b ;"],
)
def test_unusable_text(source):
    with pytest.raises(FormatError):
        format_snippet(source)


def test_code_outside_a_module():
    with pytest.raises(FormatError, match="outside a module"):
        format_verilog("wire a;")


@pytest.mark.skipif(shutil.which("iverilog") is None, reason="Icarus Verilog is not installed")
def test_canonical_text_compiles(meter):
    assert compile_verilog({"design.v": meter}) is None
    error = compile_verilog({"design.v": meter.replace("reg [W-1:0] last;", "")})
    assert error is not None and "design.v:" in error and "argus_iv_" not in error
