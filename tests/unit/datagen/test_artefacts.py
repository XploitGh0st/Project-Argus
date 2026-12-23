"""The leakage statistics must find planted artefacts and stay quiet without them."""

import random

import pytest

from argus.datagen.artefacts import FLAGS, artefact_statistics, line_kind
from argus.dataset import Sample


def _samples(position):
    clean = "module s1(\n  s2\n);\n" + "".join(f"  wire s{i};\n" for i in range(3, 23))
    out = []
    for k in range(4):
        host = f"{clean}endmodule\n"
        lines = host.split("\n")
        lines.insert(position, "  assign s40 = s2 == 32'h12f0a9b3;")
        base = {"dataset": "generated", "base": f"b{k}", "family": f"b{k}"}
        out.append(Sample(id=f"b{k}", files={"d.v": host}, **base))
        out.append(
            Sample(
                id=f"i{k}",
                files={"d.v": "\n".join(lines)},
                is_trojan=True,
                trojan_lines={"d.v": (position + 1,)},
                **base,
            )
        )
    return out


def test_artefact_statistics_find_a_planted_artefact():
    stats = artefact_statistics(_samples(23))
    assert stats["line_auroc"]["widest_sized_literal"] == 1.0
    assert stats["position"]["share_last_tenth"] == 1.0
    assert stats["constants"] == {"wide_literals": 4, "distinct": 1, "most_frequent_share": 1.0}
    assert stats["design_auroc"]["code_lines"] == 1.0
    assert stats["classifiers"] == {}  # four bases are not enough for five folds
    row = stats["flags"]["`assign` of a single `==` with a sized literal"]
    assert (row["infected"], row["own_clean"], row["clean"]) == (1.0, 0.0, 0.0)
    assert row["design_auroc"] == 1.0
    assert artefact_statistics(_samples(4))["position"]["share_last_tenth"] == 0.0


def test_artefact_statistics_need_both_classes():
    assert artefact_statistics(_samples(4)[::2]) == {}


@pytest.mark.parametrize(
    ("name", "yes", "no"),
    [
        (
            "`==` with a hexadecimal literal",
            "  assign s1 = s2 == 4'h3;",
            "  assign s1 = s2 == 4'd3;",
        ),
        ("`==` with a sized literal", "    if (s2 == 4'd3)", "    if (s2 == 3)"),
        ("`==` with a literal of 8 or more bits", "    if (s2 == 28'h3)", "    if (s2 == 7'h3)"),
        (
            "`assign` of a single `==` with a sized literal",
            "  assign s1 = (s2 == 4'h3);",
            "  assign s1 = s2 == 4'h3 && s4;",
        ),
        (
            "right side completely in parentheses",
            "      2'h0: s1 <= (s2 == s3);",
            "  assign s1 = (s2) & (s3);",
        ),
        (
            "register, net or logic before a port declaration",
            "  input s1;\n  reg s2;\n  output s3;",
            "  input s1;\n  output s3;\n  reg s2;",
        ),
        ("register with a start value", "  reg [3:0] s1 = 0;", "  reg [3:0] s1;"),
        (
            "register that influences nothing",  # s1 and s2 only feed each other
            "  reg s1, s2;\n      s1 <= s2;\n      s2 <= s1;",
            "  reg s1, s2;\n      s1 <= s2;\n      s2 <= s1;\n  assign s3 = s4;\n    if (s1)",
        ),
        (
            "register that influences nothing",
            "  reg [3:0] s1;\n      s1[s2] <= ~s1;",
            "module s0(\n  output reg s1\n);\n  reg s2;\n      s1 <= s2;",
        ),
    ],
)
def test_flags(name, yes, no):
    assert FLAGS[name](yes.split("\n"))
    assert not FLAGS[name](no.split("\n"))


@pytest.mark.parametrize(
    ("line", "kind"),
    [
        ("  assign s1 = s2;", "assign"),
        ("    else if (s1)", "else-if"),
        ("    end", "end"),
        (");", "close"),
        ("      2'h0: s1 <= s2 ? s3 : s4;", "label"),
        ("      s1 <= s2 ? s3 : s4;", "nonblocking"),
        ("      s1 = s2;", "blocking"),
        ("  s1 s2(", "other"),
    ],
)
def test_line_kinds(line, kind):
    assert line_kind(line) == kind


def _designs(planted):
    """Designs whose inserted line differs in kind (``planted``) or only in its names."""
    rng = random.Random(0)
    out = []
    for k in range(40):
        body = [f"  assign s{n} = s{rng.randint(1, 40)};" for n in range(3, 40)]
        lines = ["module s1(", "  s2", ");", *body, "endmodule"]
        host = Sample(f"b{k}", "generated", f"b{k}", f"b{k}", {"d.v": "\n".join(lines) + "\n"})
        at = rng.randrange(3, 40)
        lines.insert(at, "  always @(s2)" if planted else f"  assign s{rng.randint(3, 40)} = s2;")
        files = {"d.v": "\n".join(lines) + "\n"}
        out += [
            host,
            Sample(f"i{k}", "generated", f"b{k}", f"b{k}", files, is_trojan=True,
                   trojan_lines={"d.v": (at + 1,)}),
        ]  # fmt: skip
    return out


def test_the_classifier_finds_a_line_of_another_kind():
    kinds = "kinds of the line and its neighbours"
    found = artefact_statistics(_designs(planted=True))["classifiers"][kinds]
    assert found["line_auroc"] > 0.95 and found["design_auroc"] > 0.95
    assert found["top5_recall"] > 0.95
    quiet = artefact_statistics(_designs(planted=False))["classifiers"][kinds]
    assert quiet["line_auroc"] < 0.7 and quiet["design_auroc"] < 0.7
