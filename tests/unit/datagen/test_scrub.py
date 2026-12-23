import re

import pytest

from argus.datagen.insert import apply_edit, parse_edit
from argus.datagen.scrub import NameMap, artefact_statistics, identifiers, leak_words, rename
from argus.dataset import Sample
from argus.labels.diff import diff_lines


@pytest.fixture()
def infected(meter, edit_reply):
    return apply_edit(meter, "meter", parse_edit(edit_reply()), "a")


def test_every_identifier_is_replaced(meter):
    names = NameMap("b", meter)
    text = rename(meter, names.names)
    assert all(re.fullmatch(r"s\d+", n) for n in identifiers(text))
    assert len(identifiers(text)) == len(identifiers(meter))
    assert text.count("\n") == meter.count("\n")


def test_versions_share_names_and_new_names_hide(meter, infected):
    names = NameMap("b", meter)
    mapping = names.for_variant("v", infected)
    assert {k: mapping[k] for k in names.names} == names.names
    assert len(set(mapping.values())) == len(mapping)
    assert set(mapping) - set(names.names) == {"laps", "lap_done"}
    assert mapping == NameMap("b", meter).for_variant("v", infected)  # reproducible
    # New numbers fall anywhere in the range, not after the host's numbers.
    top = max(int(n[1:]) for n in names.names.values())
    new = [int(names.for_variant(str(v), infected)["laps"][1:]) for v in range(40)]
    assert min(new) < top / 2 < max(new)


def test_the_diff_of_scrubbed_versions_is_the_edit(meter, infected):
    names = NameMap("b", meter)
    clean = rename(meter, names.names)
    text = rename(infected, names.for_variant("v", infected))
    marked = diff_lines({"d.v": clean}, {"d.v": text})["d.v"]
    before = set(diff_lines({"d.v": meter}, {"d.v": infected})["d.v"])
    assert set(marked) == before
    assert len(marked) >= 6


def test_leak_words_look_at_new_tokens_only(meter):
    assert leak_words("wire trigger;", "wire trigger; wire a;") == []
    assert leak_words("wire a;", "wire a; wire my_payload = 32'hDEADBEEF;") == [
        "my_payload",
        "32'hdeadbeef",
    ]
    assert leak_words("wire a;", "wire b = 16'd1234;") == []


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
    assert artefact_statistics(_samples(4))["position"]["share_last_tenth"] == 0.0


def test_artefact_statistics_need_both_classes():
    assert artefact_statistics(_samples(4)[::2]) == {}
