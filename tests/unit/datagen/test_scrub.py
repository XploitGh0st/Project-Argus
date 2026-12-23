import re

import pytest

from argus.datagen.insert import apply_edit, parse_edit
from argus.datagen.scrub import NameMap, identifiers, leak_words, rename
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
