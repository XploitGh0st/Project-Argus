"""Digraph 2.0 documents equal the checked-in golden files (update with `make golden`)."""

import pytest
from golden.make_golden_digraph import DESIGNS, OUT, document


@pytest.mark.parametrize("design", DESIGNS)
def test_golden(design):
    assert document(DESIGNS[design]) == (OUT / f"{design}.json").read_text(encoding="utf-8")
