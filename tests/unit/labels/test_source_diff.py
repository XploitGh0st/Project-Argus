"""Unit tests for argus.labels.source_diff (structural graph-diff labeler)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from argus.labels.source_diff import diff_graphs, is_synthetic_rename, normalize_sig

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "labels"


def _load(name: str) -> dict:
    return json.loads((FIXTURES / f"{name}.digraph.json").read_text(encoding="utf-8"))


def test_clean_vs_copy_of_itself_zero_positives():
    clean = _load("tiny_counter_clean")
    labels = diff_graphs(clean, copy.deepcopy(clean))
    assert sum(labels.values()) == 0
    assert set(labels) == {n["id"] for n in clean["nodes"]}


def test_new_signal_its_expression_tree_and_payload_branch_are_positive():
    labels = diff_graphs(_load("tiny_counter_clean"), _load("tiny_counter_infected"))
    positives = {nid for nid, lbl in labels.items() if lbl == 1}
    # trigger register, its comparator and constant (backward trace),
    # the branch it feeds and that branch's constant input (forward trace)
    assert positives == {"top.tj_reg", "op_cmp", "c_tj", "br_pay", "c_pay"}


def test_rename_nets_are_ignored():
    labels = diff_graphs(_load("tiny_counter_clean"), _load("tiny_counter_infected"))
    assert labels["top.x_rn0_"] == 0
    assert is_synthetic_rename("top.x_rn0_", "", "")
    assert is_synthetic_rename("top.y", "y", "Rename")
    assert not is_synthetic_rename("top.count", "count", "Reg")


def test_normalize_sig_maps_aes_wrapper():
    assert normalize_sig("top.AES.state") == "aes_128.state"
    assert normalize_sig("top.other") == "top.other"
