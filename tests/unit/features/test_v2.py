"""Node features v2 and the Phase 1 features computed from a digraph 2.0."""

import re
from functools import cache
from pathlib import Path

import numpy as np
import pytest

from argus.features.legacy import FEATURE_COLUMNS, node_features
from argus.features.v2 import NODE_COLUMNS, legacy_matrix, node_matrix
from argus.frontend import parse_sources
from argus.graph.dfg import build_dfg
from argus.graph.digraph import Digraph, GraphConfig, build_graph, load_digraph
from argus.graph.merge_v1 import merge_graphs

VERILOG = Path(__file__).parents[2] / "fixtures" / "verilog"


@cache
def parsed(path):
    return parse_sources(VERILOG / path)


def features(graph):
    """``{node id: {column: value}}``"""
    matrix, columns = node_matrix(graph)
    return {
        n.id: dict(zip(columns, row.tolist(), strict=True))
        for n, row in zip(graph.nodes, matrix, strict=True)
    }


@pytest.mark.parametrize("path", ["pdg/counter_trigger.v", "provenance/case_big.v"])
def test_legacy_matrix_equals_phase_1(path):
    """Same values as the Phase 1 pipeline for a design without a name-hinted state machine."""
    artifact = parsed(path)
    dfg = build_dfg(artifact.ast, artifact.top_module)
    expected, _, ids = node_features(merge_graphs({"fsms": []}, dfg.to_dict()).to_dict())
    graph = build_graph(artifact, config=GraphConfig(collapse_tables_from=None))
    found, columns = legacy_matrix(graph)
    assert ids == [n.id for n in graph.nodes] and columns == list(FEATURE_COLUMNS)
    # Edge order differs, so sums of floats may differ in the last digits.
    np.testing.assert_allclose(found, expected, rtol=1e-5)


def test_columns_and_groups():
    graph = build_graph(parsed("pdg/renamed.v"))
    matrix, columns = node_matrix(graph)
    assert matrix.shape == (len(graph.nodes), len(columns)) and matrix.dtype == np.float32
    assert columns == list(NODE_COLUMNS) and len(set(columns)) == len(columns)
    assert np.isfinite(matrix).all()
    # Without control-dependence edges only the `cdep` columns change.
    bare = Digraph(
        graph.top_module,
        graph.files,
        graph.nodes,
        tuple(e for e in graph.edges if not e.kind.startswith("control_dep")),
    )
    changed = np.any(matrix != node_matrix(bare)[0], axis=0)
    assert changed.any()
    assert all("cdep" in c for c, different in zip(columns, changed, strict=True) if different)


def test_repaired_columns():
    row = features(build_graph(parsed("pdg/counter_trigger.v")))
    clock, output, fire = (row[f"counter_trigger.{n}"] for n in ("rst", "q", "fire"))
    assert clock["termtype_input"] == 1 and clock["termtype_other"] == 0
    assert output["termtype_output"] == 1 and output["termtype_reg"] == 1  # `output reg`
    assert fire["termtype_wire"] == 1
    assert row["counter_trigger.d"]["dist_from_input"] == 0
    assert output["dist_to_output"] == 0
    assert output["dist_from_input"] == 2  # d -> branch -> q
    assert fire["dist_to_output"] == 2


def test_instance_ports_are_not_primary_ports():
    graph = build_graph([VERILOG / "provenance" / n for n in ("hier_top.v", "hier_leaf.v")])
    row = features(graph)
    inner = [n.id for n in graph.nodes if n.id.count(".") == 2 and "Input" in n.termtype]
    assert inner and all(row[i]["dist_from_input"] > 0 for i in inner)


def test_structural_columns():
    row = features(build_graph(parsed("pdg/counter_trigger.v")))
    ticks = row["counter_trigger.ticks"]
    assert ticks["struct_is_register"] == ticks["struct_is_counter"] == 1
    assert ticks["struct_is_fsm_state"] == 0
    [comparison] = [r for r in row.values() if r["struct_cmp_counter"]]
    assert comparison["struct_const_operand"] == 1
    assert comparison["struct_cmp_width"] == pytest.approx(np.log1p(16))
    assert comparison["rarity2_true"] == pytest.approx(16 / 64)
    assert row["counter_trigger.q"]["cdep_v2_rarity2"] == pytest.approx(16 / 64)

    row = features(build_graph(parsed("pdg/renamed.v")))
    assert row["renamed.foo"]["struct_is_fsm_state"] == 1
    assert row["renamed.go"]["struct_cond_fanout"] == pytest.approx(np.log1p(2))
    assert max(r["struct_cmp_fsm_state"] for r in row.values()) == 1


def test_names_do_not_matter():
    text = (VERILOG / "pdg" / "renamed.v").read_text(encoding="utf-8")
    names = "renamed clk rst go done busy IDLE RUN STOP foo foo_n shadow".split()
    # Nodes are ordered by name; this suffix keeps the order.
    other = re.sub(rf"\b({'|'.join(names)})\b", r"\g<1>0_state", text)
    before = node_matrix(build_graph(parsed("pdg/renamed.v")))[0]
    after = node_matrix(build_graph({"t.v": other}))[0]
    np.testing.assert_array_equal(before, after)


def test_cached_graph_gives_the_same_features(tmp_path):
    graph = build_graph(parsed("pdg/renamed.v"))
    loaded = load_digraph(graph.save(tmp_path / "g.json"))
    np.testing.assert_array_equal(node_matrix(graph)[0], node_matrix(loaded)[0])


def test_empty_graph():
    matrix, columns = node_matrix(Digraph("t", (), (), ()))
    assert matrix.shape == (0, len(columns))
