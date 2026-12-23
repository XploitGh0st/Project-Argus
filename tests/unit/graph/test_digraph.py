"""Digraph 2.0: line provenance, edge kinds, lookup tables and the 1.0 reader."""

import json
from pathlib import Path

import pytest

from argus.graph.digraph import GraphConfig, build_graph, line_coverage, load_digraph

FIXTURES = Path(__file__).parents[2] / "fixtures"
PROVENANCE = FIXTURES / "verilog" / "provenance"


def lines(graph, **match):
    """Lines of all nodes whose attributes equal ``match``."""
    return sorted(n.line for n in graph.nodes if all(getattr(n, k) == v for k, v in match.items()))


def fixture(*names):
    return build_graph([PROVENANCE / n for n in names])


def test_trojan_trigger_acceptance_lines():
    """Acceptance criterion of WP1 (plan section 5)."""
    g = build_graph(FIXTURES / "verilog" / "trojan_trigger.v")
    at = {n.id: n for n in g.nodes}
    assert (at["op_7"].label, at["op_7"].line) == ("Eq", 11)
    assert (at["br_1"].type, at["br_1"].line) == ("branch", 12)
    assert (at["op_5"].label, at["op_5"].line) == ("Plus", 8)
    declared = {n.label: n.line for n in g.nodes if n.type == "signal"}
    assert declared == {
        "clk": 2, "rst": 2, "data": 2, "out": 2, "trigger_cnt": 3, "trojan_active": 4,
    }  # fmt: skip
    kinds = {(e.src, e.dst): e.kind for e in g.edges}
    assert kinds["br_3", "trojan_demo.trigger_cnt"] == "register"
    assert kinds["trojan_demo.trojan_active", "br_1"] == "cond"
    assert kinds["op_7", "trojan_demo.trojan_active"] == "data"


def test_combinational():
    g = fixture("comb.v")
    assert lines(g, label="And") == [6]
    assert lines(g, type="branch") == [8]
    assert lines(g, label="Xor") == [9]
    assert {n.label: n.width for n in g.nodes if n.type == "signal"} == {
        "a": 4, "b": 4, "s": 1, "t": 4, "y": 4,
    }  # fmt: skip


def test_sequential_with_macro_and_parameter():
    g = fixture("seq.v")
    assert lines(g, type="branch") == [11]
    assert lines(g, label="Ulnot") == [11]
    assert set(lines(g, label="Plus")) == {14}
    assert next(n.width for n in g.nodes if n.label == "q") == 4
    assert lines(g, label="q") == [6]


def test_small_case_uses_item_lines():
    g = fixture("case_small.v")
    assert lines(g, type="branch") == [4, 5, 6, 7]  # 7: `default`, a branch on constant 1
    assert lines(g, label="Eq") == [4, 5, 6]
    assert lines(g, label="Plus") == [5] and lines(g, label="Xor") == [6]


def test_big_case_is_one_table_or_has_item_lines():
    collapsed = fixture("case_big.v")
    [lut] = [n for n in collapsed.nodes if n.type == "lut"]
    assert (lut.line, lut.line_end, lut.label, lut.width) == (4, 43, "Lut40", 8)
    assert {(e.src, e.label) for e in collapsed.edges if e.dst == lut.id} >= {
        ("case_big.sel", "SEL")
    }
    full = build_graph(PROVENANCE / "case_big.v", config=GraphConfig(collapse_tables_from=None))
    assert lines(full, type="branch") == list(range(4, 45))
    assert lines(full, label="Eq") == list(range(4, 44))


def test_state_machine_is_not_collapsed():
    items = "\n".join(f"5'd{i}: s <= 5'd{i + 1};" for i in range(20))
    text = f"module t(input clk);\nreg [4:0] s;\nalways @(posedge clk) case (s)\n{items}\n"
    g = build_graph({"t.v": text + "default: s <= 0;\nendcase\nendmodule"})
    assert not [n for n in g.nodes if n.type == "lut"]


def test_include_maps_to_the_included_file():
    g = fixture("with_include.v")
    [and_node] = [n for n in g.nodes if n.label == "And"]
    [or_node] = [n for n in g.nodes if n.label == "Or"]
    assert g.location(and_node).endswith("inc/leaf.vh:1")
    assert g.location(or_node).endswith("with_include.v:7")
    assert next(n.width for n in g.nodes if n.label == "z") == 8


def test_multi_module_hierarchy():
    g = fixture("hier_top.v", "hier_leaf.v")
    assert g.top_module == "hier_top"
    pluses = [n for n in g.nodes if n.label == "Plus"]
    assert {(g.location(n).rsplit("/", 1)[1], n.module) for n in pluses} == {
        ("hier_leaf.v:6", "hier_leaf")
    }
    signals = {n.id for n in g.nodes if n.type == "signal"}
    assert "hier_top.carry" in signals and "hier_top.__unconn_u2_2" in signals
    assert "hier_top.u3" not in signals  # an instance name is not a net


def test_nested_ternary_condition_and_syscall():
    """Two pyverilog crashes fixed by the provenance patches."""
    g = build_graph(
        {"t.v": "module t(input a, b, output [31:0] y);\n"
                "assign y = (a ? b : !b) ? 32'd1 : 32'd2;\nendmodule"}
    )  # fmt: skip
    assert set(lines(g, type="branch")) == {2}


def test_every_logic_node_has_a_line():
    for path in sorted(PROVENANCE.glob("*.v")):
        if path.name.startswith("hier"):
            continue
        for kind, row in line_coverage(build_graph(path)).items():
            assert row["nodes"] == row["with_line"], (path.name, kind)


def test_round_trip(tmp_path):
    g = fixture("case_big.v")
    assert load_digraph(g.save(tmp_path / "g.json")) == g


def test_reads_schema_1_0():
    g = load_digraph(FIXTURES / "golden" / "v1" / "scan" / "trojan_trigger.digraph.json")
    assert all(n.line is None for n in g.nodes) and g.files == ()
    assert {e.kind for e in g.edges} == {"data", "cond", "control_dep_v1"}


def test_rejects_other_documents(tmp_path):
    path = tmp_path / "x.json"
    for doc in ({"kind": "dfg"}, {"kind": "digraph", "schema_version": "9"}, []):
        path.write_text(json.dumps(doc))
        with pytest.raises(ValueError):
            load_digraph(path)
