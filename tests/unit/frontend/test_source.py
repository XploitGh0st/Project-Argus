"""LineMap and include expansion: every flattened line maps back to its file and line."""

import pytest

from argus.frontend.artifact import ASTArtifact
from argus.frontend.parser import parse_sources
from argus.frontend.source import LineMap, Location, load_sources


def assert_lines_match(unit, texts):
    """Each flattened line equals the original line (directives and comments aside)."""
    for number, line in enumerate(unit.text.split("\n"), start=1):
        loc = unit.line_map[number]
        original = texts[loc.file].split("\n")[loc.line - 1]
        if line.strip():
            assert line.split() == original.split("//")[0].split()


def test_multi_file_maps_every_line():
    texts = {"a.v": "module a;\nendmodule", "b.v": "module b; // x\n\nendmodule\n"}
    unit = load_sources(texts)
    assert unit.files == ("a.v", "b.v")
    assert len(unit.line_map) == unit.text.count("\n") + 1
    assert_lines_match(unit, texts)
    assert unit.line_map[3] == Location("b.v", 1)


def test_nested_include(tmp_path):
    texts = {
        "top.v": 'module t;\n`include "one.vh"\nwire z;\nendmodule\n',
        "one.vh": 'wire a;\n`include "sub/two.vh"\nwire c;',
        "sub/two.vh": "wire b;",
    }
    for name, text in texts.items():
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(text)
    unit = load_sources(tmp_path / "top.v", root=tmp_path)
    assert_lines_match(unit, texts)
    locations = [str(unit.line_map[i]) for i in range(1, 6)]
    assert locations == ["top.v:1", "one.vh:1", "sub/two.vh:1", "one.vh:3", "top.v:3"]
    assert unit.warnings == ()


def test_missing_and_recursive_includes_are_warnings(tmp_path):
    (tmp_path / "t.v").write_text('`include "nope.vh"\n`include "t.v"\nmodule t; endmodule')
    unit = load_sources(tmp_path / "t.v", root=tmp_path)
    assert unit.text.split("\n") == ["", "", "module t; endmodule"]
    assert "t.v:1" in unit.warnings[0] and "not found" in unit.warnings[0]
    assert "recursive" in unit.warnings[1]
    assert unit.line_map[3] == Location("t.v", 3)


def test_commented_include_is_not_expanded():
    unit = load_sources({"t.v": '/*\n`include "x.vh"\n*/\n// `include "y.vh"\nmodule t; endmodule'})
    assert unit.warnings == ()
    assert unit.text.count("\n") == 4


def test_crlf_input():
    unit = load_sources({"t.v": "module t;\r\nendmodule\r\n"})
    assert unit.text == "module t;\nendmodule\n"


def test_no_input_and_missing_file(tmp_path):
    with pytest.raises(ValueError):
        load_sources([])
    with pytest.raises(FileNotFoundError):
        load_sources(tmp_path / "absent.v")


def test_line_map_round_trip_and_lookup():
    line_map = LineMap(["a", "b"], [(0, 1), (0, 2), (1, 1), (0, 3), (1, 1)])
    assert LineMap.from_dict(line_map.to_dict()) == line_map
    assert line_map.flat_lines("b", 1) == [3, 5]
    assert line_map.flat_lines("zzz", 1) == []
    assert line_map.get(0) is None and line_map.get(99) is None
    with pytest.raises(IndexError):
        line_map[0]


def test_artifact_1_1_round_trip_and_1_0_still_loads(tmp_path):
    artifact = parse_sources({"t.v": "module t(input a, output b);\n  assign b = a;\nendmodule"})
    assert artifact.schema_version == "1.1"
    loaded = ASTArtifact.load(artifact.save(tmp_path)["pickle"])
    assert loaded.line_map == artifact.line_map
    assert loaded.module_spans == {"t": (1, 3)}
    assert loaded.module_at(2) == "t" and loaded.module_at(4) is None
    old = ASTArtifact("t", ("t.v",), artifact.ast)
    loaded = ASTArtifact.load(old.save(tmp_path / "old")["pickle"])
    assert loaded.schema_version == "1.0" and loaded.line_map is None


def test_mapping_resolves_includes_from_its_entries():
    unit = load_sources(
        {
            "rtl/a.v": '`include "defs.vh"\n`include "/other/pc/sub.v"\nmodule a; endmodule',
            "rtl/sub.v": "module sub;\nendmodule",
            "rtl/defs.vh": "`define W 4",
        }
    )
    assert unit.warnings == ()
    assert unit.text.count("module sub;") == 1  # included, so not a unit of its own
    assert unit.text.count("`define W 4") == 1
    assert unit.files == ("rtl/a.v", "rtl/sub.v", "rtl/defs.vh")
    assert [str(unit.line_map[n]) for n in range(1, 5)] == [
        "rtl/defs.vh:1",
        "rtl/sub.v:1",
        "rtl/sub.v:2",
        "rtl/a.v:3",
    ]


def test_mapping_include_prefers_the_directory_of_the_including_file():
    unit = load_sources(
        {
            "x/inc.vh": "wire from_x;",
            "y/inc.vh": "wire from_y;",
            "y/m.v": '`include "inc.vh"\nmodule m; endmodule',
        }
    )
    assert "from_y" in unit.text
    assert "from_x" not in unit.text


def test_mapping_keeps_macro_files_and_recursive_entries():
    unit = load_sources(
        {
            "defs.v": "`define W 4",
            "a.v": '`include "defs.v"\nmodule a; endmodule',
        }
    )
    assert unit.text.count("`define W 4") == 2  # macros may be used by files that do not include
    loop = load_sources(
        {
            "a.v": '`include "b.v"\nmodule a; endmodule',
            "b.v": '`include "a.v"\nmodule b; endmodule',
        }
    )
    assert "module a;" in loop.text
    assert "module b;" in loop.text
    assert any("recursive" in w for w in loop.warnings)
