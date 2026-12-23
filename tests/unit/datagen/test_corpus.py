import csv
import json
import shutil

import pytest

from argus.datagen.corpus import (
    CorpusConfig,
    HostIndex,
    NearDuplicates,
    build_corpus,
    iter_corpus,
    quick_reject,
    shingles,
)
from argus.dataset import read_samples


def _write_csv(path, texts):
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["text"])
        writer.writerows([t] for t in texts)
    return path


def test_the_fixture_is_a_candidate(meter_source):
    assert quick_reject(meter_source) is None


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        ("endmodule", "endmodule\nmodule other; endmodule", "not_one_module"),
        ("posedge clk", "clk", "no_clocked_always"),
        ("localparam IDLE", "initial total = 0;\n  localparam IDLE", "testbench_construct"),
        ("assign lanes = {", "assign lanes = #2 {", "delay"),
        ("reg [1:0]   state;", "reg [1:0] state; BUFG b(clk, clk);", "vendor_primitive"),
        ("module meter", "module aes_core", "test_host_name"),
        ("module meter", '`include "defs.vh"\nmodule meter', "include"),
    ],
)
def test_quick_reject(meter_source, old, new, reason):
    assert old in meter_source
    assert quick_reject(meter_source.replace(old, new)) == reason


def test_quick_reject_by_size():
    assert quick_reject("module m; endmodule") == "size"


def test_a_cut_off_row_does_not_stop_the_reader(tmp_path):
    path = _write_csv(tmp_path / "c.csv", ["a\nb", 'say "x"'])
    assert list(iter_corpus(path)) == ["a\nb", 'say "x"']
    with path.open("a", encoding="utf-8") as fh:
        fh.write('"module cut')
    assert list(iter_corpus(path))[:2] == ["a\nb", 'say "x"']
    path.write_text("content\nx\n", encoding="utf-8")
    with pytest.raises(ValueError, match="'text' column"):
        next(iter_corpus(path))


def test_similar_designs_ignore_names(meter):
    renamed = meter.replace("total", "sum").replace("last", "prev")
    assert shingles(renamed) == shingles(meter)
    index = NearDuplicates(0.6)
    assert not index.seen(shingles(meter))
    assert index.seen(shingles(renamed.replace("take ? BUSY : IDLE", "take ? BUSY : DONE")))
    other = "module x(input c, output reg q); always @(posedge c) q <= ~q; endmodule"
    assert not index.seen(shingles(other))


def test_test_hosts_are_recognised(meter, tmp_path):
    folder = tmp_path / "llm" / "uart" / "worked"
    folder.mkdir(parents=True)
    (folder / "core.v").write_text(meter.replace("total", "sum"), encoding="utf-8")
    (folder / "core_tb.v").write_text("module tb; endmodule", encoding="utf-8")
    hosts = HostIndex.from_folders(None, tmp_path)
    assert len(hosts) == 1
    assert hosts.closest(shingles(meter)) == ("ghost-uart", 1.0)
    assert hosts.closest(shingles("module a; wire b; endmodule"))[1] < 0.25


@pytest.mark.skipif(shutil.which("iverilog") is None, reason="Icarus Verilog is not installed")
def test_build_corpus(meter_source, tmp_path):
    broken = meter_source.replace("module meter", "module broken").replace("state <= BUSY;", "bad")
    renamed = meter_source.replace("total", "sum")
    dead = meter_source.replace("module meter", "module dead").replace(
        "last <= sample", "last <= 0"
    )
    source = _write_csv(tmp_path / "c.csv", ["x", meter_source, renamed, broken, dead])
    out, report = tmp_path / "clean.jsonl", tmp_path / "report.json"
    result = build_corpus(source, out, report, HostIndex({}), CorpusConfig(min_lines=20), jobs=1)
    assert result == json.loads(report.read_text(encoding="utf-8"))
    assert result["rows"] == 5
    assert result["quick_rejected"] == {"size": 1, "exact_duplicate": 1}
    assert result["tool_rejected"]["iverilog"] == 1
    assert result["frontend_rate"] == 1.0
    assert result["accepted"] == 1  # `dead` is a near duplicate of `meter`, or the reverse
    (sample,) = read_samples(out)
    assert sample.top in ("meter", "dead") and sample.base == sample.id
    assert sample.meta["clock"] == ["clk", "posedge"] and sample.meta["resets"] == [
        ["rst_n", False]
    ]
