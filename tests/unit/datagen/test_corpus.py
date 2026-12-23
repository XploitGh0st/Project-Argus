import csv
import json
import random
import shutil
import statistics

import pytest

from argus.datagen.corpus import (
    CorpusConfig,
    HostIndex,
    NearDuplicates,
    build_corpus,
    iter_corpus,
    quick_reject,
    shingles,
    similar_pairs,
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


@pytest.mark.parametrize("similarity", [0.3, 0.5, 0.7, 0.9])
def test_the_estimate_is_close_to_the_true_similarity(similarity):
    rng = random.Random(similarity)
    index = NearDuplicates(0.6)
    size = 600
    shared = round(2 * size * similarity / (1 + similarity))
    estimates = []
    for _ in range(40):
        values = [rng.getrandbits(64) for _ in range(2 * size - shared)]
        first, second = frozenset(values[:size]), frozenset(values[size - shared :])
        assert len(first & second) / len(first | second) == pytest.approx(similarity, abs=0.01)
        estimates.append(index.estimate(first, second))
    # The standard deviation of one estimate is sqrt(s * (1 - s) / 128), at most 0.044.
    assert statistics.mean(estimates) == pytest.approx(similarity, abs=0.03)
    assert all(abs(e - similarity) < 0.18 for e in estimates)


def test_similar_real_designs_are_found_and_others_kept(meter):
    index = NearDuplicates(0.6)
    assert not index.seen(shingles(meter))
    items = "".join(f"  wire [{k}:0] w{k} = total[{k}:0] ^ last;\n" for k in range(1, 40))
    extended = meter.replace("endmodule", items + "endmodule")
    exact = len(shingles(meter) & shingles(extended)) / len(shingles(meter) | shingles(extended))
    assert exact < 0.5
    assert not index.seen(shingles(extended))
    assert index.seen(shingles(extended.replace("w7", "other")))


def test_similar_pairs_are_exact():
    designs = {
        "c": frozenset(range(100)),
        "a": frozenset(range(10, 100)),
        "b": frozenset(range(55, 100)),
        "d": frozenset(range(500, 600)),
    }
    assert similar_pairs(designs, 0.5) == [("a", "c", 0.9), ("a", "b", 0.5)]
    assert len(similar_pairs(designs, 0.01)) == 3


def test_shingles_ignore_the_notation(meter_source, meter):
    assert shingles(meter_source.replace("`LIMIT", "24'h100000")) >= shingles(meter)
    assert shingles("assign a = (b == 8'd255);") == shingles("assign c = d == 8'hFF;")
    assert shingles("assign a = b == 8'd255;") != shingles("assign a = b == 8'd254;")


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
