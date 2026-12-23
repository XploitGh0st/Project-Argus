"""The v2 scan with a small model trained on the repository's fixtures."""

import json

import pytest

pytest.importorskip("torch")

from argus.cli import main  # noqa: E402
from argus.dataset import Sample  # noqa: E402
from argus.detect import detect, format_report, load_design, rerank  # noqa: E402
from argus.exp.prepare import prepare_graph  # noqa: E402
from argus.frontend.source import load_sources  # noqa: E402
from argus.graph.digraph import build_graph  # noqa: E402
from argus.ml.tensors import GraphOptions  # noqa: E402
from argus.ml.train import FusionModel, TrainConfig  # noqa: E402
from argus.text.embed import create_embedder, embed_designs, load_embeddings  # noqa: E402

CLEAN = """module m(input clk, input [7:0] d, output reg [7:0] q);
  always @(posedge clk) q <= d;
endmodule
"""
INFECTED = """module m(input clk, input [7:0] d, output reg [7:0] q);
  wire hit;
  assign hit = d == 8'hA7;
  always @(posedge clk)
    if (hit) q <= ~d;
    else q <= d;
endmodule
"""


@pytest.fixture(scope="module", params=[False, True], ids=["graph", "text"])
def checkpoint(request, tmp_path_factory):
    root = tmp_path_factory.mktemp("model")
    samples = [
        Sample(id="c", dataset="d", base="b", family="f", files={"m.v": CLEAN}, is_trojan=False),
        Sample(id="t", dataset="d", base="b", family="f", files={"m.v": INFECTED},
               is_trojan=True, trojan_lines={"m.v": (2, 3, 5)}, trojan_type="T1"),
    ]  # fmt: skip
    prepared = [prepare_graph(s, build_graph(dict(s.files))) for s in samples]
    texts = {}
    if request.param:
        embed_designs([s.files for s in samples], create_embedder("hash"), root)
        texts = {s.id: load_embeddings(s.files, "hash", root) for s in samples}
    config = TrainConfig(dim=16, layers=2, epochs=60, patience=60, dropout=0.0, text_dim=4,
                         options=GraphOptions(use_text=request.param))  # fmt: skip
    model = FusionModel(config, "cpu").fit(prepared, prepared, texts)
    return model.save(root / "m.pt", {"threshold": 0.5, "embeddings": "hash"})


def test_detect_ranks_the_trojan_first(checkpoint):
    report = detect({"m.v": INFECTED}, checkpoint=checkpoint, top_k=3, device="cpu")
    assert report["alerts"][0]["line"] in (2, 3, 5)
    assert report["alerts"][0]["code"]
    assert len(report["alerts"]) == 3
    json.dumps(report)
    assert "m.v:" in format_report(report)


def test_threshold_sets_the_verdict(checkpoint):
    for threshold, verdict in ((0.0, "suspicious"), (1.1, "no_finding")):
        report = detect({"m.v": CLEAN}, checkpoint=checkpoint, threshold=threshold, device="cpu")
        assert report["verdict"] == verdict


def test_command_line(checkpoint, tmp_path, capsys):
    (tmp_path / "rtl").mkdir()
    (tmp_path / "rtl" / "m.v").write_text(INFECTED, encoding="utf-8")
    options = ["--model", str(checkpoint), "--device", "cpu", "--top-k", "2"]
    code = main(["scan", str(tmp_path / "rtl"), *options, "--format", "json"])
    report = json.loads(capsys.readouterr().out)
    assert code == int(report["verdict"] == "suspicious")
    assert [a["file"] for a in report["alerts"]] == ["m.v", "m.v"]
    assert main(["scan", str(tmp_path / "rtl"), *options, "--threshold", "1.1"]) == 0
    assert "Most suspicious lines" in capsys.readouterr().out
    assert main(["scan", str(tmp_path / "rtl"), "--model", str(tmp_path / "no.pt")]) == 2
    assert "no model at" in capsys.readouterr().err


@pytest.mark.parametrize(
    "text", ["module m(input a); assign = ; endmodule", "", "`K\nmodule m(input a);\x0c\nendmodule"]
)
def test_unreadable_designs_exit_with_2(checkpoint, tmp_path, capsys, text):
    (tmp_path / "m.v").write_text(text, encoding="utf-8")
    assert main(["scan", str(tmp_path / "m.v"), "--model", str(checkpoint)]) == 2
    assert capsys.readouterr().err.startswith("error: ")


def test_a_file_that_is_no_model_exits_with_2(tmp_path, capsys):
    (tmp_path / "m.v").write_text(CLEAN, encoding="utf-8")
    assert main(["scan", str(tmp_path / "m.v"), "--model", str(tmp_path / "m.v")]) == 2
    assert capsys.readouterr().err.startswith("error: ")


def test_headers_belong_to_the_design(checkpoint, tmp_path, monkeypatch):
    for folder, value in (("a", 5), ("b", 9)):
        (tmp_path / "rtl" / folder).mkdir(parents=True)
        header = f"`define K 8'd{value}\n"
        (tmp_path / "rtl" / folder / "defs.vh").write_text(header, encoding="utf-8")
    top = '`include "defs.vh"\n' + INFECTED.replace("8'hA7", "`K") + '`include "gone.vh"\n'
    (tmp_path / "rtl" / "b" / "m.v").write_text(top, encoding="utf-8")
    (tmp_path / "defs.vh").write_text("`define K 8'd200\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)  # a header in the current directory must not be used
    files, folders = load_design("rtl")
    assert list(files) == ["a/defs.vh", "b/defs.vh", "b/m.v"] and folders == []
    unit = load_sources(files)
    assert "`define K 8'd9" in unit.text and "8'd200" not in unit.text and "8'd5" not in unit.text
    report = detect(files, checkpoint=checkpoint, device="cpu")
    assert report["warnings"] == ['b/m.v:9: `include "gone.vh" not found']
    assert "gone.vh" in format_report(report)


@pytest.mark.formal
def test_command_line_confirm(checkpoint, tmp_path, capsys):
    (tmp_path / "m.v").write_text(INFECTED, encoding="utf-8")
    main(["scan", str(tmp_path), "--model", str(checkpoint), "--device", "cpu",
          "--confirm", "--format", "json"])  # fmt: skip
    alerts = json.loads(capsys.readouterr().out)["alerts"]
    status = {a["line"]: a["status"] for a in alerts}
    assert status[5] == "reachable_from_reset"


def test_errors(checkpoint, tmp_path):
    with pytest.raises(FileNotFoundError):
        detect({"m.v": CLEAN}, checkpoint=tmp_path / "none.pt")


def test_rerank_only_demotes_what_is_proved_unreachable():
    alerts = [
        {"rank": 1, "status": "unreachable"},
        {"rank": 2, "status": "unknown"},
        {"rank": 3, "status": "reachable_from_reset"},
    ]
    assert [a["status"] for a in rerank(alerts)] == [
        "unknown", "reachable_from_reset", "unreachable",
    ]  # fmt: skip
    assert [a["rank"] for a in rerank(alerts)] == [1, 2, 3]
