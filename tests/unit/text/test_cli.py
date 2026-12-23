"""``argus text`` commands."""

import argparse
import json

import pytest

from argus.dataset import Sample, write_samples
from argus.text.cli import add_cli
from argus.text.embed import load_embeddings

DESIGN = "module top(input secret_in, output y);\n  assign y = secret_in; // note\nendmodule\n"


def run(*argv):
    parser = argparse.ArgumentParser()
    add_cli(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(["text", *map(str, argv)])
    return args.func(args)


@pytest.fixture()
def samples(tmp_path):
    path = tmp_path / "s.jsonl"
    rows = [
        Sample(id=str(i), dataset="generated", base="b", family="b", files={"t.v": text})
        for i, text in enumerate([DESIGN, DESIGN.replace("= ", "= ~")])
    ]
    write_samples(path, rows)
    return path


def test_embed_and_resume(samples, tmp_path, capsys):
    root = tmp_path / "emb"
    assert run("embed", "--samples", samples, "--model", "hash", "--root", root, "--limit", 1) == 0
    assert "designs    : 1 (1 embedded" in capsys.readouterr().out
    assert run("embed", "--samples", samples, "--model", "hash", "--root", root) == 0
    assert "designs    : 2 (1 embedded" in capsys.readouterr().out
    assert load_embeddings({"t.v": DESIGN}, "hash", root) is not None


def test_embed_trusthub_layout(tmp_path):
    data = tmp_path / "th"
    for variant in ("clean", "infected"):
        (data / "raw" / variant).mkdir(parents=True)
        (data / "raw" / variant / "t.v").write_text(DESIGN + "\n" * (variant == "clean"))
    entry = {"id": "X-T1", "family": "X", "status": "ok", "language": "Verilog",
             "clean_dir": "clean", "infected_dir": "infected"}  # fmt: skip
    (data / "manifest.json").write_text(json.dumps([entry]))
    assert run("embed", "--trusthub", data, "--model", "hash", "--root", tmp_path / "e") == 0
    assert len(list((tmp_path / "e" / "hash").glob("*.npz"))) == 1


@pytest.mark.parametrize(
    "argv",
    [
        ("--model", "hash"),
        ("--model", "hash", "--samples", "missing.jsonl"),
        ("--model", "unknown", "--trusthub", "missing"),
        ("--model", "hash", "--trusthub", "missing"),
    ],
)
def test_embed_errors(argv, tmp_path, capsys):
    assert run("embed", *argv, "--root", tmp_path) == 2
    assert capsys.readouterr().err.startswith("error: ")


def test_normalize(tmp_path, capsys):
    path = tmp_path / "t.v"
    path.write_text(DESIGN, encoding="utf-8")
    assert run("normalize", path) == 0
    assert capsys.readouterr().out == (
        "module s0(input s1, output s2);\nassign s2 = s1;\nendmodule\n"
    )
    assert run("normalize", tmp_path / "missing.v") == 2
