"""End-to-end run of scripts/eval/embedding_choice.py on synthetic samples."""

import importlib.util
import json
import random
from pathlib import Path

import numpy as np
import pytest

from argus.dataset import Sample, write_samples

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "eval" / "embedding_choice.py"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("embedding_choice", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def synthetic(count):
    """Pairs of a random datapath and the same design with a wide-compare Trojan."""
    rng = random.Random(0)
    samples = []
    for i in range(count):
        ops = [f"  assign w{k} = a {rng.choice('+-&|^')} b{k % 3};" for k in range(12)]
        body = ["module host(input clk, input [31:0] a);", *ops, "endmodule"]
        at = rng.randint(2, 11)
        trojan = [f"  wire t = a == 32'h{rng.getrandbits(32):08x};", "  assign x = t ? ~a : a;"]
        infected = body[:at] + trojan + body[at:]
        common = {"dataset": "generated", "base": f"d{i}", "family": f"d{i}"}
        samples.append(Sample(id=f"{i}c", files={"h.v": "\n".join(body)}, **common))
        samples.append(
            Sample(
                id=f"{i}t",
                files={"h.v": "\n".join(infected)},
                is_trojan=True,
                trojan_lines={"h.v": (at + 1, at + 2)},
                **common,
            )
        )
    return samples


def test_report(script, tmp_path, capsys):
    path = tmp_path / "s.jsonl"
    write_samples(path, synthetic(14))
    out = tmp_path / "choice.json"
    argv = ["--samples", str(path), "--models", "hash", "--root", str(tmp_path / "emb"),
            "--out", str(out), "--designs", "20", "--seeds", "0", "1",
            "--components", "8"]  # fmt: skip
    assert script.main(argv) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["selected"] == "hash"
    assert report["samples"]["designs"] == 20
    assert report["samples"]["bases"] == 10
    row = report["models"][0]
    assert [f["seed"] for f in row["folds"]] == [0, 1]
    assert row["pr_auc_mean"] == pytest.approx(np.mean([f["pr_auc"] for f in row["folds"]]))
    # Trojan lines look different from the host here; far above the share of positives.
    assert row["pr_auc_mean"] > 5 * row["folds"][0]["trojan_line_share"]
    assert row["cost"]["designs_embedded"] == 20
    assert row["cost"]["peak_memory_mb"] is None
    assert "selected hash" in capsys.readouterr().out
    assert script.main(argv) == 0  # everything cached: the recorded cost is kept
    assert json.loads(out.read_text(encoding="utf-8"))["models"][0]["cost"] == row["cost"]


def test_bases_never_cross_the_split(script):
    samples = synthetic(10)
    for seed in range(5):
        held_out = script.split_bases(samples, 0.3, seed)
        assert len(held_out) == 3
    with pytest.raises(ValueError, match="two base designs"):
        script.split_bases(samples[:2], 0.3, 0)


def test_line_labels(script):
    sample = synthetic(1)[1]
    labels = script.line_labels(sample)
    assert labels.sum() == 2
    lines = [line for line in sample.files["h.v"].split("\n") if line.strip()]
    assert all(
        ("32'h" in line or "t ?" in line) == bool(y) for line, y in zip(lines, labels, strict=True)
    )


def test_errors(script, tmp_path, capsys):
    path = tmp_path / "s.jsonl"
    write_samples(path, synthetic(1))
    out = tmp_path / "o.json"
    argv = ["--samples", str(path), "--models", "hash", "--root", str(tmp_path / "e")]
    assert script.main([*argv, "--out", str(out)]) == 2
    assert not out.exists()
    assert "error:" in capsys.readouterr().err
