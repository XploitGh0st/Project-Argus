"""E5 bookkeeping with a fake formal stage."""

import json

import numpy as np

from argus.dataset import Sample
from argus.exp import formal_eval


def design(name, trojan):
    text = "\n".join(f"assign a{i} = b{i};" for i in range(8))
    return Sample(id=name, dataset="d", base=name, family="f", files={"m.v": text},
                  is_trojan=trojan, trojan_lines={"m.v": (2,)} if trojan else {})  # fmt: skip


def test_check_summarize_and_resume(tmp_path, monkeypatch):
    calls = []

    def confirm(files, top, locations, config, max_workers):
        calls.append(locations)
        return [
            {"file": f, "line": n, "status": "unreachable" if n == 1 else "unknown",
             "detail": "", "conditions": [], "seconds": 0.1}
            for f, n in locations
        ]  # fmt: skip

    monkeypatch.setattr(formal_eval, "confirm_alerts", confirm)
    samples = [design("t", True), design("c", False)]
    scores = {s.id: np.arange(8, 0, -1, dtype=float) for s in samples}
    doc = formal_eval.check_designs(samples, scores, tmp_path / "o.json")
    assert calls[0][0] == ("m.v", 1) and len(calls) == 2
    row = doc["summary"]["d"]["k"]["5"]
    assert row["alerts"] == 10 and row["true_alerts"] == 1
    assert row["false_alerts_per_design"] == 4.5
    assert row["false_alerts_per_design_after"] == 3.5
    assert row["true_alert_survival"] == 1.0
    formal_eval.check_designs(samples, scores, tmp_path / "o.json")
    assert len(calls) == 2
    # Another ranking, as after a new training, is checked again.
    scores["t"] = scores["t"][::-1].copy()
    formal_eval.check_designs(samples, scores, tmp_path / "o.json")
    assert len(calls) == 3 and calls[2][0] == ("m.v", 8)
    # The summary covers the given designs, not everything in the file.
    only = formal_eval.check_designs(samples[:1], scores, tmp_path / "o.json")
    assert only["summary"]["all"]["designs"] == 1
    scores["t"] = scores["t"][::-1].copy()
    doc = formal_eval.check_designs(samples, scores, tmp_path / "o.json")
    assert json.loads((tmp_path / "o.json").read_text())["summary"] == doc["summary"]


def test_select_designs_is_balanced_and_repeatable():
    samples = [design(f"t{i}", True) for i in range(9)] + [design(f"c{i}", False) for i in range(9)]
    scores = {s.id: np.zeros(8) for s in samples[:-1]}
    chosen = formal_eval.select_designs(samples, scores, 4)
    assert [s.is_trojan for s in chosen] == [True] * 4 + [False] * 4
    assert chosen == formal_eval.select_designs(samples, scores, 4)
    assert len(formal_eval.select_designs(samples, scores, None)) == 17
