"""E1 on small synthetic designs: one label set carries a signal, the other does not."""

import json

import numpy as np
import pytest

from argus.exp.relabel import MODELS, RelabeledDesign, evaluate_fold

pytest.importorskip("torch_geometric")

from argus.exp.relabel_report import run_relabeled, write_relabeled_report  # noqa: E402


def design(i, family, trojan):
    rng = np.random.default_rng(i)
    n = 200
    y = np.zeros(n, dtype=np.int8)
    if trojan:
        y[20:30] = 1
    x = rng.normal(size=(n, 4)).astype(np.float32)
    x[:, 0] += 3 * y
    noise = rng.permutation(y)
    index = np.arange(n, dtype=np.int32)
    return RelabeledDesign(
        id=f"{family}-{i}", family=family, base=f"{family}-{i // 2}", is_trojan=trojan, x=x,
        names=("a", "b", "n_ctrl", "d"), edge_index=np.stack([index[:-1], index[1:]]),
        edge_type=index[1:] % 3, y_diff=y, y_wl=noise, pair_node=index, pair_line=index // 2,
        ranked=np.ones(n // 2, dtype=bool), y_line=y[::2],
    )  # fmt: skip


@pytest.fixture(scope="module")
def designs():
    return [
        design(10 * f + i, family, i % 2 == 1)
        for f, family in enumerate(("AES", "RS232", "PIC16F84"))
        for i in range(4)
    ]


def test_fold_trains_without_the_held_out_family(designs):
    scores = evaluate_fold(designs, "AES", "diff", seed=0)
    assert set(scores) == set(MODELS)
    assert set(scores["M1"]) == {d.id for d in designs if d.family == "AES"}
    d = next(d for d in designs if d.family == "AES" and d.is_trojan)
    assert d.record(scores["M1"][d.id]).lines["line_auroc"] > 0.9
    assert np.allclose(scores["M5"][d.id], (scores["M1"][d.id] + scores["M3"][d.id]) / 2)


def test_run_resumes_and_report(designs, tmp_path, capsys):
    path = run_relabeled(designs, tmp_path, seeds=(0,), settings={"x": 1})
    capsys.readouterr()
    run_relabeled(designs, tmp_path, seeds=(0,), settings={"x": 1})
    assert capsys.readouterr().out == ""
    doc = json.loads(path.read_text())
    assert set(doc["folds"]) == {f"{k}/{f}/0" for k in ("wl", "diff")
                                 for f in ("AES", "RS232", "PIC16F84")}  # fmt: skip
    text = write_relabeled_report({"Test graphs": path}, tmp_path / "R.md").read_text("utf-8")
    assert "exact / exact" in text and "AES only" in text
    assert "not measured yet" not in text
