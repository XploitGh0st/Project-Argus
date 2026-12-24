"""The runner (on synthetic prepared samples), result files and the report."""

import dataclasses
import json
import random
from types import SimpleNamespace

import numpy as np
import pytest

from argus.dataset import Sample, write_samples
from argus.exp import run as run_module
from argus.exp.prepare import Prepared
from argus.exp.registry import DESCRIPTIONS, VARIANTS, embedding_model, make_model, needs
from argus.exp.report import Results, paired_difference, write_report
from argus.exp.run import ExperimentConfig, load_run, load_samples, run_experiment, shuffled

LINES = 12


def sample(base, kind, dataset="generated", generator="qwen"):
    name = f"{dataset}-{base}-{kind or 'clean'}"
    # A different circuit per base, or the overlap checks would leave out or merge all hosts.
    rng = random.Random(f"{dataset}-{base}")
    lines = [
        f"assign a{i} = b{i} {rng.choice('+-*&|^')} {rng.randrange(10**6)};" for i in range(LINES)
    ]
    return Sample(
        id=name, dataset=dataset, base=f"{dataset}-{base}", family=dataset,
        files={"a.v": "\n".join([f"// {name}"] + lines)},
        is_trojan=kind is not None, trojan_lines={"a.v": (3, 4)} if kind else {},
        trojan_type=kind, generator=generator if kind else None,
    )  # fmt: skip


def prepared(s):
    rng = np.random.default_rng(sum(map(ord, s.id)))
    y = np.zeros(LINES, dtype=np.int8)
    if s.is_trojan:
        y[1:3] = 1
    x = rng.normal(size=(LINES, 3)).astype(np.float32)
    x[:, 0] += 3 * y
    index = np.arange(LINES, dtype=np.int32)
    return Prepared(
        sample=s, x_legacy=x, x_v2=x, names_legacy=("a", "b", "c"),
        names_v2=("rarity2_true", "struct_x", "d"),
        edge_index=np.stack([index[:-1], index[1:]]), edge_kind=np.zeros(LINES - 1, np.int8),
        pair_node=index, pair_line=index, y_node=y,
        lines=tuple(("a.v", i + 2) for i in range(LINES)), ranked=np.ones(LINES, dtype=bool),
        y_line=y,
    )  # fmt: skip


def replace_config(config, **changes):
    return dataclasses.replace(config, **changes)


@pytest.fixture
def config(tmp_path, monkeypatch):
    generated = [sample(f"b{b}", k) for b in range(20) for k in (None, "T1", "T2")]
    external = [sample(f"e{b}", k, "trusthub") for b in range(4) for k in (None, "T1")]
    external += [sample(f"c{b}", None, "clean_ip") for b in range(5)]
    write_samples(tmp_path / "g.jsonl", generated)
    write_samples(tmp_path / "e.jsonl", external)
    monkeypatch.setattr(
        run_module, "prepare_all", lambda samples, jobs: ([prepared(s) for s in samples], {})
    )
    return ExperimentConfig(
        generated=(str(tmp_path / "g.jsonl"),), external=(str(tmp_path / "e.jsonl"),),
        splits=("S1", "S2", "S4"), seeds=(0, 1), models=("random", "hgb-62", "hgb-62/shuffled"),
        results=str(tmp_path / "runs"), line_scores=str(tmp_path / "scores"),
    )  # fmt: skip


def test_run_resume_and_report(config, tmp_path, capsys):
    paths = run_experiment(config)
    assert len(paths) == 2 * 3 * (1 + 2 + 1) and all(p.is_file() for p in paths)
    doc, run = load_run(next(p for p in paths if "S4" in str(p) and p.parent.name == "hgb-62"))
    assert {r.group for r in run.records} == {"trusthub", "clean_ip"}
    assert doc["threshold"] == run.threshold and doc["environment"]["commit"]
    assert np.load(tmp_path / "scores/S1/random/hgb-62/seed0.npz").files

    capsys.readouterr()
    run_experiment(config)
    assert capsys.readouterr().out == ""  # nothing is repeated

    results = Results(config.results, n_resamples=100)
    assert results.cells("S1", "hgb-62")["line_auroc"].mean > 0.8
    assert "design_auroc" not in results.cells("S5", "hgb-62")  # no Trojans there
    found = paired_difference(results, "S1", "hgb-62", "random", "line_auroc", 100)
    assert found is not None and found[1] > 0
    assert paired_difference(results, "S1", "hgb-62", "fusion-rgcn", "line_auroc", 100) is None

    written = write_report(config.results, tmp_path / "out", n_resamples=50)
    text = written["REPORT.md"].read_text(encoding="utf-8")
    assert "| H1 | " in text and "type-T1" in text
    assert "S5 clean real IP" in text and "not measured yet" in text
    assert "HGB, 62 Phase 1 features" in text and "shuffled" in text
    if "localization.svg" in written:  # matplotlib is optional
        assert "Phase 1 HGB" in written["localization.svg"].read_text(encoding="utf-8")
    rows = json.loads(written["matrix.json"].read_text(encoding="utf-8"))
    assert {r["test"] for r in rows} == {"S1", "S2", "S4", "S4-trusthub", "S5"}


def test_every_input_is_part_of_the_fingerprint(config, tmp_path):
    from dataclasses import replace

    from argus.exp.splits import make_folds

    def key(config, model="hgb-62", change=None):
        data = run_module._Data(config, None)
        fold = make_folds("S4", data.generated, data.external, 0)[0]
        if change:
            i = fold.test[0]
            p = data.prepared[i]
            data.prepared[i] = replace(p, sample=replace(p.sample, **change))
        return run_module._fingerprint(config, data, fold, model, 0)

    assert key(config) == key(config)
    assert key(config, change={"family": "other"}) != key(config)
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text("{}")
    b.write_text('{"x": {}}')
    first, second = (replace(config, llm_scores=str(p)) for p in (a, b))
    assert key(first, "llm-prompt") != key(second, "llm-prompt")
    pytest.importorskip("torch")
    wide = replace(config, train={"dim": 77})
    assert key(config, "graph-rgcn") != key(wide, "graph-rgcn")
    assert key(config) == key(wide)


def test_runs_on_different_data_are_not_compared(config, tmp_path):
    run_experiment(replace_config(config, models=("random", "hgb-62")))
    changed = [sample(f"b{b}", k) for b in range(18) for k in (None, "T1", "T2")]
    write_samples(config.generated[0], changed)
    run_experiment(replace_config(config, models=("random",)))
    with pytest.raises(ValueError, match="different data"):
        Results(config.results)


def test_changed_labels_invalidate_a_run(config, tmp_path, capsys):
    run_experiment(config)
    changed = [sample(f"b{b}", k) for b in range(20) for k in (None, "T1", "T3")]
    write_samples(config.generated[0], changed)
    capsys.readouterr()
    run_experiment(config)
    assert "S1/random" in capsys.readouterr().out


def test_hosts_of_the_test_sets_are_left_out(tmp_path):
    body = "\n".join(f"assign w{i} = a[{i}] ^ (b[{i}] & c) | ~d;" for i in range(20))
    module = "module {0}(input [19:0] a, b, input c, d, output y);\n" + body + "\nendmodule\n"
    other = "module m(input clk, d, output reg q);\nalways @(posedge clk) q <= d;\nendmodule\n"

    def design(name, dataset, text, trojan=False):
        return Sample(id=name, dataset=dataset, base=name.split("-")[0], family="f",
                      files={"a.v": text}, is_trojan=trojan, trojan_type="T1" if trojan else None,
                      trojan_lines={"a.v": (2,)} if trojan else {})  # fmt: skip

    write_samples(tmp_path / "g.jsonl", [
        design("copy", "generated", module.format("renamed")),
        design("copy-t1", "generated", module.format("renamed"), True),
        design("new", "generated", other),
    ])  # fmt: skip
    write_samples(tmp_path / "e.jsonl", [design("ip", "clean_ip", module.format("original"))])
    config = ExperimentConfig(
        generated=(str(tmp_path / "g.jsonl"),), external=(str(tmp_path / "e.jsonl"),),
        external_canonical=(str(tmp_path / "e.jsonl"),), splits=("S4",), models=("random",),
    )  # fmt: skip
    generated, external, dropped = load_samples(config)
    assert [s.id for s in generated] == ["new"] and dropped == {"copy": "clean_ip:ip"}
    assert [(s.id, s.dataset) for s in external] == [
        ("ip", "clean_ip"), ("ip@canonical", "clean_ip-canonical"),
    ]  # fmt: skip


def test_near_copies_share_one_base(tmp_path):
    def body(ops):
        return "module m(input [19:0] a, b, input c, d, output y);\n" + "\n".join(
            f"assign w{i} = a[{i}] {op} (b[{i}] & c) | ~d;" for i, op in enumerate(ops)
        ) + "\nendmodule\n"  # fmt: skip

    texts = {"p": body("^" * 20), "q": body("^" * 18 + "++"), "r": body("*-+&|" * 4)}
    samples = [
        Sample(id=k, dataset="generated", base=k, family=k, files={"a.v": t})
        for k, t in texts.items()
    ]
    write_samples(tmp_path / "g.jsonl", samples)
    config = ExperimentConfig((str(tmp_path / "g.jsonl"),), ("S1",), ("random",))
    generated, _, _ = load_samples(config)
    assert {s.id: s.base for s in generated} == {"p": "p", "q": "p", "r": "r"}


def test_wide_constant_rule():
    model = make_model("const-compare").fit([], [])
    text = "assign a = b == 16'hbeef;\n// c == 8'h1\nassign d = 4'd3 != e;\nf <= 8'h3;\n"
    lines = (("a.v", 1), ("a.v", 3), ("a.v", 4))
    p = SimpleNamespace(sample=SimpleNamespace(files={"a.v": text}), lines=lines)
    assert model.predict(p).tolist() == [16.0, 4.0, 0.0]


def test_config_file(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("generated: [a]\nsplits: [S1]\nmodels: [hgb-62]\n")
    assert ExperimentConfig.load(path).models == ("hgb-62",)
    path.write_text("generated: [a]\nsplits: [S1]\nmodels: [text-hgb]\n")
    with pytest.raises(ValueError, match="embeddings"):
        ExperimentConfig.load(path)
    path.write_text("generated: [a]\nsplits: [S1]\nmodels: []\nepochs: 3\n")
    with pytest.raises(ValueError, match="epochs"):
        ExperimentConfig.load(path)


def test_shuffled_keeps_counts_and_breaks_the_link():
    originals = [prepared(sample(f"b{b}", k)) for b in range(30) for k in (None, "T1")]
    mixed = shuffled(originals, 0)
    assert sum(p.y_line.sum() for p in mixed) == sum(p.y_line.sum() for p in originals)
    assert sum(p.sample.is_trojan for p in mixed) == 30
    assert any((a.y_line != b.y_line).any() for a, b in zip(mixed, originals, strict=True))


def test_registry():
    pytest.importorskip("torch")
    for name, spec in DESCRIPTIONS.items():
        assert needs(name) == spec.text
        if name != "llm-prompt":
            make_model(name)
    for variant in VARIANTS:
        make_model(f"fusion-rgcn/{variant}", {"dim": 16})
    assert make_model("fusion-hgt/no-cdep").config.options.control_dep == "none"
    for bad in ("nope", "hgb-62/no-cdep", "fusion-rgcn/nope", "llm-prompt"):
        with pytest.raises(ValueError):
            make_model(bad)


def test_precomputed_scores(tmp_path):
    path = tmp_path / "s.json"
    p = prepared(sample("b0", "T1"))
    path.write_text(json.dumps({p.sample.id: {"a.v:3": 0.7}}))
    model = make_model("llm-prompt", llm_scores=str(path)).fit([], [])
    assert model.predict(p).tolist() == [0, 0.7] + [0] * (LINES - 2)
    with pytest.raises(KeyError):
        model.predict(SimpleNamespace(sample=SimpleNamespace(id="x"), lines=()))


def test_embeddings_of_a_variant():
    assert embedding_model("fusion-rgcn", "hash") == "hash"
    assert embedding_model("fusion-rgcn/verilog-coder", "hash") == "verilog-coder-1.5b"
    assert embedding_model("text-hgb/verilog-coder", "hash") == "verilog-coder-1.5b"
    assert embedding_model("graph-rgcn", "hash") is None
    with pytest.raises(ValueError, match="no variant"):
        embedding_model("graph-rgcn/verilog-coder", "hash")


def test_upper_limit_has_no_value_where_a_model_can_exceed_it(config, tmp_path):
    from argus.exp.report import LINE_COLUMNS, NOT_A_LIMIT, _metric_rows

    config = replace_config(config, splits=("S1",), seeds=(0,), models=("best-possible", "hgb-62"))
    run_experiment(config)
    results = Results(config.results, 20)
    limit, model = _metric_rows(results, "S1", ["best-possible", "hgb-62"], LINE_COLUMNS)
    column = 1 + LINE_COLUMNS.index(NOT_A_LIMIT[0])
    assert limit[column] == "–"
    assert model[column] != "–"
    # 5% of the 12 lines is a budget of one line, for two Trojan lines.
    assert limit[1 + LINE_COLUMNS.index("line_top5pct_recall")].startswith("0.500")


def test_untrained_networks_are_named_below_the_controls(tmp_path):
    from argus.exp.report import _untrained_note

    path = tmp_path / "untrained_control.json"
    assert _untrained_note(path) == []
    names = ("untrained_line_auroc", "untrained_design_auroc", "random_line_auroc")
    values = {**dict.fromkeys(names, 0.25), "random_design_auroc": 0.75}
    path.write_text(json.dumps({"mean": values, "std": values, "networks": [{}, {}]}))
    note = _untrained_note(path)[0]
    assert "2 networks" in note
    assert "0.250 ± 0.250" in note
    assert "0.750" in note
