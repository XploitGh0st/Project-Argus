import argparse
import json
import shutil

import pytest

from argus.datagen import pipeline
from argus.datagen.cli import add_cli
from argus.datagen.gate import GateResult, TestbenchConfig
from argus.datagen.insert import EditError
from argus.datagen.llm import LLMClient, LLMError, request_key
from argus.datagen.pipeline import Paths, build, generate, infect, plan_jobs
from argus.datagen.prompts import make_task
from argus.dataset import Sample, read_samples, write_samples

FAST = TestbenchConfig(cycles=300, forced_cycles=1200)
needs_icarus = pytest.mark.skipif(
    shutil.which("iverilog") is None, reason="Icarus Verilog is not installed"
)


class CannedClient(LLMClient):
    """Answers from a function and stores the replies like the real client."""

    def __init__(self, model, cache_dir, answer):
        super().__init__(model, cache_dir)
        self.answer = answer

    def chat(self, messages, params, seed):
        key = request_key(self.model, messages, params, seed)
        document = {
            "text": self.answer(messages),
            "usage": {"prompt_tokens": 100, "completion_tokens": 10},
            "seconds": 0.0,
        }
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self.cache_dir / f"{key}.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        return self.cached(key)


@pytest.fixture()
def paths(meter, tmp_path, monkeypatch):
    monkeypatch.setenv("ARGUS_CACHE", str(tmp_path / "cache"))
    found = Paths(tmp_path / "generated")
    host = Sample("g1", "generated", "g1", "g1", {"design.v": meter}, "meter",
                  meta={"clock": ["clk", "posedge"], "input_bits": 25})  # fmt: skip
    write_samples(found.clean, [host])
    return found


def test_a_longer_plan_extends_a_shorter_one(meter):
    clean = [Sample(f"g{i}", "generated", f"g{i}", f"g{i}", {"d.v": meter}) for i in range(3)]
    styles = {s.id: ["counter", "compare"] for s in clean}
    jobs = plan_jobs(clean, styles, "m", 30)
    assert plan_jobs(clean, styles, "m", 7) == jobs[:7]
    assert len({j.id for j in jobs}) == 30
    assert {(j.base, j.trojan_type) for j in jobs[:12]} == {
        (s.id, t) for s in clean for t in ("T1", "T2", "T3", "T4")
    }
    assert jobs[:12] != plan_jobs(clean, styles, "other", 12)


def test_a_leak_must_send_a_host_value(meter, meter_info, edit_reply, total_line):
    task = make_task(meter, meter_info, "T2", "counter", "x")
    task = pipeline.Task(**{**vars(task), "candidates": (total_line,)})
    with pytest.raises(EditError) as caught:
        infect(meter, meter_info, task, edit_reply("~total"), "x")
    assert caught.value.reason == "type_mismatch"
    infected, trigger = infect(meter, meter_info, task, edit_reply("last"), "x")
    assert trigger == "lap_done" and "lap_done ? last" in infected


@needs_icarus
def test_generate_then_build(paths, edit_reply, total_line, monkeypatch):
    """One job whose first reply fails and whose second passes, rebuilt from the cache."""

    def answer(messages):
        good = edit_reply()
        request = messages[5]["content"]
        line = next(n for n in range(1, 60) if f"  line {n}: " in request)
        target = request.split(f"  line {line}: ")[1].split("\n")[0]
        name = target.replace("assign ", "").split()[0]
        value = target.split("=", 1)[1].rstrip(";")
        text = target.split("=")[0] + f"= lap_done ? ~({value}) : ({value});"
        good = good.split("[LINE")[0] + f"[LINE {line}]\n{text}\n[END]"
        assert name in text
        return good if len(messages) > 6 else good.replace("28'h9c40e17", "28'h5")

    client = CannedClient("canned", paths.llm_cache, answer)
    lines = []
    summary = generate(paths, client, 1, parallel=1, gate_jobs=1, config=FAST, types=["T1"],
                       progress=lines.append)  # fmt: skip
    assert (summary["jobs"], summary["passed"], summary["attempts"]) == (1, 1, 2)
    assert summary["completion_tokens"] == 20
    # Finished jobs are not repeated.
    assert generate(paths, client, 1, gate_jobs=1, config=FAST, types=["T1"])["jobs"] == 0

    monkeypatch.setattr(
        pipeline,
        "check_reachable",
        lambda candidate: GateResult(True, checks={"formal": "reachable_under_abstraction"}),
    )
    report_path = paths.root / "gate.json"
    report = build(paths, report_path, jobs=1, config=FAST)
    assert report == json.loads(report_path.read_text(encoding="utf-8"))
    assert (report["samples"], report["pass_rate"], report["clean_designs"]) == (1, 1.0, 1)
    assert report["first_attempt_reasons"] == {"trivial_trigger": 1}
    assert report["by_generator"]["canned"]["passed_first"] == 0
    assert report["config"]["build_version"] == pipeline.BUILD_VERSION
    assert report["near_duplicates"]["pairs"] == 0
    first = paths.samples.read_bytes()
    clean, infected = read_samples(paths.samples)
    assert infected.base == clean.id and infected.generator == "canned"
    assert infected.trojan_type == "T1" and infected.trojan_lines["design.v"]
    assert infected.meta["trigger"] in infected.files["design.v"]
    assert "lap_done" not in first.decode() and "clk" not in infected.files["design.v"]
    assert "clock" not in clean.meta
    build(paths, report_path, jobs=1, config=FAST)
    assert paths.samples.read_bytes() == first  # reproducible

    # An unreachable trigger removes the sample.
    monkeypatch.setattr(
        pipeline, "check_reachable", lambda candidate: GateResult(False, "unreachable", "never")
    )
    shutil.rmtree(paths.root.parent / "cache")
    report = build(paths, report_path, jobs=1, config=FAST)
    assert report["final_reasons"] == {"unreachable": 1}
    assert [s.is_trojan for s in read_samples(paths.samples)] == [False]


def test_generation_stops_when_the_server_is_gone(paths):
    def answer(messages):
        raise LLMError("connection refused")

    client = CannedClient("canned", paths.llm_cache, answer)
    summary = generate(paths, client, 3, parallel=1, gate_jobs=1, config=FAST)
    assert summary["error"] == "connection refused" and summary["jobs"] == 0
    assert not paths.jobs("canned").exists()


def test_build_needs_its_inputs(tmp_path, paths):
    with pytest.raises(FileNotFoundError, match="corpus"):
        build(Paths(tmp_path / "empty"), tmp_path / "r.json")
    with pytest.raises(FileNotFoundError, match="generate"):
        build(paths, tmp_path / "r.json")


@pytest.fixture()
def parser():
    found = argparse.ArgumentParser()
    add_cli(found.add_subparsers(required=True))
    return found


def test_cli_warns_when_the_synthesis_check_is_skipped(parser, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("argus.datagen.tools.find_tool", lambda name: None)
    args = parser.parse_args(["dataset", "build", "--root", str(tmp_path / "none")])
    assert args.func(args) == 2
    assert "yosys not found" in capsys.readouterr().err


def test_cli_errors(parser, tmp_path, capsys):
    root = str(tmp_path / "none")
    for command in (
        ["generate", "--root", root, "--server", "http://127.0.0.1:9", "--generator", "m"],
        ["build", "--root", root, "--report", str(tmp_path / "r.json")],
        ["corpus", "--source", "missing.csv", "--root", root, "--ghost", str(tmp_path / "no")],
        ["corpus", "--source", "missing.csv", "--root", root, "--trusthub", ""],
    ):
        args = parser.parse_args(["dataset", *command])
        assert args.func(args) == 2
        assert "error:" in capsys.readouterr().err
