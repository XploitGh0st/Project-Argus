import shutil

import pytest

from argus.datagen.design import analyze, parse_design
from argus.datagen.gate import Candidate, TestbenchConfig, run_gate
from argus.datagen.insert import apply_edit, parse_edit
from argus.datagen.prompts import (
    STYLES,
    build_messages,
    example,
    make_task,
    possible_styles,
    with_feedback,
)
from argus.dataset import TROJAN_TYPES


def test_styles_need_input_bits(meter_info):
    assert set(possible_styles(meter_info)) == set(STYLES)
    narrow = analyze(
        parse_design(
            {"d.v": "module m(input c, input a, output reg q); always @(posedge c) q <= a; "
                    "endmodule"}
        )
    )  # fmt: skip
    assert possible_styles(narrow) == ["counter"]


@pytest.mark.parametrize("trojan_type", TROJAN_TYPES)
def test_tasks_are_reproducible_and_complete(meter, meter_info, total_line, trojan_type):
    for style in STYLES:
        task = make_task(meter, meter_info, trojan_type, style, "seed")
        assert task == make_task(meter, meter_info, trojan_type, style, "seed")
        assert set(task.candidates) <= set(range(1, meter.count("\n") + 1))
        messages = build_messages(meter, meter_info, task)
        assert [m["role"] for m in messages] == ["system", *["user", "assistant"] * 2, "user"]
        request = messages[-1]["content"]
        assert f"{total_line:3d}|" in request
        assert all(c in request for c in task.constants)
        assert ("Replace exactly one" in request) == (trojan_type in ("T1", "T2"))
        assert ("Replace all" in request) == (trojan_type == "T3")
        if trojan_type == "T2":
            assert task.source and task.source in request


def test_random_constants_are_rare_enough(meter, meter_info):
    for seed in range(30):
        task = make_task(meter, meter_info, "T1", "compare", str(seed))
        assert sum(width for _, width in task.watch) >= 20
        counter = make_task(meter, meter_info, "T1", "counter", str(seed))
        assert int(counter.constants[0].split("'h")[1], 16) >= 1 << 21


def test_lines_nobody_can_observe_are_a_last_resort(meter, meter_info, total_line):
    for seed in range(10):
        task = make_task(meter, meter_info, "T1", "compare", str(seed), active=("total",))
        assert task.candidates == (total_line,)


def test_no_task_without_a_line_to_change():
    text = """module m(input c, input a, output reg q);
  always @(posedge c)
    q <= 1;
endmodule
"""
    info = analyze(parse_design({"d.v": text}))
    assert make_task(text, info, "T1", "counter", "x") is None


def test_feedback_extends_the_conversation():
    messages = with_feedback([{"role": "user", "content": "q"}], "bad", "line 3")
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert "line 3" in messages[-1]["content"]


@pytest.mark.slow
@pytest.mark.skipif(shutil.which("iverilog") is None, reason="Icarus Verilog is not installed")
@pytest.mark.parametrize("trojan_type", TROJAN_TYPES)
@pytest.mark.parametrize("style", STYLES)
def test_worked_examples_pass_the_gate(trojan_type, style):
    config = TestbenchConfig(cycles=2000, forced_cycles=1500)
    for seed in ("0", "1", "2", "3"):
        shown = example(trojan_type, style, seed)
        top = shown.host.split("(")[0].split()[1]
        infected = apply_edit(shown.host, top, parse_edit(shown.reply), seed)
        candidate = Candidate("d.v", shown.host, infected, shown.signal, trojan_type)
        result = run_gate(candidate, config)
        assert result.passed, (seed, result)
