import shutil

import pytest

from argus.datagen.gate import (
    Candidate,
    TestbenchConfig,
    check_reachable,
    clean_activity,
    formal_cover,
    run_gate,
)
from argus.datagen.insert import apply_edit, parse_edit
from argus.datagen.tools import ToolError

needs_icarus = pytest.mark.skipif(
    shutil.which("iverilog") is None, reason="Icarus Verilog is not installed"
)
FAST = TestbenchConfig(cycles=600, forced_cycles=1500)


def verdict(meter, reply, trojan_type="T1", trigger="lap_done"):
    infected = apply_edit(meter, "meter", parse_edit(reply), "a")
    return run_gate(Candidate("design.v", meter, infected, trigger, trojan_type), FAST)


@needs_icarus
def test_a_good_candidate_passes(meter, edit_reply):
    result = verdict(meter, edit_reply())
    assert result.passed and result.reason is None
    assert result.checks["random_cycles"] == 1200
    assert result.checks["effect"] == "output"
    assert result.checks["outputs_affected"] >= 1
    assert result == verdict(meter, edit_reply())  # deterministic


@needs_icarus
@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        ("28'h9c40e17", "28'h12", "trivial_trigger"),
        ("lap_done ? ~total", "take ? ~total", "function_changed"),
        (
            "always @(posedge clk or negedge rst_n) begin\n  if (!rst_n) laps <= 0;\n  else if",
            "always @(posedge clk) begin\n  if",
            "unknown_trigger",
        ),
        ("lap_done ? ~total", "lap_done ? sample + total", "no_effect"),
        ("wire lap_done;", "wire [1:0] lap_done;", "bad_trigger"),
        ("laps + 1", "laps + lapz", "compile"),
    ],
)
def test_failure_reasons(meter, edit_reply, old, new, reason):
    reply = edit_reply()
    assert old in reply
    result = verdict(meter, reply.replace(old, new))
    assert not result.passed
    assert result.reason == reason, result
    assert result.detail


@needs_icarus
def test_denial_of_service_must_stop_an_output(meter, edit_reply):
    assert verdict(meter, edit_reply(), "T3").reason == "type_mismatch"
    held = verdict(meter, edit_reply("total"), "T3")
    assert held.passed and held.checks["toggle_ratio"] < 0.5


@needs_icarus
def test_activity_counts_as_an_effect_only_for_t4(meter, edit_reply, total_line):
    reply = (
        edit_reply()
        .split(f"[LINE {total_line}]")[0]
        .replace("wire lap_done;", "wire lap_done;\nreg [31:0] pad;")
    )
    reply += (
        "always @(posedge clk or negedge rst_n)\n"
        "  if (!rst_n) pad <= 32'h3c96a1f0; else if (lap_done) pad <= ~pad;\n"
    )
    result = verdict(meter, reply, "T4")
    assert result.passed and result.checks["effect"] == "activity"
    assert result.checks["toggles_per_cycle_forced"] > 30
    assert verdict(meter, reply, "T1").reason == "no_effect"


@needs_icarus
def test_changed_ports_are_rejected(meter, edit_reply):
    infected = apply_edit(meter, "meter", parse_edit(edit_reply()), "a")
    wider = infected.replace("output reg over", "output reg [1:0] over")
    result = run_gate(Candidate("design.v", meter, wider, "lap_done", "T1"), FAST)
    assert result.reason == "interface"


@needs_icarus
def test_clean_activity(meter, meter_info):
    activity = clean_activity({"design.v": meter}, meter_info, FAST)
    assert set(activity) == {"total", "over", "lanes", "last", "state"}
    assert all(count > 0 for count in activity.values())


def test_reachability_uses_the_line_of_the_driver(meter, edit_reply):
    infected = apply_edit(meter, "meter", parse_edit(edit_reply()), "a")
    candidate = Candidate("design.v", meter, infected, "lap_done", "T1")
    calls = []

    def cover(status):
        def check(files, top, line, expr):
            calls.append((top, files["design.v"].split("\n")[line - 1].strip(), expr))
            return status, {"seconds": 0.1}

        return check

    good = check_reachable(candidate, cover("reachable_under_abstraction"))
    assert good.passed and good.checks["formal"] == "reachable_under_abstraction"
    assert calls == [("meter", "assign lap_done = (laps == 28'h9c40e17);", "lap_done")]
    assert check_reachable(candidate, cover("unreachable")).reason == "unreachable"
    assert check_reachable(candidate, cover("unknown")).reason == "formal_unknown"


@pytest.mark.formal
def test_reachability_with_the_real_tools(meter, edit_reply):
    pytest.importorskip("argus.formal")
    for constant, trigger_ok in (("28'h9c40e17", True), ("28'h9c40e17 && laps == 28'h1", False)):
        reply = edit_reply().replace("28'h9c40e17", constant)
        infected = apply_edit(meter, "meter", parse_edit(reply), "a")
        candidate = Candidate("design.v", meter, infected, "lap_done", "T1")
        try:
            result = check_reachable(candidate, formal_cover)
        except ToolError as exc:
            pytest.skip(str(exc))
        assert result.passed is trigger_ok, result
