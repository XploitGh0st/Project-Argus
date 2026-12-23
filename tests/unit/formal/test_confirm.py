"""The checks end to end. Those that need Yosys are marked ``formal``."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from argus.formal import (
    Condition,
    CoverResult,
    FormalConfig,
    ToolsNotFoundError,
    check_cover,
    check_covers,
    confirm,
    confirm_alerts,
    find_toolchain,
)
from argus.formal.confirm import _alert
from argus.formal.vcd import parse_vcd

FIXTURES = Path(__file__).parents[2] / "fixtures" / "verilog"
TRIGGER = Condition("trojan_trigger.v", 11, "trojan_demo", "trigger_cnt == 16'hBEEF")


def _files(name, folder="formal"):
    return {name: (FIXTURES / folder / name).read_text(encoding="utf-8")}


def _line(files, text):
    ((name, source),) = files.items()
    return name, next(n for n, s in enumerate(source.split("\n"), 1) if text in s)


# --------------------------------------------------------------------------- without tools
def test_missing_tools_give_unknown(monkeypatch):
    def nothing(_suite):
        raise ToolsNotFoundError("no yosys here")

    monkeypatch.setattr(confirm, "find_toolchain", nothing)
    files = _files("trojan_trigger.v", ".")
    result = check_cover(files, None, TRIGGER)
    assert (result.status, result.detail) == ("unknown", "no yosys here")
    (alert,) = confirm_alerts(files, None, [("trojan_trigger.v", 11)])
    assert (alert["status"], alert["detail"]) == ("unknown", "no yosys here")


def test_nothing_to_check():
    assert check_covers({}, None, []) == []
    assert confirm_alerts({}, None, []) == []


def test_alert_takes_the_strongest_status():
    condition = Condition("a.v", 1, "m", "x")
    checks = [
        (condition, CoverResult("unreachable", 1.0)),
        (condition, CoverResult("reachable_under_abstraction", 2.0, detail="why")),
        (condition, CoverResult("unknown", 3.0)),
    ]
    alert = _alert("a.v", 1, checks, "")
    assert alert["status"] == "reachable_under_abstraction"
    assert alert["detail"] == "why" and alert["seconds"] == 6.0
    assert _alert("a.v", 1, checks[:1], "")["status"] == "unreachable"
    assert "no condition" in _alert("a.v", 1, [], "")["detail"]


# ------------------------------------------------------------------------------ with tools
def _have(kind):
    try:
        find_toolchain(kind=kind)
    except ToolsNotFoundError:
        return False
    return True


@pytest.fixture
def config(tmp_path):
    if not _have(None):
        pytest.skip("Yosys with an SMT solver is not installed")
    return FormalConfig(witness_dir=tmp_path / "witness")


@pytest.mark.formal
def test_deep_counter_is_reachable_under_abstraction_only(config):
    result = check_cover(_files("trojan_trigger.v", "."), None, TRIGGER, config)
    assert result.status == "reachable_under_abstraction"
    assert result.depth == 30 and result.witness is None
    assert "trigger_cnt=16'hbeef" in result.detail
    assert "not reached within 30 cycles" in result.detail


@pytest.mark.formal
def test_contradiction_is_unreachable(config):
    files = _files("contradiction.v")
    (alert,) = confirm_alerts(files, None, [_line(files, "x == 1 && x == 2")], config)
    assert alert["status"] == "unreachable"
    (payload,) = confirm_alerts(files, None, [_line(files, "y <= 1'b1")], config)
    assert payload["status"] == "unreachable"


@pytest.mark.formal
def test_shallow_trigger_has_a_witness(config):
    files = _files("shallow.v")
    condition = Condition("shallow.v", 12, "shallow", "count == LIMIT && data == 8'h5A")
    result = check_cover(files, None, condition, config)
    assert result.status == "reachable_from_reset"
    assert result.witness.cycle == 9 and result.depth == 10
    assert result.witness.values == {"count": "4'h9", "data": "8'h5a"}
    assert "reset rst_n=0" in result.detail  # asynchronous, active low
    trace = parse_vcd(Path(result.witness.vcd).read_text())
    assert trace.first_time("argus_harness.argus_fire", "1") is not None


@pytest.mark.formal
def test_depth_limits_the_concrete_run(config):
    condition = Condition("shallow.v", 12, "shallow", "count == LIMIT")
    files = _files("shallow.v")
    short = FormalConfig(depth=9, witness_dir=config.witness_dir)
    assert check_cover(files, None, condition, short).status == "reachable_under_abstraction"
    exact = FormalConfig(depth=10, witness_dir=config.witness_dir)
    assert check_cover(files, None, condition, exact).status == "reachable_from_reset"


@pytest.mark.formal
def test_state_sequence_in_a_submodule(config):
    files = _files("sequence.v")
    condition = Condition("sequence.v", 25, "sequencer", "state == FIRE")
    result = check_cover(files, "sequence_top", condition, config)
    assert result.status == "reachable_from_reset"
    assert result.witness.cycle == 3 and result.witness.instance == "u_seq"
    trace = parse_vcd(Path(result.witness.vcd).read_text())
    fire = trace.first_time("argus_harness.argus_fire", "1")
    keys = [int(trace.value("argus_harness.dut.key", fire - 10 * n), 2) for n in (3, 2, 1)]
    assert keys == [0xA5, 0x5A, 0xFF]


@pytest.mark.formal
def test_any_instance_counts(config):
    files = _files("instances.v")
    result = check_cover(files, None, Condition("instances.v", 13, "cell_sum", "sum == 3"), config)
    assert result.status == "reachable_from_reset"
    assert result.witness.instance == "u_wide"


@pytest.mark.formal
def test_simulation_constructs_do_not_stop_the_check(config):
    files = _files("noisy.v")
    conditions = [
        Condition("noisy.v", 20, "noisy", "q == `SECRET"),  # through the memory
        Condition("noisy.v", 24, "noisy", "held == 8'h11"),  # latch
        Condition("noisy.v", 27, "noisy", "other"),  # second clock
        Condition("noisy.v", 6, "noisy", "mode != mode"),
    ]
    results = check_covers(files, None, conditions, config)
    assert [r.status for r in results] == [*["reachable_from_reset"] * 3, "unreachable"]
    assert "memory image not loaded" in results[0].detail
    assert results[0].witness.cycle == 2  # write, read, compare


@pytest.mark.formal
def test_bad_expression_does_not_spoil_the_batch(config):
    files = _files("shallow.v")
    conditions = [
        Condition("shallow.v", 1, "shallow", "count == ("),
        Condition("shallow.v", 1, "shallow", "count == 2"),
        Condition("shallow.v", 1, "nosuch", "count == 2"),
    ]
    broken, good, missing = check_covers(files, None, conditions, config)
    assert broken.status == "unknown" and "syntax error" in broken.detail
    assert good.status == "reachable_from_reset"
    assert missing.status == "unknown" and "no module" in missing.detail


@pytest.mark.formal
def test_undefined_module_output_is_not_concrete_evidence(config):
    text = """module t(input a, output b);
wire w;
vendor u(.i(a), .o(w));
assign b = w & a;
endmodule"""
    result = check_cover({"t.v": text}, None, Condition("t.v", 4, "t", "w & a"), config)
    assert result.status == "reachable_under_abstraction"
    assert "undefined modules vendor" in result.detail


@pytest.mark.formal
def test_combinational_loop_and_double_drivers_prove_nothing(config):
    loop = "module t(input a, output y);\nassign y = ~y;\nendmodule"
    result = check_cover({"t.v": loop}, None, Condition("t.v", 2, "t", "a & y"), config)
    assert result.status == "reachable_under_abstraction"
    assert "combinational loop" in result.detail
    chain = "module t(input a, output [3:0] v);\nassign v = {v[2:0], a} ^ 4'd3;\nendmodule"
    zero, all_but_one = check_covers(
        {"t.v": chain},
        None,
        [Condition("t.v", 2, "t", "v == 0"), Condition("t.v", 2, "t", "v == 14")],
        config,
    )
    # Bits feed the next bit only, so this is no loop: v is 1 or 14.
    assert (zero.status, all_but_one.status) == ("unreachable", "reachable_from_reset")
    double = (
        "module t(input a, input b, output y);\nassign y = a & b;\nassign y = a | b;\nendmodule"
    )
    condition = Condition("t.v", 2, "t", "y & (a ^ b)")
    result = check_cover({"t.v": double}, None, condition, config)
    assert result.status == "unknown" and "several drivers" in result.detail


@pytest.mark.formal
def test_intermediate_blocking_value_is_not_proved_unreachable(config):
    text = """module h(input [3:0] a, output reg y);
reg [3:0] t;
always @* begin
  t = a;
  y = 0;
  if (t == 3) y = 1;
  t = 0;
end
endmodule"""
    (alert,) = confirm_alerts({"h.v": text}, None, [("h.v", 6)], config)
    assert alert["status"] == "unknown" and "changes inside it" in alert["detail"]


@pytest.mark.formal
def test_timeout_is_unknown_or_abstract_and_leaves_no_files(config, tmp_path, monkeypatch):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(confirm.tempfile, "tempdir", str(scratch))
    files = _files("trojan_trigger.v", ".")
    slow = FormalConfig(elaborate_timeout=0.001, witness_dir=config.witness_dir)
    result = check_cover(files, None, TRIGGER, slow)
    assert result.status == "unknown" and "timed out" in result.detail
    short = FormalConfig(timeout=0.001, witness_dir=config.witness_dir)
    result = check_cover(files, None, TRIGGER, short)
    assert result.status == "reachable_under_abstraction" and "timed out" in result.detail
    assert list(scratch.iterdir()) == []


@pytest.mark.formal
def test_unreadable_design(config):
    broken = {"b.v": "module b(input x);\nassign = ;\nendmodule"}
    result = check_cover(broken, None, Condition("b.v", 2, "b", "x"), config)
    assert result.status == "unknown" and "front end failed" in result.detail
    (alert,) = confirm_alerts(broken, None, [("b.v", 2)], config)
    assert alert["status"] == "unknown" and "front end failed" in alert["detail"]


@pytest.mark.formal
def test_headers_in_files_are_used(config):
    files = {
        "rtl/m.v": """`include "defs.vh"
module m(input [7:0] a, output y);
assign y = a == `KEY;
endmodule""",
        "rtl/defs.vh": "`define KEY 8'h42\n",
    }
    (alert,) = confirm_alerts(files, None, [("rtl/m.v", 3)], config)
    assert alert["status"] == "reachable_from_reset"
    assert alert["witness"]["values"] == {"a": "8'h42"}


@pytest.mark.formal
def test_yowasp_fallback(config):
    if not _have("yowasp"):
        pytest.skip("yowasp-yosys and z3-solver are not installed")
    # An empty PATH hides native tools; discovery then takes the PyPI build.
    with pytest.MonkeyPatch.context() as patch:
        patch.delenv("ARGUS_OSS_CAD_SUITE", raising=False)
        patch.setattr(shutil, "which", _without_native(shutil.which))
        assert find_toolchain().kind == "yowasp"
        condition = Condition("shallow.v", 12, "shallow", "count == LIMIT && data == 8'h5A")
        result = check_cover(_files("shallow.v"), None, condition, config)
    assert result.status == "reachable_from_reset" and result.witness.cycle == 9


def _without_native(which):
    return lambda name, **kwargs: None if name == "yosys" else which(name, **kwargs)


@pytest.mark.formal
@pytest.mark.parametrize("solver", ["yices", "bitwuzla", "boolector", "z3"])
def test_solvers_agree(config, solver):
    if solver not in find_toolchain().solvers:
        pytest.skip(f"{solver} is not installed")
    files = _files("sequence.v")
    condition = Condition("sequence.v", 25, "sequencer", "hit")
    chosen = FormalConfig(solver=solver, witness_dir=config.witness_dir)
    result = check_cover(files, "sequence_top", condition, chosen)
    assert result.status == "reachable_from_reset" and result.witness.cycle == 3


@pytest.mark.formal
def test_symbiyosys_repeats_the_concrete_run(config, tmp_path):
    tools = find_toolchain()
    if tools.sby is None:
        pytest.skip("SymbiYosys is not installed")
    kept = FormalConfig(keep_dir=tmp_path / "keep", witness_dir=config.witness_dir)
    condition = Condition("shallow.v", 12, "shallow", "count == LIMIT && data == 8'h5A")
    assert check_cover(_files("shallow.v"), None, condition, kept).witness.cycle == 9
    (job,) = (tmp_path / "keep").rglob("job.sby")
    smtbmc = subprocess.list2cmdline(tools.smtbmc)
    yosys = subprocess.list2cmdline(tools.yosys)
    done = subprocess.run(
        [*tools.sby, "-f", "--yosys", yosys, "--smtbmc", smtbmc, job.name],
        cwd=job.parent, env=dict(tools.env), capture_output=True, text=True, timeout=120,
    )  # fmt: skip
    assert "DONE (PASS" in done.stdout, done.stdout + done.stderr
    # One reset cycle, then the hit in cycle 9: step 10.
    assert re.search(r"Reached cover statement (?:in step 10|at .* in step 10)", done.stdout)


@pytest.mark.formal
def test_witness_replays_in_icarus(config, tmp_path):
    """An independent simulator sees the condition hold in the reported cycle."""
    if shutil.which("iverilog") is None or shutil.which("vvp") is None:
        pytest.skip("Icarus Verilog is not installed")
    condition = Condition("sequence.v", 25, "sequencer", "state == FIRE")
    result = check_cover(_files("sequence.v"), "sequence_top", condition, config)
    trace = parse_vcd(Path(result.witness.vcd).read_text())
    steps = result.witness.cycle + 2  # one reset cycle before cycle 0
    drive = "\n".join(
        f"rst = 1'b{trace.value('argus_harness.dut.rst', 10 * n)};"
        f" key = 8'b{trace.value('argus_harness.dut.key', 10 * n)}; #1;"
        f' $display("%0d %b", {n}, dut.u_seq.state == 2\'d3); clk = 1; #1 clk = 0;'
        for n in range(steps)
    )
    bench = f"""module bench; reg clk = 0; reg rst; reg [7:0] key; wire leak;
sequence_top dut(.clk(clk), .rst(rst), .key(key), .leak(leak));
initial begin {drive} end endmodule"""
    (tmp_path / "bench.v").write_text(bench)
    design = FIXTURES / "formal" / "sequence.v"
    subprocess.run(
        ["iverilog", "-g2005", "-o", "sim", "bench.v", str(design)],
        cwd=tmp_path, check=True, timeout=60,
    )  # fmt: skip
    out = subprocess.run(
        ["vvp", "sim"], cwd=tmp_path, check=True, capture_output=True, text=True, timeout=60
    ).stdout.split("\n")
    assert out[steps - 1] == f"{steps - 1} 1"
    assert out[steps - 2] == f"{steps - 2} 0"


@pytest.mark.formal
def test_registered_triggers_are_checked_through_their_register(config):
    files = _files("registered.v")
    lines = [_line(files, "assign y"), _line(files, "assign z")]
    never, rare = confirm_alerts(files, None, lines, config)
    assert never["status"] == "unreachable" and "clock edge" in never["detail"]
    assert rare["status"] == "reachable_under_abstraction"


@pytest.mark.formal
def test_power_up_value_is_not_refuted(config):
    # True at power-up only; without a reset that state must not be ruled out.
    text = """module p(input c, output y);
reg r = 1;
always @(posedge c) r <= 0;
assign y = !r;
endmodule"""
    result = check_cover({"p.v": text}, None, Condition("p.v", 2, "p", "r"), config)
    assert result.status == "reachable_under_abstraction"
