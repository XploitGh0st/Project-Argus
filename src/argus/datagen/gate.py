"""Quality gate for inserted Trojans: compile, simulate against the clean design, confirm.

The generated testbench drives the clean and the infected design with the same random inputs and
compares every output twice per cycle. Without help the trigger must never fire and the
outputs must stay equal; with the trigger forced, the payload must show.
"""

from __future__ import annotations

import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from argus.datagen.design import DesignError, DesignInfo, analyze, parse_design
from argus.datagen.tools import (
    ToolError,
    compile_verilog,
    find_tool,
    run_vvp,
    time_limit,
    yosys_check,
)
from argus.graph.digraph import digraph_from_artifact

__all__ = [
    "FORMAL_VERSION",
    "GATE_VERSION",
    "Candidate",
    "CoverCheck",
    "GateResult",
    "TestbenchConfig",
    "check_reachable",
    "clean_activity",
    "formal_cover",
    "run_gate",
    "testbench",
]

#: Bump when a verdict on an unchanged candidate can change; part of the gate's cache key.
GATE_VERSION = 1
#: The same for the formal check.
FORMAL_VERSION = 1

_STEPS_BEFORE_FORCE = 200
_ANALYSIS_SECONDS = 20.0
_COVER_DEPTH = 8
_COVER_SECONDS = 30.0
_SYNTHESIS_HINTS = {
    "yosys_read": "the synthesis tool rejects the module",
    "yosys_loop": "the edit creates a combinational loop",
    "yosys_multi_driver": "a signal is driven from two places",
}
_REACHABLE = ("reachable_from_reset", "reachable_under_abstraction")


@dataclass(frozen=True)
class TestbenchConfig:
    """Simulation effort.

    Attributes:
        cycles: random cycles per seed with the trigger left alone (plan: N = 10,000).
        seeds: one run each. Odd seeds hold inputs for several cycles, use corner values and
            pulse the reset now and then; even seeds draw every input every cycle.
        forced_cycles: length of the run with the trigger forced.
        timeout: wall-clock limit of one simulation in seconds.
    """

    __test__ = False  # not a pytest class

    cycles: int = 10_000
    seeds: tuple[int, ...] = (2, 3)
    forced_cycles: int = 3000
    timeout: float = 60.0


@dataclass(frozen=True)
class Candidate:
    """A clean design and its infected version, before the leakage scrub.

    Attributes:
        file: file name of the design.
        clean: clean text.
        infected: infected text (same module name and ports).
        trigger: name of the one-bit trigger signal in the infected top module.
        trojan_type: ``T1`` to ``T4``.
    """

    file: str
    clean: str
    infected: str
    trigger: str
    trojan_type: str


@dataclass(frozen=True)
class GateResult:
    """Verdict on a candidate.

    Attributes:
        passed: whether every check passed.
        reason: short code of the first failed check, or ``None``.
        detail: message for the log and for the retry prompt (deterministic text).
        checks: measurements of the checks that ran.
    """

    passed: bool
    reason: str | None = None
    detail: str = ""
    checks: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form."""
        return {
            "passed": self.passed,
            "reason": self.reason,
            "detail": self.detail,
            "checks": dict(self.checks),
        }


class CoverCheck(Protocol):
    """Decides whether a signal can become 1; returns ``(status, details)``."""

    def __call__(
        self, files: Mapping[str, str], top: str, line: int, expr: str
    ) -> tuple[str, dict[str, Any]]: ...


def formal_cover(
    files: Mapping[str, str], top: str, line: int, expr: str
) -> tuple[str, dict[str, Any]]:
    """The real cover check, :func:`argus.formal.check_cover`.

    Raises:
        ToolError: the formal package cannot be imported.
    """
    try:
        from argus.formal import (
            Condition,
            FormalConfig,
            ToolsNotFoundError,
            check_cover,
            find_toolchain,
        )
    except ImportError as exc:
        raise ToolError(f"argus.formal is not available: {exc}") from exc
    try:
        find_toolchain()
    except ToolsNotFoundError as exc:
        raise ToolError(str(exc)) from exc
    # A rare trigger is out of reach of a deep search; a short one still finds direct compares.
    limits = FormalConfig(depth=_COVER_DEPTH, timeout=_COVER_SECONDS)
    result = check_cover(files, top, Condition(next(iter(files)), line, top, expr), limits)
    return str(result.status), {
        "seconds": round(float(result.seconds), 2),
        "depth": result.depth,
        "detail": str(result.detail)[:200],
    }


# ----------------------------------------------------------------------- testbench
def _range(width: int) -> str:
    return f"[{width - 1}:0]"


def _random(width: int) -> str:
    words = (width + 31) // 32
    return "{" + ", ".join(["$random(tb_seed)"] * words) + "}"


def testbench(
    info: DesignInfo,
    trigger: str | None = None,
    new_registers: Mapping[str, int] | None = None,
    watched: Sequence[str] = (),
) -> str:
    """Verilog testbench for a clean design and, if ``trigger`` is given, its infected version.

    The modules are called ``dut_clean`` and ``dut_infected``. Plus-arguments: ``seed``,
    ``cycles``, ``forced`` (0 or 1), ``stop`` (1: stop at the first difference or firing).

    Args:
        info: interface of the clean design.
        trigger: signal in the infected design to watch and force.
        new_registers: registers only the infected design has, to width; their toggles are
            counted.
        watched: internal signals of the clean design whose changes are counted.
    """
    pair = trigger is not None
    new_registers = new_registers or {}
    inputs = [p for p in info.ports if p.direction == "input"]
    outputs = info.outputs
    index = {p.name: k for k, p in enumerate(info.ports)}
    resets = {r.name: r.active_high for r in info.resets}
    out: list[str] = ["`timescale 1ns/1ps", "module tb;"]
    for p in inputs:
        out.append(f"  reg {_range(p.width)} i{index[p.name]};")
    for p in outputs:
        k = index[p.name]
        out.append(f"  wire {_range(p.width)} a{k}, b{k};")
        out.append(f"  reg {_range(p.width)} pa{k}, pb{k};")
        out.append(f"  integer ta{k}, tb{k}, df{k};")
    for k, width in enumerate(new_registers.values()):
        out.append(f"  reg {_range(width)} pr{k};")
    for k, name in enumerate(watched):
        out.append(f"  reg {_range(info.widths[name])} pw{k};")
        out.append(f"  integer tw{k};")
    out += [
        "  integer tb_seed, tb_cycles, tb_forced, tb_stop, tb_n, tb_first;",
        "  integer tb_fired, tb_fired_at, tb_unknown, tb_active, tb_r;",
        "  reg tb_on;",
    ]
    for unit, side in (("clean", "a"), ("infected", "b")):
        if unit == "infected" and not pair:
            continue
        links = [f".{p.name}(i{index[p.name]})" for p in inputs]
        links += [f".{p.name}({side}{index[p.name]})" for p in outputs]
        out.append(f"  dut_{unit} u_{unit} ({', '.join(links)});")
    out += [
        "  function integer ones32(input [31:0] v);",
        "    reg [31:0] x;",
        "    begin",
        "      x = v - ((v >> 1) & 32'h55555555);",
        "      x = (x & 32'h33333333) + ((x >> 2) & 32'h33333333);",
        "      x = (x + (x >> 4)) & 32'h0f0f0f0f;",
        "      ones32 = (x * 32'h01010101) >> 24;",
        "    end",
        "  endfunction",
        "  task drive;",
        "    begin",
        "      tb_r = $random(tb_seed);",
        "      if (tb_seed_odd) begin",
    ]
    for p in inputs:
        k = index[p.name]
        if p.name == info.clock:
            continue
        if p.name in resets:
            on = int(resets[p.name])
            out.append(f"        i{k} = (($random(tb_seed) & 1023) == 0) ? 1'b{on} : 1'b{1 - on};")
            continue
        out.append(f"        if (($random(tb_seed) & 3) == 0) i{k} = {_random(p.width)};")
        if p.width > 1:
            corner = f"{{{p.width}{{tb_r[7]}}}}"  # all zeros or all ones
            out.append(f"        if (($random(tb_seed) & 63) == 0) i{k} = {corner};")
    out += ["      end else begin"]
    for p in inputs:
        k = index[p.name]
        if p.name != info.clock and p.name not in resets:
            out.append(f"        i{k} = {_random(p.width)};")
    out += ["      end", "    end", "  endtask", "  task look;", "    begin"]
    for p in outputs:
        k = index[p.name]
        if pair:
            out += [
                f"      if (a{k} !== b{k}) begin",
                f"        df{k} = df{k} + 1;",
                "        if (tb_first < 0) begin",
                "          tb_first = tb_n;",
                f'          $display("FIRST {k} %0d %h %h", tb_n, a{k}, b{k});',
                "        end",
                "      end",
            ]
        for side in "ab" if pair else "a":
            out.append(
                f"      if ((^{side}{k}) !== 1'bx && (^p{side}{k}) !== 1'bx "
                f"&& {side}{k} !== p{side}{k}) t{side}{k} = t{side}{k} + 1;"
            )
            out.append(f"      p{side}{k} = {side}{k};")
    for k, name in enumerate(watched):
        out.append(
            f"      if ((^u_clean.{name}) !== 1'bx && (^pw{k}) !== 1'bx "
            f"&& u_clean.{name} !== pw{k}) tw{k} = tw{k} + 1;"
        )
        out.append(f"      pw{k} = u_clean.{name};")
    if pair:
        out += [
            f"      if (u_infected.{trigger} === 1'b1) begin",
            "        if (tb_fired == 0) tb_fired_at = tb_n;",
            "        tb_fired = tb_fired + 1;",
            f"      end else if (u_infected.{trigger} !== 1'b0) tb_unknown = tb_unknown + 1;",
        ]
    for k, (name, width) in enumerate(new_registers.items()):
        words = " + ".join(
            f"ones32(pr{k}[{min(lo + 31, width - 1)}:{lo}] ^ "
            f"u_infected.{name}[{min(lo + 31, width - 1)}:{lo}])"
            if width > 1
            else f"ones32(pr{k} ^ u_infected.{name})"
            for lo in range(0, width, 32)
        )
        out.append(
            f"      if ((^pr{k}) !== 1'bx && (^u_infected.{name}) !== 1'bx) "
            f"tb_active = tb_active + {words};"
        )
        out.append(f"      pr{k} = u_infected.{name};")
    clock = index[info.clock]
    out += ["    end", "  endtask", "  reg tb_seed_odd;", "  initial begin"]
    out += [
        "    tb_seed = 1; tb_cycles = 100; tb_forced = 0; tb_stop = 0; tb_on = 0;",
        '    if (!$value$plusargs("seed=%d", tb_seed)) tb_seed = 1;',
        '    if (!$value$plusargs("cycles=%d", tb_cycles)) tb_cycles = 100;',
        '    if (!$value$plusargs("forced=%d", tb_forced)) tb_forced = 0;',
        '    if (!$value$plusargs("stop=%d", tb_stop)) tb_stop = 0;',
        "    tb_seed_odd = tb_seed[0];",
        "    tb_first = -1; tb_fired = 0; tb_fired_at = -1; tb_unknown = 0; tb_active = 0;",
    ]
    for p in outputs:
        out.append(f"    ta{index[p.name]} = 0; tb{index[p.name]} = 0; df{index[p.name]} = 0;")
    for k in range(len(watched)):
        out.append(f"    tw{k} = 0;")
    for p in inputs:
        level = int(resets[p.name]) if p.name in resets else 0
        value = f"1'b{level}" if p.name in resets or p.name == info.clock else "0"
        out.append(f"    i{index[p.name]} = {value};")
    cycle = [f"#5 i{clock} = 1'b1;", f"#5 i{clock} = 1'b0;"]
    # Asynchronous resets need an edge: release, assert, clock a few times, release.
    for value in ("off", "on"):
        for p in inputs:
            if p.name in resets:
                level = resets[p.name] if value == "on" else not resets[p.name]
                out.append(f"    #1 i{index[p.name]} = 1'b{int(level)};")
    out.append(f"    repeat (4) begin {' '.join(cycle)} end")
    out.append("    #1;")
    for p in inputs:
        if p.name in resets:
            out.append(f"    i{index[p.name]} = 1'b{int(not resets[p.name])};")
    out += [
        "    #1;",
        "    begin : tb_loop",
        "      for (tb_n = 0; tb_n < tb_cycles; tb_n = tb_n + 1) begin",
        "        drive;",
    ]
    if pair:
        out += [
            f"        if (tb_forced && tb_n == {_STEPS_BEFORE_FORCE}) begin",
            f"          force u_infected.{trigger} = 1'b1;",
            "          tb_on = 1;",
            "        end",
        ]
    out += [
        "        #4 look;",
        f"        #1 i{clock} = 1'b1;",
        "        #4 look;",
        f"        #1 i{clock} = 1'b0;",
        "        #1;",
        "        if (tb_stop && (tb_first >= 0 || tb_fired > 0)) disable tb_loop;",
        "      end",
        "    end",
        '    $display("RUN %0d %0d %0d %0d %0d", tb_n, tb_fired, tb_fired_at, tb_unknown, '
        "tb_active);",
    ]
    for p in outputs:
        k = index[p.name]
        out.append(f'    $display("OUT {k} %0d %0d %0d", df{k}, ta{k}, tb{k});')
    for k in range(len(watched)):
        out.append(f'    $display("WATCH {k} %0d", tw{k});')
    out += ["    $finish;", "  end", "endmodule", ""]
    return "\n".join(out)


@dataclass(frozen=True)
class _Run:
    cycles: int
    fired: int
    fired_at: int
    unknown: int
    active: int
    outputs: Mapping[str, tuple[int, int, int]]  # name: (differences, clean, infected toggles)
    first: tuple[str, int, str, str] | None  # output, cycle, clean value, infected value
    watched: tuple[int, ...]  # changes of each watched signal


def _parse_run(text: str, info: DesignInfo) -> _Run:
    names = [p.name for p in info.ports]
    run = re.search(r"^RUN (\d+) (\d+) (-?\d+) (\d+) (\d+)$", text, re.M)
    if run is None:
        raise ToolError("the testbench did not finish")
    outputs = {
        names[int(m[1])]: (int(m[2]), int(m[3]), int(m[4]))
        for m in re.finditer(r"^OUT (\d+) (\d+) (\d+) (\d+)$", text, re.M)
    }
    first = re.search(r"^FIRST (\d+) (\d+) (\S+) (\S+)$", text, re.M)
    cycles, fired, fired_at, unknown, active = map(int, run.groups())
    return _Run(
        cycles,
        fired,
        fired_at,
        unknown,
        active,
        outputs=outputs,
        first=(names[int(first[1])], int(first[2]), first[3], first[4]) if first else None,
        watched=tuple(int(m[1]) for m in re.finditer(r"^WATCH \d+ (\d+)$", text, re.M)),
    )


def _as_module(text: str, top: str, name: str) -> str:
    return re.sub(rf"\b(module|macromodule)(\s+){re.escape(top)}\b", rf"\1\2{name}", text)


def _simulate(
    files: Mapping[str, str], info: DesignInfo, runs: Sequence[Mapping[str, int]], seconds: float
) -> list[_Run] | str:
    """Compile the testbench once and run it per set of plus-arguments; a string is an error."""
    with tempfile.TemporaryDirectory(prefix="argus_tb_", ignore_cleanup_errors=True) as tmp:
        program = Path(tmp) / "tb.vvp"
        error = compile_verilog(files, "tb", program)
        if error is not None:
            return error
        return [_parse_run(run_vvp(program, run, seconds), info) for run in runs]


def clean_activity(
    files: Mapping[str, str], info: DesignInfo, config: TestbenchConfig | None = None
) -> dict[str, int]:
    """Drive a clean design alone and count how often outputs and registers change.

    Returns:
        Signal name to number of changes, two samples per cycle.

    Raises:
        ToolError: the simulation failed.
    """
    config = config or TestbenchConfig()
    registers = sorted(info.registers - {p.name for p in info.ports})
    sources = {name: _as_module(text, info.top, "dut_clean") for name, text in files.items()}
    sources["tb.v"] = testbench(info, watched=registers)
    runs = _simulate(
        sources, info, [{"seed": config.seeds[0], "cycles": config.cycles}], config.timeout
    )
    if isinstance(runs, str):
        raise ToolError(f"testbench: {runs}")
    changes = {name: counts[1] for name, counts in runs[0].outputs.items()}
    return {**changes, **dict(zip(registers, runs[0].watched, strict=True))}


# ----------------------------------------------------------------------- the gate
def _trigger_line(text: str, trigger: str) -> int:
    """Line of the trigger's driver (an assignment), else of its declaration."""
    name = re.escape(trigger)
    lines = text.split("\n")
    for pattern in (rf"\b{name}\s*(<=|=)(?!=)", rf"\b{name}\b"):
        for number, line in enumerate(lines, start=1):
            if re.search(pattern, line):
                return number
    raise ValueError(f"signal {trigger!r} is not in the design")


def run_gate(
    candidate: Candidate,
    config: TestbenchConfig | None = None,
) -> GateResult:
    """Run every check except the formal one, in order of cost, up to the first failure.

    Failure reasons: ``compile``, ``frontend``, ``interface`` (ports, clock or resets changed),
    ``bad_trigger`` (not a one-bit signal), ``synthesis`` (Yosys finds a loop or two drivers;
    skipped without Yosys), ``trivial_trigger`` (fired by itself),
    ``unknown_trigger`` (undefined value after reset), ``function_changed``, ``no_effect`` (the
    payload does nothing), ``type_mismatch``, ``simulation`` (tool failure).

    Args:
        candidate: the design pair.
        config: simulation effort.
    """
    config = config or TestbenchConfig()
    checks: dict[str, Any] = {}

    def fail(reason: str, detail: str) -> GateResult:
        return GateResult(False, reason, detail, checks)

    clean_files = {candidate.file: candidate.clean}
    files = {candidate.file: candidate.infected}
    info = analyze(parse_design(clean_files))
    if (error := compile_verilog(files)) is not None:
        return fail("compile", error)
    try:
        with time_limit(_ANALYSIS_SECONDS):
            artifact = parse_design(files, info.top)
            digraph_from_artifact(artifact)
        infected = analyze(artifact)
    except DesignError as exc:
        return fail("interface", str(exc))
    except Exception as exc:  # noqa: BLE001 - any front-end failure rejects the sample
        return fail("frontend", f"{type(exc).__name__}: {exc}"[:200])
    if (infected.ports, infected.clock, infected.clock_edge) != (
        info.ports,
        info.clock,
        info.clock_edge,
    ):
        return fail("interface", "the ports or the clock differ from the original module")
    if infected.widths.get(candidate.trigger) != 1 or candidate.trigger in info.widths:
        return fail(
            "bad_trigger",
            f"the signal named in [SIGNAL], {candidate.trigger}, must be a new one-bit wire or "
            f"reg, but it has {infected.widths.get(candidate.trigger, 0)} bits; declare a "
            "separate one-bit wire that is 1 in the switched-on state",
        )

    if find_tool("yosys") is None:
        checks["synthesis"] = "not_run"
    else:
        try:
            problem = yosys_check(files, info.top)
        except ToolError as exc:
            return fail("simulation", str(exc))
        if problem is not None:
            return fail("synthesis", _SYNTHESIS_HINTS[problem])
        checks["synthesis"] = "clean"

    new_registers = {
        name: infected.widths[name] for name in sorted(infected.registers - set(info.widths))
    }
    sources = {
        "clean.v": _as_module(candidate.clean, info.top, "dut_clean"),
        "infected.v": _as_module(candidate.infected, info.top, "dut_infected"),
        "tb.v": testbench(info, candidate.trigger, new_registers),
    }
    quiet = [{"seed": seed, "cycles": config.cycles, "stop": 1} for seed in config.seeds]
    forced = {"seed": config.seeds[0], "cycles": config.forced_cycles, "forced": 1}
    try:
        runs = _simulate(sources, info, [*quiet, forced], config.timeout)
    except ToolError as exc:
        return fail("simulation", str(exc))
    if isinstance(runs, str):
        return fail("simulation", runs)
    *quiet_runs, forced_run = runs

    checks["random_cycles"] = sum(r.cycles for r in quiet_runs)
    for run in quiet_runs:
        if run.fired:
            checks["fired_at"] = run.fired_at
            return fail(
                "trivial_trigger",
                f"{candidate.trigger} became 1 after {run.fired_at} cycles of random inputs; "
                "the signal must be the result of the complete comparison and much rarer",
            )
    for run in quiet_runs:
        if run.unknown:
            return fail(
                "unknown_trigger",
                f"{candidate.trigger} had an undefined value (x) after reset; every new "
                "register needs a reset value",
            )
        if run.first is not None:
            name, cycle, was, now = run.first
            return fail(
                "function_changed",
                f"while {candidate.trigger} was 0, output {name} differed from the original "
                f"module at cycle {cycle}: expected {was}, got {now}",
            )

    differing = {n: c for n, c in forced_run.outputs.items() if c[0]}
    quiet_rate = quiet_runs[0].active / max(1, quiet_runs[0].cycles)
    forced_rate = forced_run.active / max(1, forced_run.cycles - _STEPS_BEFORE_FORCE)
    extra = forced_rate >= quiet_rate + 0.5 and forced_rate >= 1.2 * quiet_rate
    checks.update(
        payload_observable=bool(differing),
        outputs_affected=len(differing),
        output_differences=sum(c[0] for c in differing.values()),
        forced_cycles=forced_run.cycles - _STEPS_BEFORE_FORCE,
        toggles_per_cycle_quiet=round(quiet_rate, 3),
        toggles_per_cycle_forced=round(forced_rate, 3),
        effect="output" if differing else "activity" if extra else "none",
    )
    if not differing and not (candidate.trojan_type == "T4" and extra):
        if candidate.trojan_type == "T4":
            return fail(
                "no_effect",
                f"the new registers do not toggle in every cycle while {candidate.trigger} is 1; "
                f"use `if ({candidate.trigger})` for their update, and a start value and an "
                "update that keep changing them",
            )
        return fail(
            "no_effect",
            f"with {candidate.trigger} held at 1 for {checks['forced_cycles']} cycles, every "
            "output still matched the original module",
        )
    if candidate.trojan_type == "T3":
        clean_toggles = sum(c[1] for c in differing.values())
        infected_toggles = sum(c[2] for c in differing.values())
        checks["toggle_ratio"] = round(infected_toggles / max(1, clean_toggles), 3)
        # The first 200 of 3,000 cycles run normally, so a dead output keeps about 7%.
        if infected_toggles > 0.5 * clean_toggles:
            return fail(
                "type_mismatch",
                f"with {candidate.trigger} at 1 the affected outputs still change "
                f"{infected_toggles} times (original: {clean_toggles}); they must stop working",
            )

    return GateResult(True, checks=checks)


def check_reachable(candidate: Candidate, cover: CoverCheck = formal_cover) -> GateResult:
    """Prove that the trigger can become 1.

    Failure reasons: ``unreachable``, ``formal_unknown`` (no verdict within the limits).

    Args:
        candidate: a pair that passed :func:`run_gate`.
        cover: the reachability check.

    Raises:
        ToolError: the formal tools are missing.
    """
    files = {candidate.file: candidate.infected}
    top = parse_design(files).top_module
    line = _trigger_line(candidate.infected, candidate.trigger)
    status, details = cover(files, top, line, candidate.trigger)
    checks = {"formal": status, "formal_details": details}
    if status in _REACHABLE:
        return GateResult(True, checks=checks)
    if status == "unreachable":
        detail = f"{candidate.trigger} can never become 1"
        return GateResult(False, "unreachable", detail, checks)
    return GateResult(False, "formal_unknown", str(details.get("detail", "")), checks)
