"""Decide whether a condition can hold, and confirm scan alerts with it.

Per condition, in this order:

1. **Cut-point run.** Every register, latch and memory output in the condition's cone becomes
   a free value and one SAT query decides the remaining combinational logic. No solution
   proves the condition ``unreachable`` from any state.
   A condition that survives is also checked at power-up and one clock edge after an
   arbitrary state, which refutes tests of a register that can never load the value.
2. **Concrete run.** Bounded model checking (``yosys-smtbmc`` in cover mode, the engine that
   SymbiYosys uses) from reset. A hit gives a VCD witness.
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import time
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from posixpath import normpath
from typing import Any

from argus.cache import cache_key, cache_root
from argus.formal.conditions import ConditionFinder, missing_modules
from argus.formal.design import (
    WIDE_SELECT,
    Cone,
    Hit,
    Instrumented,
    abstract_script,
    analyze_cone,
    elaborate_script,
    harness,
    implicit_names,
    instrument,
    may_float,
    parse_hits,
    read_script,
    reduce_script,
    release_floating,
    smt_script,
    step_script,
    undefined_left,
)
from argus.formal.tools import RunResult, Toolchain, ToolsNotFoundError, find_toolchain, run_tool
from argus.formal.types import STATUSES, Condition, CoverResult, FormalConfig, Witness
from argus.formal.vcd import parse_vcd, to_literal
from argus.frontend.artifact import ASTArtifact
from argus.frontend.normalize import blank_comments
from argus.frontend.parser import parse_sources
from argus.frontend.source import SourceUnit, load_sources

__all__ = ["check_cover", "check_covers", "confirm_alerts"]

# The query over a clock edge rarely decides anything after a few seconds.
_STEP_SECONDS = 10.0
_INCLUDE = re.compile(r'^\s*`include\s+["<]([^">]+)[">]', re.MULTILINE)
_STEP = re.compile(r"Checking cover reachability in step (\d+)")


@dataclass(frozen=True)
class _Design:
    """A parsed design and the comment-free source its macros are defined in."""

    artifact: ASTArtifact
    unit: SourceUnit
    finder: ConditionFinder
    doubt: str = ""  # why the text may not be the whole design


@dataclass(frozen=True)
class _Elaborated:
    """A design in ``full.il`` with the wires of its conditions."""

    prepared: Instrumented
    hits: list[Hit]
    names: list[tuple[int, str]]  # see implicit_names


@dataclass(frozen=True)
class _Abstract:
    """Outcome of the cut-point run.

    ``hit`` is ``None`` if it was not decided; if it is false, ``detail`` says why the proof
    does not count, if it does not. ``obstacle`` says why the cone has no
    cycle-accurate model, so that the concrete run is not possible.
    """

    hit: bool | None
    detail: str
    obstacle: str = ""


def _load(files: Mapping[str, str], top: str | None, config: FormalConfig) -> _Design:
    """Parse the design; headers among ``files`` are only read through ``include``."""
    unit = load_sources(files, config.include_dirs)
    artifact = parse_sources(unit, top)
    doubt = unit.warnings[0] if unit.warnings else _ambiguous_include(files)
    return _Design(artifact, unit, ConditionFinder(artifact), doubt)


def _ambiguous_include(files: Mapping[str, str]) -> str:
    """Name an ``include`` that fits several different files equally well, or ``""``.

    The front end looks beside the including file, then for the path as written, then takes
    the first file of that name.
    """
    texts = {PurePosixPath(Path(name).as_posix()): text for name, text in files.items()}
    for path, text in texts.items():
        for target in _INCLUDE.findall(blank_comments(text)):
            direct = {normpath(path.parent / target), normpath(target)}
            if any(normpath(p) in direct for p in texts):
                continue
            name = PurePosixPath(target).name
            if len({t for p, t in texts.items() if p.name == name}) > 1:
                return f'{path}: `include "{target}" fits several files'
    return ""


def _yosys(tools: Toolchain, folder: Path, name: str, script: str, timeout: float) -> RunResult:
    (folder / f"{name}.ys").write_text(script, encoding="utf-8", newline="\n")
    return run_tool([*tools.yosys, "-s", f"{name}.ys"], folder, tools.env, timeout, f"{name}.log")


def _failure(stage: str, run: RunResult) -> str:
    if run.timed_out:
        return f"{stage} timed out after {run.seconds:.0f} s"
    return f"{stage} failed: {run.error()}"


# ------------------------------------------------------------------------------ the runs
def _elaborate(
    design: _Design,
    conditions: Sequence[Condition],
    tools: Toolchain,
    config: FormalConfig,
    folder: Path,
) -> _Elaborated | str:
    """Write ``full.il`` with all condition wires; returns an error text on failure."""
    folder.mkdir(parents=True)
    prepared = instrument(design.artifact, conditions, design.unit.text)
    for name, text in (("design.v", prepared.text), ("select.v", WIDE_SELECT)):
        (folder / name).write_text(text, encoding="utf-8", newline="\n")
    top, missing = design.artifact.top_module, missing_modules(design.artifact)
    start = time.perf_counter()
    if may_float(prepared.text):
        script = read_script(top, missing) + "write_rtlil raw.il\n"
        run = _yosys(tools, folder, "read", script, config.elaborate_timeout)
        if not run.ok:
            return _failure("elaboration", run)
        log = run.output
        raw = (folder / "raw.il").read_text(encoding="utf-8")
        (folder / "raw.il").write_text(release_floating(raw), encoding="utf-8", newline="\n")
        script = "read_rtlil raw.il\n" + reduce_script(prepared.unloaded)
        left = max(1.0, config.elaborate_timeout - (time.perf_counter() - start))
        run = _yosys(tools, folder, "elaborate", script, left)
    else:
        script = elaborate_script(top, missing, prepared.unloaded)
        run = _yosys(tools, folder, "elaborate", script, config.elaborate_timeout)
        log = run.output
    if not run.ok:
        return _failure("elaboration", run)
    hits = parse_hits((folder / "hits.txt").read_text(encoding="utf-8"))
    return _Elaborated(prepared, hits, implicit_names(log))


def _run_abstract(
    hits: Sequence[Hit],
    signals: Sequence[str],
    tools: Toolchain,
    config: FormalConfig,
    folder: Path,
) -> _Abstract:
    script = abstract_script(hits, len(signals), config.abstract_timeout)
    # Yosys enforces the limit on the SAT query; the process limit also covers the rest.
    run = _yosys(tools, folder, "abstract", script, config.abstract_timeout + 10)
    if not run.ok:
        return _Abstract(None, _failure("cut-point run", run))

    def log(name: str) -> str:
        return (folder / name).read_text(encoding="utf-8", errors="replace")

    if "conflicting drivers" in log("cut_check.txt"):
        # The solver would require the drivers to agree, which can make a proof wrong.
        return _Abstract(None, "a net in the cone has several drivers", "several drivers")
    obstacle = ""
    if "conflicting drivers" in log("cone_check.txt"):
        obstacle = "a register in the cone has several drivers"
    elif re.search(r"^Found [1-9]\d* SCCs\.", log("loops.txt"), re.MULTILINE):
        obstacle = "the cone has a combinational loop"
    if "no model found: SUCCESS" in run.output:
        # A proof that rests on an undefined value is none.
        return _Abstract(False, undefined_left(log("cut.il")))
    if "model found: FAIL" not in run.output:
        return _Abstract(None, "cut-point run timed out in the SAT solver")
    values = re.findall(r"argus_sig_\d+_(\d+)\s.*\s([01x]+)\s*$", run.output, re.MULTILINE)
    if len(hits) != 1:
        return _Abstract(True, "", obstacle)
    shown = ", ".join(f"{signals[int(k)]}={to_literal(bits)}" for k, bits in values)
    return _Abstract(True, f"holds for {shown}" if shown else "", obstacle)


def _sby_job(cone: Cone, steps: int, solver: str) -> str:
    """The concrete run as a SymbiYosys job, to repeat it by hand from ``keep_dir``."""
    lines = ["[options]", "mode cover", f"depth {steps}"]
    lines += [] if cone.single_clock else ["multiclock on"]
    lines += ["", "[engines]", f"smtbmc {solver}", "", "[script]", smt_script(cone, sby=True)]
    return "\n".join([*lines, "[files]", "cone.il", "harness.v", ""])


def _describe(cone: Cone) -> str:
    """What the concrete run assumed."""
    if cone.resets:
        parts = ["reset " + ", ".join(f"{name}={value}" for name, value in cone.resets.items())]
    elif cone.state_bits:
        parts = ["no reset found, started from initial values"]
    else:
        parts = ["no state in the cone"]
    if cone.unset_bits:
        parts.append(f"{cone.unset_bits} register bits without reset or initial value set to 0")
    if cone.free_values:
        parts.append("undefined values set to 0")
    if not cone.single_clock and cone.state_bits:
        parts.append("several clocks or latches")
    return "; ".join(parts)


def _run_concrete(
    cone: Cone,
    hits: Sequence[Hit],
    signals: Sequence[str],
    tools: Toolchain,
    config: FormalConfig,
    folder: Path,
    witness_path: Path,
) -> tuple[Witness | None, int, str]:
    """Returns the witness, the number of explored cycles after reset, and a problem text."""
    factor = 1 if cone.single_clock else 2
    skipped = config.reset_cycles * factor
    steps = skipped + config.depth * factor
    solver = tools.solver(config.solver)
    (folder / "harness.v").write_text(
        harness(cone, len(hits), config.reset_cycles), encoding="utf-8", newline="\n"
    )
    (folder / "job.sby").write_text(_sby_job(cone, steps, solver), encoding="utf-8", newline="\n")
    start = time.perf_counter()
    build = _yosys(tools, folder, "model", smt_script(cone), config.timeout)
    if "Found logic loop" in build.output:
        return None, 0, "no concrete run: feedback through a transparent latch"
    if not build.ok:
        return None, 0, _failure("model generation", build)
    left = max(1.0, config.timeout - (time.perf_counter() - start))
    command = [
        *tools.smtbmc, "-s", solver, "-c", "-t", str(steps), "--unroll", "-m", "argus_harness",
        "--dump-vcd", "trace%.vcd", "job.smt2",
    ]  # fmt: skip
    run = run_tool(command, folder, tools.env, left, "cover.log")
    reached = "Reached cover statement" in run.output
    seen = [int(step) for step in _STEP.findall(run.output)]
    # The last step mentioned was started, not finished, if the run was cut short.
    done = steps if "Unreached cover" in run.output else (seen[-1] if seen else 0)
    cycles = max(0, done - skipped) // factor
    trace = folder / "trace0.vcd"
    if reached and run.ok and trace.is_file():
        witness = _read_witness(trace, hits, signals, skipped, factor)
        witness_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(trace, witness_path)
        return replace(witness, vcd=str(witness_path)), witness.cycle + 1, ""
    if done == steps:
        return None, cycles, ""
    if reached and run.timed_out:
        return None, cycles, f"hit in cycle {cycles}, but writing its trace timed out"
    if not run.timed_out and ("OSError" in run.output or "BrokenPipe" in run.output):
        return None, cycles, f"{solver} stopped early in the concrete run (out of memory?)"
    return None, cycles, _failure("concrete run", run)


def _read_witness(
    trace: Path, hits: Sequence[Hit], signals: Sequence[str], skipped: int, factor: int
) -> Witness:
    vcd = parse_vcd(trace.read_text(encoding="utf-8", errors="replace"))
    fire = vcd.first_time("argus_harness.argus_fire", "1")
    if fire is None:
        raise ValueError("the trace does not contain the hit")
    step = int(vcd.value("smt_step", fire) or "0", 2)
    index = hits[0].condition
    cycle = (step - skipped) // factor
    for hit in hits:
        prefix = f"argus_harness.dut.{hit.prefix}"
        if f"{prefix}argus_cond_{index}" not in vcd.widths:
            continue
        if vcd.value(f"{prefix}argus_cond_{index}", fire) == "1":
            values = {
                name: to_literal(bits)
                for k, name in enumerate(signals)
                if f"{prefix}argus_sig_{index}_{k}" in vcd.widths
                and (bits := vcd.value(f"{prefix}argus_sig_{index}_{k}", fire)) is not None
            }
            return Witness("", cycle, values, hit.instance)
    return Witness("", cycle)  # the trace is valid, only the instance has an unknown name


# -------------------------------------------------------------------------------- checks
def _never_after_an_edge(folder: Path, cone: Cone) -> bool:
    """Whether the runs of :func:`step_script` refuted the condition.

    A design with start values is also in a known state before the first edge. Without them
    the registers hold nothing in particular there, and that state is not considered.
    """
    needed = ["step.txt", *(["power_up.txt"] if cone.preset_bits else [])]
    return all(
        "no model found: SUCCESS" in (folder / name).read_text(encoding="utf-8", errors="replace")
        for name in needed
    )


def _uses(expr: str, name: str) -> bool:
    return re.search(rf"(?<![\w$.]){re.escape(name)}(?![\w$])", re.sub(r"\s", "", expr)) is not None


def _solve(
    design: _Design,
    condition: Condition,
    index: int,
    elaborated: _Elaborated,
    tools: Toolchain,
    config: FormalConfig,
    folder: Path,
    witness_path: Path,
) -> CoverResult:
    """Run both checks for one elaborated condition."""
    start = time.perf_counter()

    def result(
        status: str, detail: str, depth: int = 0, witness: Witness | None = None
    ) -> CoverResult:
        notes = "; ".join(text for text in (detail, *prepared.notes) if text)
        return CoverResult(status, time.perf_counter() - start, depth, witness, notes)

    def refuted(detail: str, doubt: str) -> CoverResult:
        """``unreachable``, unless something about the design or the proof is uncertain."""
        doubt = doubt or design.doubt
        if doubt:
            return result("unknown", f"never true in the model, but {doubt}")
        hazard = design.finder.hazard(condition)
        if not hazard:
            return result("unreachable", detail)
        names = ", ".join(sorted(hazard))
        return result(
            "unknown", f"never true at the end of the block, but {names} changes inside it"
        )

    prepared = elaborated.prepared
    last = design.artifact.module_spans[condition.module][1]
    made_up = [
        name
        for line, name in elaborated.names
        if line == last and _uses(prepared.expressions[index], name)
    ]
    if made_up:  # Yosys invents a one-bit net, whatever the name stands for
        return result("unknown", f"{made_up[0]} is not a signal of module {condition.module!r}")
    paths = [name for _, name in elaborated.names if "." in name]
    doubt = f"the design uses the hierarchical name {paths[0]}" if paths else ""
    hits = [h for h in elaborated.hits if h.condition == index]
    signals = prepared.signals[index]
    if not hits:
        return result("unknown", f"module {condition.module!r} is not instantiated below the top")
    folder.mkdir()
    abstract = _run_abstract(hits, signals, tools, config, folder)
    if abstract.hit is False:
        return refuted(
            "no value of the registers and inputs satisfies it", abstract.detail or doubt
        )
    fallback = "reachable_under_abstraction" if abstract.hit else "unknown"
    if not (folder / "cone.json").is_file():
        return result(fallback, abstract.detail)
    cone = analyze_cone(json.loads((folder / "cone.json").read_text(encoding="utf-8")))
    if abstract.hit and cone.single_clock and cone.state_bits and not abstract.obstacle:
        limit = min(_STEP_SECONDS, config.abstract_timeout)
        step = _yosys(tools, folder, "step", step_script(limit), 2 * limit + 10)
        if step.ok and _never_after_an_edge(folder, cone):
            return refuted(
                "no clock edge leads to it from any register state",
                undefined_left((folder / "step.il").read_text(encoding="utf-8")) or doubt,
            )
    if not config.concrete:
        return result(fallback, abstract.detail)
    missing = missing_modules(design.artifact) if cone.free_values else []
    obstacle = f"undefined modules {', '.join(missing)}" if missing else abstract.obstacle
    if obstacle:
        text = f"no concrete run: {obstacle}"
        return result(fallback, "; ".join(t for t in (abstract.detail, text) if t))
    witness, cycles, problem = _run_concrete(
        cone, hits, signals, tools, config, folder, witness_path
    )
    if witness is not None:
        return result("reachable_from_reset", _describe(cone), cycles, witness)
    reason = problem or f"not reached within {cycles} cycles from reset"
    parts = (abstract.detail, reason, _describe(cone))
    return result(fallback, "; ".join(t for t in parts if t), cycles)


def _witness_path(design: _Design, condition: Condition, config: FormalConfig) -> Path:
    folder = Path(config.witness_dir) if config.witness_dir else cache_root() / "formal"
    key = cache_key(
        {"design": design.artifact.text},
        {
            "top": design.artifact.top_module,
            "module": condition.module,
            "expr": condition.expr,
            "depth": config.depth,
            "reset": config.reset_cycles,
        },
    )
    return (folder / f"{key[:32]}.vcd").absolute()


def _check(
    design: _Design,
    conditions: Sequence[Condition],
    tools: Toolchain,
    config: FormalConfig,
    workdir: Path,
    max_workers: int,
) -> list[CoverResult]:
    """Check conditions on one parsed design, elaborating it once if possible."""
    start = time.perf_counter()
    results: dict[int, CoverResult] = {}
    known = []
    for i, condition in enumerate(conditions):
        if condition.module in design.artifact.module_spans:
            known.append(i)
        else:
            results[i] = CoverResult("unknown", 0.0, detail=f"no module {condition.module!r}")
    if not known:
        return [results[i] for i in range(len(conditions))]

    shared = _elaborate(design, [conditions[i] for i in known], tools, config, workdir / "all")
    spent = (time.perf_counter() - start) / len(known)

    def solve(position: int) -> CoverResult:
        condition = conditions[known[position]]
        began = time.perf_counter()
        elaborated, index, folder = shared, position, workdir / "all"
        if isinstance(shared, str) and len(known) > 1:  # one bad expression spoils the batch
            index, folder = 0, workdir / f"one{position}"
            elaborated = _elaborate(design, [condition], tools, config, folder)
        if isinstance(elaborated, str):
            return CoverResult("unknown", spent + time.perf_counter() - began, detail=elaborated)
        path = _witness_path(design, condition, config)
        try:
            found = _solve(
                design, condition, index, elaborated, tools, config, folder / f"c{index}", path
            )
        except (OSError, ValueError, KeyError, ToolsNotFoundError) as exc:
            found = CoverResult("unknown", 0.0, detail=f"{type(exc).__name__}: {exc}")
        return replace(found, seconds=round(spent + time.perf_counter() - began, 3))

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        for i, found in zip(known, pool.map(solve, range(len(known))), strict=True):
            results[i] = found
    return [results[i] for i in range(len(conditions))]


class _Workdir:
    """Temporary folder, or a fresh sub-folder of ``keep_dir`` that is left in place."""

    def __init__(self, config: FormalConfig) -> None:
        self._keep = Path(config.keep_dir) if config.keep_dir else None
        self.path = Path()

    def __enter__(self) -> Path:
        if self._keep is not None:
            self._keep.mkdir(parents=True, exist_ok=True)
        self.path = Path(tempfile.mkdtemp(prefix="argus_formal_", dir=self._keep)).absolute()
        return self.path

    def __exit__(self, *_: object) -> None:
        if self._keep is None:
            shutil.rmtree(self.path, ignore_errors=True)


def _parse_problem(exc: Exception) -> str:
    return f"front end failed: {type(exc).__name__}: {str(exc).strip()[:200]}"


def check_covers(
    files: Mapping[str, str],
    top: str | None,
    conditions: Sequence[Condition],
    config: FormalConfig | None = None,
    max_workers: int = 1,
) -> list[CoverResult]:
    """Check several conditions of one design; see :func:`check_cover`.

    The design is parsed and elaborated once, so this is much cheaper than separate calls.
    """
    config = config or FormalConfig()
    if not conditions:
        return []
    try:
        tools = find_toolchain(config.oss_cad_suite)
        tools.solver(config.solver)
    except ToolsNotFoundError as exc:
        return [CoverResult("unknown", 0.0, detail=str(exc)) for _ in conditions]
    with _Workdir(config) as workdir:
        start = time.perf_counter()
        try:
            design = _load(files, top, config)
        except Exception as exc:  # noqa: BLE001 - pyverilog raises many types
            seconds = time.perf_counter() - start
            return [CoverResult("unknown", seconds, detail=_parse_problem(exc))] * len(conditions)
        return _check(design, conditions, tools, config, workdir, max_workers)


def check_cover(
    files: Mapping[str, str],
    top: str | None,
    condition: Condition,
    config: FormalConfig | None = None,
) -> CoverResult:
    """Decide whether a condition can become true.

    Args:
        files: file name to Verilog text, in elaboration order. Header files (``.vh``,
            ``.h``, ``.svh``, ``.inc``) are only read through ``include``.
        top: top module, or ``None`` to detect it.
        condition: what to reach. If its module is instantiated several times, a hit in any
            instance counts.
        config: limits and tool settings.

    Returns:
        The status (see :data:`argus.formal.STATUSES`) with its evidence. Tool errors,
        timeouts and designs that cannot be read give ``unknown`` with the reason in
        ``detail``; nothing is raised for them.
    """
    return check_covers(files, top, [condition], config)[0]


# -------------------------------------------------------------------------------- alerts
@dataclass
class _Alert:
    """An alert line, its conditions and what a proof about it would leave open."""

    file: str
    line: int
    # Checked at once, and only if all of those are refuted.
    first: list[Condition] = field(default_factory=list)
    second: list[Condition] = field(default_factory=list)
    unchecked: int = 0
    unguarded: bool = False


def _plan(design: _Design, file: str, line: int, limit: int) -> _Alert:
    """Find the conditions of a line and split them into two rounds of at most ``limit``."""
    assert design.artifact.line_map is not None  # parse_sources always sets it
    alert = _Alert(file, line)
    tests: dict[_Key, Condition] = {}
    others: dict[_Key, Condition] = {}
    for number in design.artifact.line_map.flat_lines(Path(file).as_posix(), line):
        found = design.finder.line(number)
        for condition in found.tests:
            tests.setdefault(_key(design, condition), condition)
        for condition in found.others:
            others.setdefault(_key(design, condition), condition)
        alert.unguarded |= found.unguarded
    alert.first = list(tests.values())[:limit]
    rest = [*tests.values()][limit:] + [c for key, c in others.items() if key not in tests]
    alert.second = rest[:limit]
    alert.unchecked = len(rest) - len(alert.second)
    return alert


_Key = tuple[str, str, frozenset[str]]


def _key(design: _Design, condition: Condition) -> _Key:
    """Conditions with the same key have the same result, wherever they are written."""
    return condition.module, condition.expr, frozenset(design.finder.hazard(condition))


def confirm_alerts(
    files: Mapping[str, str],
    top: str | None,
    locations: Iterable[tuple[str, int]],
    config: FormalConfig | None = None,
    max_workers: int = 2,
) -> list[dict[str, Any]]:
    """Check the conditions behind scan alerts.

    An alert line is mapped to the conditions tested on it or, for a payload line, to the
    innermost conditions that guard it. If all of them are refuted, the conditions of other
    code on the line, such as the other branch of a one-line ``if`` or ``?:``, are checked
    too. Each distinct condition is checked once.

    Args:
        files: see :func:`check_cover`.
        top: top module, or ``None`` to detect it.
        locations: ``(file, line)`` of each alert.
        config: limits and tool settings.
        max_workers: checks that run at the same time.

    Returns:
        One dict per alert, in order: ``file``, ``line``, ``status`` (the strongest status
        among its conditions), ``seconds``, ``detail``, ``witness`` and ``conditions`` (each
        with ``module``, ``expr`` and its own result). An alert without a condition is
        ``unknown``. ``unreachable`` means that every condition was proved unreachable and
        that no code of the line runs without one; if that is not certain, for example
        because of ``config.max_conditions``, the status is ``unknown``.
    """
    config = config or FormalConfig()
    places = [(str(file), int(line)) for file, line in locations]
    if not places:
        return []

    def without_conditions(detail: str) -> list[dict[str, Any]]:
        return [_alert(file, line, [], detail) for file, line in places]

    try:
        tools = find_toolchain(config.oss_cad_suite)
        tools.solver(config.solver)
    except ToolsNotFoundError as exc:
        return without_conditions(str(exc))
    results: dict[_Key, CoverResult] = {}
    with _Workdir(config) as workdir:
        try:
            design = _load(files, top, config)
        except Exception as exc:  # noqa: BLE001 - pyverilog raises many types
            return without_conditions(_parse_problem(exc))
        alerts = [_plan(design, file, line, config.max_conditions) for file, line in places]

        def refuted(alert: _Alert) -> bool:
            return bool(alert.first) and all(
                results[_key(design, c)].status == "unreachable" for c in alert.first
            )

        for name in ("first", "second"):
            if name == "second":
                for alert in alerts:
                    if not refuted(alert):
                        alert.second = []
            wanted = {_key(design, c): c for alert in alerts for c in getattr(alert, name)}
            wanted = {key: c for key, c in wanted.items() if key not in results}
            found = _check(
                design, list(wanted.values()), tools, config, workdir / name, max_workers
            )
            results.update(zip(wanted, found, strict=True))
        return [
            _alert(
                alert.file,
                alert.line,
                [(c, results[_key(design, c)]) for c in (*alert.first, *alert.second)],
                "",
                _open_question(alert),
            )
            for alert in alerts
        ]


def _open_question(alert: _Alert) -> str:
    """Why the line may still be active if all checked conditions were refuted."""
    if alert.unguarded:
        return "the line also holds code that no known condition guards"
    if alert.unchecked:
        return f"{alert.unchecked} further conditions of the line were not checked"
    return ""


def _alert(
    file: str,
    line: int,
    checks: list[tuple[Condition, CoverResult]],
    problem: str,
    question: str = "",
) -> dict[str, Any]:
    """Aggregate the checks of one alert; the strongest status wins.

    ``question`` turns ``unreachable`` into ``unknown``.
    """
    best = min(checks, key=lambda pair: STATUSES.index(pair[1].status), default=None)
    chosen = best[1] if best is not None else None
    status = chosen.status if chosen else "unknown"
    detail = chosen.detail if chosen else problem or "no condition tests or guards this line"
    if status == "unreachable" and question:
        status, detail = "unknown", f"no checked condition can hold, but {question}"
    return {
        "file": file,
        "line": line,
        "status": status,
        "seconds": round(sum(result.seconds for _, result in checks), 3),
        "detail": detail,
        "witness": chosen.to_dict()["witness"] if chosen else None,
        "conditions": [
            {"module": c.module, "expr": c.expr, **result.to_dict()} for c, result in checks
        ],
    }
