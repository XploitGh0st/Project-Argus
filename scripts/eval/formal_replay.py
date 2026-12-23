"""Replay the Trust-Hub trigger witnesses in Icarus Verilog, an independent simulator.

Every trigger that :mod:`argus.formal` reports as ``reachable_from_reset`` is simulated with
the inputs of its witness, once as is (registers start at ``x``) and once with all registers
starting at 0, the power-up state the formal model assumes. A witness is confirmed if the
condition is false up to the reported cycle and true in it.

Usage::

    python scripts/eval/formal_replay.py [--only RS232 ...] [--out results/formal_replay.json]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from pyverilog.vparser import ast as vast

from argus.formal import FORMAL_VERSION, Condition, FormalConfig, check_cover
from argus.formal.conditions import ConditionFinder
from argus.formal.vcd import VcdTrace, parse_vcd
from argus.frontend import parse_sources
from argus.frontend.artifact import ASTArtifact
from argus.trusthub import Benchmark, design_files, load_benchmarks

DUT = "argus_harness.dut."


def _triggers() -> dict[str, Any]:
    path = Path(__file__).with_name("formal_trusthub.py")
    spec = importlib.util.spec_from_file_location("formal_trusthub", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return dict(module.TRIGGERS)


def _declared(module: Any) -> list[Any]:
    ports = [d for p in module.portlist.ports for d in p.children()] if module.portlist else []
    return ports + [d for i in module.items if isinstance(i, vast.Decl) for d in i.list]


def _zero_registers(artifact: ASTArtifact) -> str:
    """The design with ``initial r = 0;`` for every register that is not a memory."""
    lines = artifact.text.split("\n")
    for module in artifact.ast.description.definitions:
        if not isinstance(module, vast.ModuleDef):
            continue
        names = {
            d.name for d in _declared(module) if isinstance(d, vast.Reg) and d.dimensions is None
        }
        last = artifact.module_spans[module.name][1] - 1
        start = " ".join(f"initial {name} = 0;" for name in sorted(names))
        lines[last] = lines[last].replace("endmodule", f"{start} endmodule")
    return "\n".join(lines)


def _bench(
    artifact: ASTArtifact, trace: VcdTrace, steps: int, condition: str, clock: str | None
) -> str:
    """Testbench that applies one witness step after the other and prints the condition."""
    top = next(d for d in artifact.ast.description.definitions if d.name == artifact.top_module)
    names = sorted({d.name for d in _declared(top) if isinstance(d, vast.Input)})
    names = [n for n in names if DUT + n in trace.widths]
    body = [f"{clock} = 0;"] if clock else []
    for step in range(steps):
        body += [
            f"{n} = {trace.widths[DUT + n]}'b{trace.value(DUT + n, 10 * step)};"
            for n in names
            if n != clock
        ]
        body.append(f"#1 $display(\"%0d %b\", {step}, ({condition}) ? 1'b1 : 1'b0);")
        if clock:  # one step is one clock cycle, so the trace shows no edges
            body.append(f"{clock} = 1; #1 {clock} = 0; #1;")
    ports = ", ".join(f".{n}({n})" for n in names)
    return "\n".join(
        [
            "module argus_bench;",
            *(f"reg [{trace.widths[DUT + n] - 1}:0] {n};" for n in names),
            f"{artifact.top_module} dut({ports});",
            "initial begin",
            *body,
            "end",
            "endmodule",
        ]
    )


def _simulate(design: str, bench: str) -> str:
    """Condition value per step (``0``, ``1`` or ``x``) from Icarus Verilog."""
    with tempfile.TemporaryDirectory(prefix="argus_replay_") as folder:
        (Path(folder) / "design.v").write_text(design, encoding="utf-8")
        (Path(folder) / "bench.v").write_text(bench, encoding="utf-8")
        build = ["iverilog", "-g2005", "-s", "argus_bench", "-o", "sim", "bench.v", "design.v"]
        subprocess.run(build, cwd=folder, check=True, timeout=120, capture_output=True)
        run = subprocess.run(
            ["vvp", "sim"], cwd=folder, check=True, timeout=120, capture_output=True, text=True
        )
    return "".join(re.findall(r"^\d+ ([01xz])$", run.stdout, re.MULTILINE))


def replay(benchmark: Benchmark, trigger: tuple[str, Any]) -> dict[str, Any] | None:
    """Replay one benchmark's trigger witness; ``None`` if the trigger has no witness."""
    assert benchmark.infected_dir is not None
    files = design_files(benchmark.infected_dir)
    folders = {f.parent for f in benchmark.infected_dir.rglob("*") if f.is_file()}
    include = tuple(sorted(str(f) for f in folders))
    artifact = parse_sources(files, include_dirs=include)
    place, what = trigger
    if isinstance(what, str):
        condition = Condition(next(iter(files)), 1, place, what)
    else:
        assert artifact.line_map is not None
        condition = ConditionFinder(artifact).at(artifact.line_map.flat_lines(place, what)[0])[0]
    result = check_cover(files, artifact.top_module, condition, FormalConfig(include_dirs=include))
    if result.witness is None:
        return None
    trace = parse_vcd(Path(result.witness.vcd).read_text(encoding="utf-8"))
    fire = trace.first_time("argus_harness.argus_fire", "1")
    assert fire is not None
    path = f"dut.{result.witness.instance}." if result.witness.instance else "dut."
    names = "|".join(map(re.escape, result.witness.values))
    expr = re.sub(rf"(?<![\w'$.])({names})(?![\w$])", rf"{path}\1", condition.expr)
    # Without clk2fflogic a step is a whole cycle and the clock does not toggle in the trace.
    steps = fire // 10 + 1
    single = steps == result.witness.cycle + 2
    clock = "clk" if single and DUT + "clk" in trace.widths else None
    bench = _bench(artifact, trace, steps, expr, clock)
    expected = "0" * result.witness.cycle + "1"
    outcome: dict[str, Any] = {"id": benchmark.id, "cycle": result.witness.cycle}
    for key, design in (("as_is", artifact.text), ("zero_start", _zero_registers(artifact))):
        values = _simulate(design, bench)
        # One value per cycle after reset: the first step of each cycle.
        seen = values[1:] if single else values[2::2]
        outcome[key] = seen == expected
        outcome[f"{key}_final"] = values[-1:]
    return outcome


def main() -> int:
    """Run the replay; returns a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--data", default="data/trusthub")
    parser.add_argument("--only", nargs="*", default=[], help="benchmark id prefixes")
    parser.add_argument("--out", default="results/formal_replay.json")
    args = parser.parse_args()
    if shutil.which("iverilog") is None:
        parser.exit(2, "error: Icarus Verilog (iverilog) is not on PATH\n")
    triggers = _triggers()
    rows = []
    for benchmark in load_benchmarks(args.data):
        trigger = triggers.get(benchmark.id)
        if trigger is None or (args.only and not benchmark.id.startswith(tuple(args.only))):
            continue
        row = replay(benchmark, trigger)
        if row is not None:
            rows.append(row)
            print(json.dumps(row), flush=True)
    summary = {
        "witnesses": len(rows),
        "confirmed_as_is": sum(r["as_is"] for r in rows),
        "confirmed_zero_start": sum(r["zero_start"] for r in rows),
        "only_from_zero_start": [r["id"] for r in rows if r["zero_start"] and not r["as_is"]],
        "not_confirmed": [r["id"] for r in rows if not (r["zero_start"] or r["as_is"])],
    }
    document = {
        "description": "Icarus Verilog replay of the Trust-Hub trigger witnesses",
        "command": "python scripts/eval/formal_replay.py",
        "formal_version": FORMAL_VERSION,
        "summary": summary,
        "designs": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
