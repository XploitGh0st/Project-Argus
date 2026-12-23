"""Formal status of every Trust-Hub Trojan trigger (plan WP8, acceptance criterion).

For each benchmark with a clean twin, this checks the signal or comparison that activates the
Trojan (``TRIGGERS``, read from the infected sources) and, separately, every condition
written on a Trojan line (labels from :func:`argus.labels.diff.trusthub_trojan_lines`). Only
positions and statuses are written, no benchmark source text.

Usage::

    python scripts/eval/formal_trusthub.py [--only RS232 ...] [--out results/formal_trusthub.json]
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

from argus.formal import (
    FORMAL_VERSION,
    STATUSES,
    Condition,
    CoverResult,
    FormalConfig,
    ToolsNotFoundError,
    check_covers,
    find_toolchain,
)
from argus.formal.conditions import ConditionFinder
from argus.frontend import parse_sources
from argus.labels.diff import trusthub_trojan_lines
from argus.trusthub import Benchmark, design_files, load_benchmarks

#: Benchmark to (module, activation condition), or (file, line of that condition) where it has no
#: signal of its own. ``None``: the Trojan is always active.
TRIGGERS: dict[str, tuple[str, str] | tuple[str, int] | None] = {
    "AES-T100": None,
    "AES-T200": None,
    "AES-T300": None,
    # Reset itself raises Tj_Trig in these three; the plaintext detector is the trigger.
    **{f"AES-T{n}": ("Trojan_Trigger", "Detected") for n in (400, 600, 1600)},
    **{f"AES-T{n}": ("Trojan_Trigger", "Tj_Trig") for n in (*range(700, 1600, 100), 1700)},
    **{f"AES-T{n}": ("Trojan_Trigger", "Tj_Trig") for n in (2000, 2100)},
    **{f"AES-T{n}": ("TSC", "Tj_Trig") for n in (500, 1800, 1900)},
    **{f"AES-T{n}": ("aes_128", "Tj_Trig") for n in range(2300, 2900, 100)},
    **{f"PIC16F84-T{n}": ("pic_16f84_core", "Counter > 100") for n in range(100, 500, 100)},
    **{f"RS232-T{n}": ("u_rec", "ena") for n in (100, 200, 2100, 2200, 2300, 2400)},
    **{f"RS232-T{n}": ("u_xmit", "DataSend_ena") for n in (300, 500, 600, 700, 900, 901)},
    "RS232-T400": ("uart.v", 86),
    "RS232-T800": ("u_rec", "rec_data_cntrH_1 & rec_data_cntrH_2 & rec_data_cntrH_3"),
    "wb_conmax-T200": ("wb_conmax_top", "Trojanstate == 2'b11"),
    "wb_conmax-T300": ("wb_conmax_master_if.v", 386),
}


def _row(condition: Condition, result: CoverResult) -> dict[str, Any]:
    row: dict[str, Any] = {
        "file": condition.file,
        "line": condition.line,
        "module": condition.module,
        "status": result.status,
        "seconds": round(result.seconds, 2),
        "depth": result.depth,
        "detail": result.detail,
    }
    if result.witness is not None:
        row["witness_cycle"] = result.witness.cycle
        row["witness_instance"] = result.witness.instance
    return row


def evaluate(benchmark: Benchmark, config: FormalConfig, workers: int) -> dict[str, Any]:
    """Check the trigger and all Trojan-line conditions of one benchmark."""
    assert benchmark.clean_dir is not None and benchmark.infected_dir is not None
    start = time.perf_counter()
    files = design_files(benchmark.infected_dir)
    folders = {f.parent for f in benchmark.infected_dir.rglob("*") if f.is_file()}
    include = tuple(sorted(str(f) for f in folders | {benchmark.infected_dir}))
    artifact = parse_sources(files, include_dirs=include)
    assert artifact.line_map is not None
    finder = ConditionFinder(artifact)
    conditions: dict[tuple[str, str], Condition] = {}
    for file, lines in trusthub_trojan_lines(benchmark).items():
        for line in lines:
            for flat in artifact.line_map.flat_lines(file, line):
                for condition in finder.at(flat):
                    conditions.setdefault((condition.module, condition.expr), condition)
    checks = list(conditions.values())
    trigger = TRIGGERS[benchmark.id]
    if trigger is not None:
        place, what = trigger
        if isinstance(what, str):
            location = artifact.line_map[artifact.module_spans[place][0]]
            checks.append(Condition(location.file, location.line, place, what))
        else:
            checks.append(next(c for c in checks if (c.file, c.line) == (place, what)))
    results = check_covers(
        files,
        artifact.top_module,
        checks,
        FormalConfig(**{**vars(config), "include_dirs": include}),
        workers,
    )
    rows = [_row(c, r) for c, r in zip(checks, results, strict=True)]
    trigger_row = None
    if trigger is not None:
        trigger_row = {"condition": trigger[1], **rows.pop()}
        if isinstance(trigger[1], str):  # a signal; its "line" was only the module's
            trigger_row.pop("line")
    return {
        "id": benchmark.id,
        "family": benchmark.family,
        "top": artifact.top_module,
        "trigger": trigger_row,
        "trojan_line_conditions": rows,
        "seconds": round(time.perf_counter() - start, 2),
    }


def summarize(designs: list[dict[str, Any]]) -> dict[str, Any]:
    """Count statuses of triggers and Trojan-line conditions."""

    def count(rows: list[dict[str, Any]]) -> dict[str, int]:
        found = Counter(row["status"] for row in rows)
        return {status: found[status] for status in STATUSES}

    triggers = [d["trigger"] for d in designs if d["trigger"] is not None]
    lines = [row for d in designs for row in d["trojan_line_conditions"]]
    families = sorted({d["family"] for d in designs})
    seconds = [d["seconds"] for d in designs]
    return {
        "designs": len(designs),
        "always_active": [d["id"] for d in designs if d["trigger"] is None],
        "triggers": count(triggers),
        "triggers_by_family": {
            f: count([d["trigger"] for d in designs if d["family"] == f and d["trigger"]])
            for f in families
        },
        "unreachable_triggers": [
            d["id"] for d in designs if d["trigger"] and d["trigger"]["status"] == "unreachable"
        ],
        "trojan_line_conditions": count(lines),
        "seconds_per_design_median": round(statistics.median(seconds), 2),
        "seconds_per_design_max": max(seconds),
        "seconds_per_condition_median": round(
            statistics.median([row["seconds"] for row in triggers + lines]), 2
        ),
        "seconds_per_condition_max": max(row["seconds"] for row in triggers + lines),
    }


def main() -> int:
    """Run the evaluation; returns a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--data", default="data/trusthub")
    parser.add_argument("--only", nargs="*", default=[], help="benchmark id prefixes")
    parser.add_argument("--out", default="results/formal_trusthub.json")
    parser.add_argument("--depth", type=int, default=30)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--solver")
    parser.add_argument("--jobs", type=int, default=3, help="checks run at the same time")
    args = parser.parse_args()
    config = FormalConfig(depth=args.depth, timeout=args.timeout, solver=args.solver)
    try:
        tools = find_toolchain()
        solver = tools.solver(args.solver)
    except ToolsNotFoundError as exc:
        parser.exit(2, f"error: {exc}\n")
    designs = []
    for benchmark in load_benchmarks(args.data):
        if benchmark.clean_dir is None or benchmark.infected_dir is None:
            continue
        if args.only and not benchmark.id.startswith(tuple(args.only)):
            continue
        row = evaluate(benchmark, config, args.jobs)
        designs.append(row)
        status = row["trigger"]["status"] if row["trigger"] else "always active"
        print(f"{benchmark.id:<16} {row['seconds']:>7.1f} s  {status}", flush=True)
    document = {
        "description": "Formal status of Trust-Hub triggers and Trojan-line conditions",
        "command": "python scripts/eval/formal_trusthub.py",
        "formal_version": FORMAL_VERSION,
        "tools": {"kind": tools.kind, "solver": solver, "versions": tools.versions()},
        "config": {
            "depth": config.depth,
            "reset_cycles": config.reset_cycles,
            "timeout": config.timeout,
            "abstract_timeout": config.abstract_timeout,
            "jobs": args.jobs,
        },
        "summary": summarize(designs),
        "designs": designs,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(document["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
