"""Time the Phase 1 graph pipeline with and without the line-provenance patches (WP1).

Each measurement runs in a fresh process, alternating the two settings, so both see the same
machine state. Writes ``results/wp1/provenance_overhead.json``.
"""

from __future__ import annotations

import json
import platform
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DESIGNS = ["RS232-T100", "PIC16F84-T100", "wb_conmax-T200", "AES-T100"]
REPEATS = 3

CHILD = """
import sys, time
import argus._pyverilog.provenance as prov
if sys.argv[1] == "off":
    prov._APPLIED = True
from argus.scan import build_digraph, load_target_files
from argus.trusthub import load_benchmarks
bench = next(b for b in load_benchmarks() if b.id == sys.argv[2])
files = load_target_files(bench.infected_dir.resolve())
start = time.perf_counter()
build_digraph(files)
print(time.perf_counter() - start)
"""


def measure(setting: str, design: str) -> float:
    """Seconds of one Phase 1 graph build in a fresh process."""
    run = subprocess.run(
        [sys.executable, "-c", CHILD, setting, design],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )  # fmt: skip
    return float(run.stdout.split()[-1])


def main() -> None:
    """Measure, print and store the overhead per design."""
    rows = []
    for design in DESIGNS:
        times: dict[str, list[float]] = {"off": [], "on": []}
        for _ in range(REPEATS):
            for setting, values in times.items():
                values.append(measure(setting, design))
        off, on = statistics.median(times["off"]), statistics.median(times["on"])
        rows.append({"design": design, "seconds_without": times["off"], "seconds_with": times["on"],
                     "median_overhead": on / off - 1})  # fmt: skip
        print(f"{design:15s} {off:7.2f} s -> {on:7.2f} s  ({on / off - 1:+.1%})", flush=True)
    total_off = sum(statistics.median(r["seconds_without"]) for r in rows)
    total_on = sum(statistics.median(r["seconds_with"]) for r in rows)
    print(f"total overhead {total_on / total_off - 1:+.1%}")
    out = ROOT / "results" / "wp1" / "provenance_overhead.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "machine": platform.platform(),
        "python": platform.python_version(),
        "repeats": REPEATS,
        "total_overhead": total_on / total_off - 1,
        "designs": rows,
    }
    out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
