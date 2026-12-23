"""Trust-Hub benchmarks: the manifest, the design files and cached v2 graphs."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from argus.cache import atomic_write_text, cache_key, cache_root
from argus.frontend.parser import parse_sources
from argus.graph.digraph import Digraph, GraphConfig, digraph_from_artifact, line_coverage
from argus.graph.digraph import load_digraph as _load

__all__ = [
    "GRAPH_VERSION",
    "Benchmark",
    "audit",
    "build_cached",
    "design_files",
    "load_benchmarks",
]

#: Bump when the v2 graph of an unchanged design changes; part of the cache key.
GRAPH_VERSION = 7

_TESTBENCH = re.compile(r"(^test|^tb|_tb$|_test$)", re.IGNORECASE)
VARIANTS = ("clean", "infected")


@dataclass(frozen=True)
class Benchmark:
    """One manifest entry with absolute design folders (``None`` if there is none)."""

    id: str
    family: str
    status: str
    clean_dir: Path | None
    infected_dir: Path | None

    def folder(self, variant: str) -> Path | None:
        """The folder of ``"clean"`` or ``"infected"``."""
        return self.clean_dir if variant == "clean" else self.infected_dir


def load_benchmarks(data_dir: str | Path = "data/trusthub") -> list[Benchmark]:
    """Verilog benchmarks of ``<data_dir>/manifest.json`` (files below ``<data_dir>/raw``)."""
    data_dir = Path(data_dir)
    raw = data_dir / "raw"
    entries = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    return [
        Benchmark(
            id=e["id"],
            family=e["family"],
            status=e["status"],
            clean_dir=raw / e["clean_dir"] if e["clean_dir"] else None,
            infected_dir=raw / e["infected_dir"] if e["infected_dir"] else None,
        )
        for e in entries
        if e["language"] == "Verilog"
    ]


def design_files(folder: Path) -> dict[str, str]:
    """Verilog files of a design folder, without testbenches; names relative to the folder."""
    return {
        f.relative_to(folder).as_posix(): f.read_text(encoding="utf-8", errors="replace")
        for f in sorted(folder.rglob("*.v"))
        if not _TESTBENCH.search(f.stem)
    }


def build_cached(folder: Path, config: GraphConfig | None = None) -> tuple[Digraph, float | None]:
    """Graph v2 of a design folder, from the cache if its files have not changed.

    Returns:
        The graph and the build time in seconds (``None`` if it came from the cache).
    """
    config = config or GraphConfig()
    files = design_files(folder)
    headers = {
        f.relative_to(folder).as_posix(): f.read_text(encoding="utf-8", errors="replace")
        for f in sorted(folder.rglob("*"))
        if f.is_file() and f.suffix.lower() in (".vh", ".h", ".svh", ".inc")
    }
    key = cache_key({**files, **headers}, {"graph": GRAPH_VERSION, **vars(config)})
    path = cache_root() / "graphs" / f"{key}.json"
    if path.is_file():
        return _load(path), None
    start = time.perf_counter()
    artifact = parse_sources(files, include_dirs=[folder, *_subdirs(folder)])
    graph = digraph_from_artifact(artifact, config)
    seconds = time.perf_counter() - start
    atomic_write_text(path, json.dumps(graph.to_dict(), separators=(",", ":")))
    return graph, seconds


def _subdirs(folder: Path) -> list[Path]:
    return sorted({f.parent for f in folder.rglob("*") if f.is_file()})


def _audit_one(job: tuple[str, str, str, Path]) -> dict[str, Any]:
    bench_id, family, variant, folder = job
    row: dict[str, Any] = {"id": bench_id, "family": family, "variant": variant}
    try:
        graph, seconds = build_cached(folder)
    except Exception as exc:  # noqa: BLE001 - the audit records every failure
        return {**row, "ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
    coverage = line_coverage(graph)
    logic = [coverage.get(t, {"nodes": 0, "with_line": 0}) for t in ("operator", "branch", "lut")]
    return {
        **row,
        "ok": True,
        "nodes": len(graph.nodes),
        "edges": len(graph.edges),
        "seconds": None if seconds is None else round(seconds, 2),
        "logic_nodes": sum(c["nodes"] for c in logic),
        "logic_nodes_with_line": sum(c["with_line"] for c in logic),
        "coverage": coverage,
    }


def audit(benchmarks: Iterable[Benchmark], jobs: int = 4) -> dict[str, Any]:
    """Build graph v2 for every benchmark variant and measure line coverage.

    Args:
        benchmarks: see :func:`load_benchmarks`.
        jobs: worker processes (an AES build needs about 1 GB of memory).

    Returns:
        ``{"summary": ..., "designs": [...]}``; ``designs`` has one row per variant.
    """
    work = [
        (b.id, b.family, variant, folder)
        for b in benchmarks
        for variant in VARIANTS
        if (folder := b.folder(variant)) is not None
    ]
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            rows = list(pool.map(_audit_one, work))
    else:
        rows = [_audit_one(w) for w in work]
    built = [r for r in rows if r["ok"]]
    shares = [r["logic_nodes_with_line"] / r["logic_nodes"] for r in built if r["logic_nodes"]]
    total = sum(r["logic_nodes"] for r in built)
    return {
        "summary": {
            "designs": len(rows),
            "built": len(built),
            "failed": [f"{r['id']}/{r['variant']}: {r['error']}" for r in rows if not r["ok"]],
            "logic_nodes": total,
            "logic_nodes_with_line_share": (
                sum(r["logic_nodes_with_line"] for r in built) / total if total else None
            ),
            "min_design_share": min(shares, default=None),
        },
        "designs": rows,
    }
