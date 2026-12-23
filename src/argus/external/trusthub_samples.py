"""Trust-Hub benchmarks as samples (part of split S4).

Every Verilog benchmark with a clean and an infected version gives one infected sample. Many
benchmarks share one clean design; each distinct clean design gives one clean sample, and its id
is the ``base`` of all benchmarks derived from it.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from argus.dataset import TROJAN_TYPES, Sample
from argus.external.common import code_digest
from argus.frontend.source import HEADER_SUFFIXES
from argus.labels.diff import trusthub_trojan_lines
from argus.trusthub import Benchmark, design_files, load_benchmarks

__all__ = ["load_trojan_types", "sample_files", "trusthub_samples"]


def load_trojan_types(data_dir: str | Path = "data/trusthub") -> dict[str, dict[str, object]]:
    """Read ``trojan_types.json``: benchmark id to its type and the basis for it.

    Raises:
        ValueError: an entry has an unknown type or no basis.
    """
    path = Path(data_dir) / "trojan_types.json"
    table: dict[str, dict[str, object]] = json.loads(path.read_text(encoding="utf-8"))["benchmarks"]
    for bench_id, entry in table.items():
        types = [entry.get("type"), *_list(entry.get("also"))]
        if any(t is not None and t not in TROJAN_TYPES for t in types) or not entry.get("basis"):
            raise ValueError(f"{path}: {bench_id}: needs a known type (or null) and a basis")
    return table


def _list(value: object) -> list[object]:
    return list(value) if isinstance(value, list) else []


def sample_files(folder: Path) -> dict[str, str]:
    """Design files of a benchmark folder, then the header files next to them."""
    headers = {
        f.relative_to(folder).as_posix(): f.read_text(encoding="utf-8", errors="replace")
        for f in sorted(folder.rglob("*"))
        if f.is_file() and f.suffix.lower() in HEADER_SUFFIXES
    }
    return {**design_files(folder), **headers}


def _natural(bench: Benchmark) -> list[str | int]:
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", bench.id)]


def trusthub_samples(data_dir: str | Path = "data/trusthub") -> list[Sample]:
    """Clean and infected samples of all Verilog benchmarks that have both versions.

    Args:
        data_dir: folder with ``manifest.json``, ``trojan_types.json`` and the download in
            ``raw/``.

    Returns:
        The distinct clean designs, then the infected ones, in benchmark order.

    Raises:
        FileNotFoundError: the benchmarks are not in ``raw/``.
    """
    data_dir = Path(data_dir)
    if not (data_dir / "raw").is_dir():
        raise FileNotFoundError(f"{data_dir / 'raw'}: no Trust-Hub files; see docs/datasets.md")
    types = load_trojan_types(data_dir)
    clean: dict[tuple[str, str], Sample] = {}
    shared: dict[str, list[str]] = {}
    infected: list[Sample] = []
    for bench in sorted(load_benchmarks(data_dir), key=_natural):
        if bench.clean_dir is None or bench.infected_dir is None:
            continue
        files = sample_files(bench.clean_dir)
        key = (bench.family, code_digest(files))
        if key not in clean:
            base = f"{bench.family}-clean-{1 + sum(f == bench.family for f, _ in clean)}"
            clean[key] = Sample(base, "trusthub", base, bench.family, files)
        base = clean[key].id
        shared.setdefault(base, []).append(bench.id)
        entry = types.get(bench.id, {})
        kind = entry.get("type")
        infected.append(
            Sample(
                id=bench.id,
                dataset="trusthub",
                base=base,
                family=bench.family,
                files=sample_files(bench.infected_dir),
                is_trojan=True,
                trojan_lines=trusthub_trojan_lines(bench, _overrides(data_dir)),
                trojan_type=kind if isinstance(kind, str) else None,
                generator="trusthub",
                meta={"also": _list(entry.get("also"))},
            )
        )
    cleans = [
        Sample(s.id, s.dataset, s.base, s.family, s.files, meta={"benchmarks": shared[s.id]})
        for s in clean.values()
    ]
    return [*cleans, *infected]


def _overrides(data_dir: Path) -> Path | None:
    path = data_dir / "label_overrides.json"
    return path if path.is_file() else None
