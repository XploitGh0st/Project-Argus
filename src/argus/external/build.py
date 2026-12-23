"""Write the external sets as ``samples.jsonl`` and check that Argus can analyze them."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from argus.cache import cache_key, cached_json
from argus.dataset import Sample, code_lines, write_samples
from argus.external.canonical import canonical_samples
from argus.external.clean_ip import clean_ip_samples
from argus.external.common import load_manifest
from argus.external.ghost import ghost_samples
from argus.external.trusthub_samples import trusthub_samples
from argus.graph.digraph import build_graph

__all__ = ["DATASETS", "build_dataset", "check_sample"]

DATASETS: dict[str, Callable[[Path], list[Sample]]] = {
    "trusthub": trusthub_samples,
    "ghost": ghost_samples,
    "clean_ip": clean_ip_samples,
}

#: Bump when the check of an unchanged sample can change.
_CHECK_VERSION = 1


def check_sample(sample: Sample) -> dict[str, Any]:
    """Build the graph of a sample; cached by content.

    Returns:
        ``{"ok": True, "top": ..., "nodes": ...}`` or ``{"ok": False, "error": ...}``.
    """

    def compute() -> dict[str, Any]:
        try:
            graph = build_graph(sample.files, sample.top)
        except Exception as exc:  # noqa: BLE001 - the report lists every failure
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
        return {"ok": True, "top": graph.top_module, "nodes": len(graph.nodes)}

    key = cache_key(sample.files, {"top": sample.top, "check": _CHECK_VERSION})
    result: dict[str, Any] = cached_json("external_check", key, compute)
    return result


def _check_all(samples: Sequence[Sample], jobs: int) -> list[dict[str, Any]]:
    if jobs <= 1:
        return [check_sample(s) for s in samples]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(check_sample, samples))


def _excluded(name: str, data_dir: Path) -> dict[str, str]:
    """Designs of the source that are not in the set, with the reason."""
    if name == "trusthub":
        from argus.trusthub import load_benchmarks

        return {
            b.id: "no clean version"
            for b in load_benchmarks(data_dir)
            if b.clean_dir is None or b.infected_dir is None
        }
    return {str(e["id"]): str(e["reason"]) for e in load_manifest(data_dir).get("excluded", [])}


def _summary(samples: Sequence[Sample], checks: Sequence[dict[str, Any]]) -> dict[str, Any]:
    infected = [s for s in samples if s.is_trojan]
    return {
        "samples": len(samples),
        "clean": len(samples) - len(infected),
        "infected": len(infected),
        "bases": len({s.base for s in samples}),
        "families": dict(sorted(Counter(s.family for s in samples).items())),
        "generators": dict(sorted(Counter(str(s.generator) for s in infected).items())),
        "trojan_types": dict(sorted(Counter(str(s.trojan_type) for s in infected).items())),
        "code_lines": sum(len(code_lines(s.files)) for s in samples),
        "trojan_lines": sum(len(v) for s in infected for v in s.trojan_lines.values()),
        "without_trojan_lines": [s.id for s in infected if not s.trojan_lines],
        "graphs_built": sum(c["ok"] for c in checks),
        "graph_failures": {
            s.id: c["error"] for s, c in zip(samples, checks, strict=True) if not c["ok"]
        },
    }


def build_dataset(name: str, data_dir: Path, jobs: int = 3) -> dict[str, Any]:
    """Write ``samples.jsonl`` and ``samples_canonical.jsonl`` of one set and check them.

    Args:
        name: a key of :data:`DATASETS`.
        data_dir: the dataset folder.
        jobs: worker processes; an AES graph needs about 1 GB of memory.

    Returns:
        Counts and failures of the original and the canonical form.

    Raises:
        FileNotFoundError: the source files are not there.
    """
    samples = DATASETS[name](data_dir)
    canonical, failed = canonical_samples(samples)
    write_samples(data_dir / "samples.jsonl", samples)
    write_samples(data_dir / "samples_canonical.jsonl", canonical)
    checks = _check_all([*samples, *canonical], jobs)
    return {
        **_summary(samples, checks[: len(samples)]),
        "excluded": _excluded(name, data_dir),
        "canonical": {
            **_summary(canonical, checks[len(samples) :]),
            "not_converted": failed,
        },
    }
