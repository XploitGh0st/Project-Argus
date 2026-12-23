"""The sample format shared by every dataset: Trust-Hub, generated, GHOST and clean IP.

A :class:`Sample` is one version of a design (clean or with a Trojan) with its source text and
its exact Trojan lines. Datasets are JSON Lines files (one sample per line) in gitignored
folders; Trust-Hub samples are built from the downloaded benchmarks on the fly.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from argus.cache import cache_key
from argus.frontend.normalize import blank_comments

__all__ = ["TROJAN_TYPES", "Sample", "code_lines", "read_samples", "write_samples"]

#: Trojan types of the generated set (plan WP4).
TROJAN_TYPES: Mapping[str, str] = {
    "T1": "functional change",
    "T2": "information leak",
    "T3": "denial of service",
    "T4": "performance degradation",
}


@dataclass(frozen=True)
class Sample:
    """One design version.

    Attributes:
        id: unique within its dataset.
        dataset: ``trusthub``, ``generated``, ``ghost`` or ``clean_ip``.
        base: the clean design it derives from. A clean design and all its Trojan variants
            share ``base``; splits never separate them.
        family: coarse group for reporting (Trust-Hub family, GHOST host); else ``base``.
        files: file name to Verilog text, in elaboration order.
        top: top module name, or ``None`` to detect it.
        is_trojan: whether this version contains a Trojan.
        trojan_lines: file name to sorted 1-based lines added or changed by the Trojan.
        trojan_type: a key of :data:`TROJAN_TYPES`, or ``None`` if clean or unknown.
        generator: who inserted the Trojan (LLM name, ``trusthub``), or ``None`` if clean.
        meta: anything else worth keeping (trigger expression, license, gate results, ...).
    """

    id: str
    dataset: str
    base: str
    family: str
    files: Mapping[str, str]
    top: str | None = None
    is_trojan: bool = False
    trojan_lines: Mapping[str, tuple[int, ...]] = field(default_factory=dict)
    trojan_type: str | None = None
    generator: str | None = None
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.trojan_type is not None and self.trojan_type not in TROJAN_TYPES:
            raise ValueError(f"{self.id}: unknown trojan_type {self.trojan_type!r}")
        if self.trojan_lines and not self.is_trojan:
            raise ValueError(f"{self.id}: a clean sample cannot have trojan_lines")
        for name, lines in self.trojan_lines.items():
            if name not in self.files:
                raise ValueError(f"{self.id}: trojan_lines names unknown file {name!r}")
            last = self.files[name].count("\n") + 1
            if any(not 1 <= n <= last for n in lines):
                raise ValueError(f"{self.id}: trojan line outside {name} (1..{last})")

    @property
    def content_key(self) -> str:
        """SHA-256 of the source files; the cache key of everything derived from the text."""
        return cache_key(self.files, {"top": self.top})

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form."""
        return {
            "id": self.id,
            "dataset": self.dataset,
            "base": self.base,
            "family": self.family,
            "top": self.top,
            "is_trojan": self.is_trojan,
            "trojan_type": self.trojan_type,
            "generator": self.generator,
            "trojan_lines": {k: list(v) for k, v in self.trojan_lines.items()},
            "meta": dict(self.meta),
            "files": dict(self.files),
        }

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> Sample:
        """Inverse of :meth:`to_dict`."""
        fields = dict(doc)
        fields["trojan_lines"] = {
            k: tuple(sorted(v)) for k, v in fields.get("trojan_lines", {}).items()
        }
        return cls(**fields)


def write_samples(path: str | Path, samples: Iterable[Sample]) -> int:
    """Write samples as JSON Lines; returns how many were written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for sample in samples:
            fh.write(json.dumps(sample.to_dict(), ensure_ascii=False) + "\n")
            count += 1
    return count


def read_samples(path: str | Path) -> Iterator[Sample]:
    """Read samples written by :func:`write_samples`."""
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield Sample.from_dict(json.loads(line))


def code_lines(files: Mapping[str, str]) -> list[tuple[str, int]]:
    """``(file, line)`` of every line that holds code (not blank, not only a comment).

    This is the universe of lines that line-level metrics rank; its order is the file order.
    """
    return [
        (name, number)
        for name, text in files.items()
        for number, line in enumerate(
            blank_comments(text.replace("\r\n", "\n").replace("\r", "\n")).split("\n"), start=1
        )
        if line.strip()
    ]
