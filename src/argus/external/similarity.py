"""Find training designs that also occur, whole or in part, in an external test set.

Two designs are compared by their token shingles: hashes of runs of nine tokens with all
identifiers replaced by one symbol, so renaming and reformatting do not hide a copy
(:func:`argus.datagen.corpus.shingles`).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from argus.datagen.corpus import shingles
from argus.dataset import Sample

__all__ = ["DEFAULT_THRESHOLD", "Overlap", "SimilarityIndex", "contaminated_bases", "host_groups"]

#: Containment from which a training design counts as a copy of a test design.
DEFAULT_THRESHOLD = 0.5


@dataclass(frozen=True)
class Overlap:
    """How much a design shares with the closest indexed design.

    Attributes:
        id: the indexed design.
        contained: share of the query's shingles that the indexed design has.
        covers: share of the indexed design's shingles that the query has.
    """

    id: str
    contained: float
    covers: float

    @property
    def score(self) -> float:
        """The larger share: high if either design is a part of the other."""
        return max(self.contained, self.covers)


class SimilarityIndex:
    """Shingles of a set of designs, for looking up the closest one."""

    def __init__(self, designs: Mapping[str, Mapping[str, str]]) -> None:
        """Index designs, each given as file name to Verilog text."""
        self._sizes: dict[str, int] = {}
        self._where: dict[int, list[str]] = {}
        for name, files in designs.items():
            hashes = _design_shingles(files)
            self._sizes[name] = len(hashes)
            for h in hashes:
                self._where.setdefault(h, []).append(name)

    def __len__(self) -> int:
        return len(self._sizes)

    def overlaps(self, files: Mapping[str, str]) -> list[Overlap]:
        """Every indexed design that shares a shingle with ``files``."""
        hashes = _design_shingles(files)
        shared = Counter(name for h in hashes for name in self._where.get(h, ()))
        return [
            Overlap(name, count / len(hashes), count / self._sizes[name])
            for name, count in shared.items()
        ]

    def closest(self, files: Mapping[str, str]) -> Overlap | None:
        """The indexed design with the highest score, or ``None`` if nothing is shared."""
        return max(self.overlaps(files), key=lambda o: (o.score, o.id), default=None)


def _design_shingles(files: Mapping[str, str]) -> frozenset[int]:
    return frozenset(h for text in files.values() for h in shingles(text))


def contaminated_bases(
    training: Iterable[Sample],
    external: Iterable[Sample],
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, Overlap]:
    """Training bases to remove because their clean design also occurs in a test set.

    Only clean versions are compared: a Trojan variant shares its base with its clean version.

    Args:
        training: generated samples.
        external: samples of the test sets.
        threshold: smallest :attr:`Overlap.score` that counts.

    Returns:
        Base id to its closest external design, for the bases at or above ``threshold``.
    """
    index = SimilarityIndex({f"{s.dataset}:{s.id}": s.files for s in external if not s.is_trojan})
    found = {}
    for sample in training:
        if sample.is_trojan:
            continue
        overlap = index.closest(sample.files)
        if overlap is not None and overlap.score >= threshold:
            found[sample.base] = overlap
    return found


def host_groups(samples: Iterable[Sample], threshold: float = DEFAULT_THRESHOLD) -> dict[str, str]:
    """Group base designs that are copies or parts of each other.

    Two bases are linked if their clean designs overlap by at least ``threshold`` in either
    direction; a group is a connected component. Splits must keep a group together, or a test host
    is nearly a training host.

    Returns:
        Base id to the smallest base id of its group. A base without a clean design is alone.
    """
    samples = list(samples)
    clean = {s.base: s.files for s in samples if not s.is_trojan}
    parent = {s.base: s.base for s in samples}

    def root(base: str) -> str:
        while parent[base] != base:
            parent[base] = parent[parent[base]]
            base = parent[base]
        return base

    index = SimilarityIndex(clean)
    for base, files in clean.items():
        for overlap in index.overlaps(files):
            if overlap.score >= threshold:
                first, second = sorted((root(base), root(overlap.id)))
                parent[second] = first
    return {base: root(base) for base in parent}
