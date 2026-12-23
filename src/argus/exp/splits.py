"""The five evaluation splits (plan WP9). Every split keeps base designs apart.

* **S1** random: 80/20 by base design. Only for comparison with prior work.
* **S2** held-out Trojan type: four folds; the test type never occurs in training.
* **S3** held-out generator: train on one LLM's Trojans, test on the other's.
* **S4** external: train on all generated designs, test on Trust-Hub and GHOST.
* **S5** clean real IP: the S4 model's false-positive rate on designs without a Trojan.

The seed changes the partition of base designs as well as the model initialization, so the
spread over seeds covers both.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from argus.dataset import TROJAN_TYPES, Sample

__all__ = ["SPLITS", "Fold", "check_fold", "make_folds"]


@dataclass(frozen=True)
class Fold:
    """Sample ids of one training/validation/test partition."""

    split: str
    name: str
    train: tuple[str, ...]
    val: tuple[str, ...]
    test: tuple[str, ...]


def _partition(bases: Iterable[str], fractions: Sequence[float], seed: int) -> list[set[str]]:
    """Shuffle base designs and cut them into parts with the given fractions."""
    ordered = sorted(set(bases))
    np.random.default_rng(seed).shuffle(ordered)
    parts = []
    start = 0
    for i, fraction in enumerate(fractions):
        last = i == len(fractions) - 1
        stop = len(ordered) if last else start + round(fraction * len(ordered))
        parts.append(set(ordered[start:stop]))
        start = stop
    return parts


def _fold(
    split: str,
    name: str,
    samples: Sequence[Sample],
    seed: int,
    in_train: Callable[[Sample], bool],
    in_test: Callable[[Sample], bool],
) -> Fold:
    train, val, test = _partition((s.base for s in samples), (0.68, 0.12, 0.20), seed)

    def pick(bases: set[str], keep: Callable[[Sample], bool]) -> tuple[str, ...]:
        return tuple(s.id for s in samples if s.base in bases and (not s.is_trojan or keep(s)))

    return Fold(split, name, pick(train, in_train), pick(val, in_train), pick(test, in_test))


def _always(_: Sample) -> bool:
    return True


def _is(attribute: str, value: str) -> Callable[[Sample], bool]:
    return lambda s: getattr(s, attribute) == value


def _is_not(attribute: str, value: str) -> Callable[[Sample], bool]:
    return lambda s: getattr(s, attribute) != value


def _s1(generated: Sequence[Sample], external: Sequence[Sample], seed: int) -> list[Fold]:
    return [_fold("S1", "random", generated, seed, _always, _always)]


def _s2(generated: Sequence[Sample], external: Sequence[Sample], seed: int) -> list[Fold]:
    return [
        _fold(
            "S2",
            f"type-{kind}",
            generated,
            seed,
            _is_not("trojan_type", kind),
            _is("trojan_type", kind),
        )
        for kind in TROJAN_TYPES
        if any(s.trojan_type == kind for s in generated)
    ]


def _s3(generated: Sequence[Sample], external: Sequence[Sample], seed: int) -> list[Fold]:
    generators = sorted({s.generator for s in generated if s.generator})
    return [
        _fold(
            "S3",
            f"test-{held_out}",
            generated,
            seed,
            _is_not("generator", held_out),
            _is("generator", held_out),
        )
        for held_out in generators
        if len(generators) > 1
    ]


def _s4(generated: Sequence[Sample], external: Sequence[Sample], seed: int) -> list[Fold]:
    train, val = _partition((s.base for s in generated), (0.85, 0.15), seed)
    return [
        Fold(
            "S4",
            "external",
            tuple(s.id for s in generated if s.base in train),
            tuple(s.id for s in generated if s.base in val),
            tuple(s.id for s in external),
        )
    ]


SPLITS = {"S1": _s1, "S2": _s2, "S3": _s3, "S4": _s4}


def make_folds(
    split: str, generated: Sequence[Sample], external: Sequence[Sample] = (), seed: int = 0
) -> list[Fold]:
    """Folds of a split.

    Args:
        split: ``S1`` to ``S4``. S4's test set is all of ``external``; pass the clean-IP
            samples there as well to get S5 from the same trained model.
        generated: samples used for training (and testing in S1 to S3).
        external: test-only samples.
        seed: partition seed.
    """
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; choose from {', '.join(SPLITS)}")
    folds = SPLITS[split](generated, external, seed)
    by_id = {s.id: s for s in [*generated, *external]}
    if len(by_id) != len(generated) + len(external):
        raise ValueError("sample ids are not unique across the given datasets")
    for fold in folds:
        check_fold(fold, by_id)
    return folds


def check_fold(fold: Fold, by_id: dict[str, Sample]) -> None:
    """Leakage check: no base design and no identical source text in two parts.

    Raises:
        ValueError: a base design or a source text occurs in two parts of the fold.
    """
    seen: dict[str, str] = {}
    for part in ("train", "val", "test"):
        keys: set[str] = set()
        for sample_id in getattr(fold, part):
            sample = by_id[sample_id]
            keys.update((f"base {sample.base}", f"text {sample.content_key}"))
        for key in keys:
            if key in seen:
                raise ValueError(f"{fold.split}/{fold.name}: {key} is in {seen[key]} and {part}")
            seen[key] = part
