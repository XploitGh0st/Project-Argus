"""Bring external designs into the layout and naming of the generated training set.

Generated designs are printed in one canonical layout with every identifier replaced by
``s<number>`` (:mod:`argus.datagen.scrub`). External designs still have their own style,
comments and names, and many Trojans in them are called ``Trojan_Trigger`` or
``trojan_counter``. A text model could use such names, or fail only because the style is new.
:func:`canonical_samples` removes both effects: same logic, same Trojan lines, training layout.
"""

from __future__ import annotations

import bisect
from collections.abc import Iterable, Mapping

from argus.datagen.format import FormatError, source_tokens
from argus.datagen.scrub import NameMap, rename
from argus.dataset import Sample
from argus.frontend.normalize import (
    Token,
    blank_attributes,
    blank_comments,
    expand_macros,
    fix_sized_literals,
)
from argus.frontend.source import load_sources

__all__ = ["CANONICAL_FILE", "canonical_samples"]

#: File name of every canonical design, as in the generated set.
CANONICAL_FILE = "design.v"

# A line is a Trojan line because of its other tokens, unless it has only these.
_NEUTRAL = frozenset({"begin", "end", ",", ";", "(", ")"})


def _flatten(files: Mapping[str, str]) -> tuple[str, list[tuple[str, int]]]:
    """All files as one text without comments and macros, and where each line came from."""
    unit = load_sources(files)
    text = fix_sized_literals(blank_attributes(expand_macros(blank_comments(unit.text))))
    places = [unit.line_map[n] for n in range(1, len(unit.line_map) + 1)]
    return text, [(p.file, p.line) for p in places]


def _token_lines(text: str, tokens: Iterable[Token]) -> list[int]:
    starts = [0]
    for line in text.split("\n"):
        starts.append(starts[-1] + len(line) + 1)
    return [bisect.bisect_right(starts, t.start) for t in tokens]


def _canonical(sample: Sample, names: NameMap) -> Sample:
    text, places = _flatten(sample.files)
    before = source_tokens(text)
    mapping = names.for_variant(sample.id, text) if sample.is_trojan else names.names
    renamed = rename(text, mapping)
    after = source_tokens(renamed)
    if len(before) != len(after):
        raise FormatError("the layout changed the token stream")
    marked = {(file, line) for file, lines in sample.trojan_lines.items() for line in lines}
    votes: dict[int, list[tuple[bool, bool]]] = {}  # line -> (is neutral, is from the Trojan)
    old_lines, new_lines = _token_lines(text, before), _token_lines(renamed, after)
    for token, old, new in zip(before, old_lines, new_lines, strict=True):
        votes.setdefault(new, []).append((token.text in _NEUTRAL, places[old - 1] in marked))
    trojan = []
    for line, tokens in sorted(votes.items()):
        own = [from_trojan for neutral, from_trojan in tokens if not neutral]
        if any(own) if own else all(from_trojan for _, from_trojan in tokens):
            trojan.append(line)
    top = mapping[sample.top] if sample.top is not None else None
    return Sample(
        id=sample.id,
        dataset=sample.dataset,
        base=sample.base,
        family=sample.family,
        files={CANONICAL_FILE: renamed},
        top=top,
        is_trojan=sample.is_trojan,
        trojan_lines={CANONICAL_FILE: tuple(trojan)} if trojan else {},
        trojan_type=sample.trojan_type,
        generator=sample.generator,
        meta={**sample.meta, "canonical": True},
    )


def canonical_samples(samples: Iterable[Sample]) -> tuple[list[Sample], dict[str, str]]:
    """Canonical versions of ``samples``; versions of one base share their names.

    Args:
        samples: must hold the clean sample of every base it has an infected sample of.

    Returns:
        The converted samples, and the reason for each sample that could not be converted.
    """
    samples = list(samples)
    failed: dict[str, str] = {}
    maps: dict[str, NameMap] = {}
    for sample in samples:
        if not sample.is_trojan:
            try:
                maps[sample.base] = NameMap(sample.base, _flatten(sample.files)[0])
            except FormatError as exc:
                failed[sample.id] = f"{type(exc).__name__}: {exc}"
    out = []
    for sample in samples:
        if sample.id in failed:
            continue
        if sample.base not in maps:
            failed[sample.id] = f"the clean design {sample.base} is missing or not convertible"
            continue
        try:
            out.append(_canonical(sample, maps[sample.base]))
        except (FormatError, KeyError) as exc:
            failed[sample.id] = f"{type(exc).__name__}: {exc}"
    return out, failed
