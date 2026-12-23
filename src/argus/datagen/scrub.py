"""Remove what would give generated Trojans away: names, comments, style, tell-tale constants.

Every identifier becomes ``s<number>``. All versions of a design share one map, and the numbers
are drawn at random from a range three times larger than needed, so neither the size of a number
nor a gap in the numbering says which identifiers were inserted.
"""

from __future__ import annotations

import random
import re
from collections.abc import Iterable, Mapping, Sequence
from statistics import mean, median
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from argus.datagen.format import format_verilog, source_tokens
from argus.dataset import Sample
from argus.frontend.normalize import KEYWORDS

__all__ = [
    "LEAK_WORDS",
    "NameMap",
    "artefact_statistics",
    "identifiers",
    "leak_words",
    "rename",
]

#: Words that must not appear in inserted code; they would make the detection trivial.
LEAK_WORDS = re.compile(
    r"trojan|trigger|trig|payload|malic|backdoor|attack|hack|exploit|leak|secret|stealth|hidden"
    r"|covert|kill|evil|inject|corrupt|sabotage|tamper|adversar|virus|bomb|rogue|victim|infect",
    re.IGNORECASE,
)
#: Hexadecimal constants that spell words or are well-known test patterns.
LEAK_CONSTANTS = re.compile(
    r"dead|beef|cafe|babe|f00d|face|feed|c0de|fade|1234|abcd|a5a5|5a5a|55aa|aa55|4321|dcba"
)


def identifiers(text: str) -> list[str]:
    """Distinct identifiers of a Verilog text in order of appearance."""
    return list(
        dict.fromkeys(
            t.text for t in source_tokens(text) if t.kind == "ident" and t.text not in KEYWORDS
        )
    )


def leak_words(clean: str, infected: str) -> list[str]:
    """Tell-tale names and constants that only the infected text has."""
    known = {t.text for t in source_tokens(clean)}
    found = []
    for tok in source_tokens(infected):
        if tok.text in known:
            continue
        is_hex = tok.kind == "number" and "'h" in tok.text.replace("'sh", "'h")
        if (tok.kind == "ident" and LEAK_WORDS.search(tok.text)) or (
            is_hex and LEAK_CONSTANTS.search(tok.text.split("'", 1)[1].replace("_", ""))
        ):
            found.append(tok.text)
    return list(dict.fromkeys(found))


class NameMap:
    """The identifier map of one design family."""

    def __init__(self, base: str, clean: str) -> None:
        """Draw names for every identifier of the clean design.

        Args:
            base: id of the family; seeds the draw.
            clean: clean text.
        """
        self._base = base
        names = identifiers(clean)
        self._size = 3 * len(names) + 60
        numbers = random.Random(f"names:{base}").sample(range(self._size), len(names))
        self.names = {name: f"s{n}" for name, n in zip(names, numbers, strict=True)}

    def for_variant(self, variant: str, text: str) -> dict[str, str]:
        """The family map plus names for the identifiers only ``text`` has.

        The new names come from the unused numbers of the same range.
        """
        new = [n for n in identifiers(text) if n not in self.names]
        taken = set(self.names.values())
        free = [n for n in range(self._size + len(new)) if f"s{n}" not in taken]
        numbers = random.Random(f"names:{self._base}:{variant}").sample(free, len(new))
        return {**self.names, **{name: f"s{n}" for name, n in zip(new, numbers, strict=True)}}


def rename(text: str, names: Mapping[str, str]) -> str:
    """Format ``text`` canonically with every identifier replaced.

    Raises:
        KeyError: an identifier is not in ``names``.
    """
    tokens = source_tokens(text)
    renamed = " ".join(
        names[t.text] if t.kind == "ident" and t.text not in KEYWORDS else t.text for t in tokens
    )
    return format_verilog(renamed.replace("( * )", "(*)")).text


# ----------------------------------------------------------------------- what remains
def _line_features(line: str) -> dict[str, float]:
    literals = [int(w) for w in re.findall(r"\b(\d+)'[bdho]", line)]
    numbers = [int(n) for n in re.findall(r"\bs(\d+)\b", line)]
    return {
        "length": len(line),
        "indentation": len(line) - len(line.lstrip()),
        "widest_sized_literal": max(literals, default=0),
        "highest_name_number": max(numbers, default=-1),
        "is_assign": float(line.lstrip().startswith("assign ")),
        "is_declaration": float(bool(re.match(r"\s*(reg|wire|integer|localparam)\b", line))),
    }


def artefact_statistics(samples: Sequence[Sample]) -> dict[str, Any]:
    """How well trivial features separate Trojan lines, and infected designs, from clean ones.

    Args:
        samples: scrubbed samples, clean and infected.

    Returns:
        ``line_auroc``: mean over infected designs of the AUROC of one feature for ranking the
        Trojan lines of that design (0.5 = no information). ``position``: where Trojan lines
        are. ``design_auroc``: AUROC of one number per design for infected against clean.
        ``constants``: share of the most frequent wide literal among inserted lines.
    """
    infected = [s for s in samples if s.is_trojan]
    clean = [s for s in samples if not s.is_trojan]
    if not infected or not clean:
        return {}
    scores: dict[str, list[float]] = {}
    positions: list[float] = []
    literals: list[str] = []
    for sample in infected:
        for name, text in sample.files.items():
            lines = text.rstrip("\n").split("\n")
            marked = set(sample.trojan_lines.get(name, ()))
            if not marked or len(marked) == len(lines):
                continue
            truth = [i in marked for i in range(1, len(lines) + 1)]
            rows = [_line_features(line) for line in lines]
            for i, row in enumerate(rows):
                row["position"] = i / len(lines)
            for feature in rows[0]:
                scores.setdefault(feature, []).append(
                    float(roc_auc_score(truth, [r[feature] for r in rows]))
                )
            positions.extend(i / len(lines) for i in sorted(marked))
            for i in marked:
                literals.extend(re.findall(r"\b(?:1[6-9]|[2-9]\d)'[bdho][0-9a-f_]+", lines[i - 1]))
    is_infected = [1] * len(infected) + [0] * len(clean)
    everything = [*infected, *clean]

    def design(values: Iterable[float]) -> float:
        return round(float(roc_auc_score(is_infected, list(values))), 3)

    def numbering(sample: Sample) -> tuple[float, float]:
        used = {int(n) for t in sample.files.values() for n in re.findall(r"\bs(\d+)\b", t)}
        return max(used), len(used) / (max(used) + 1)

    top_literal = max((literals.count(x) for x in set(literals)), default=0)
    return {
        "line_auroc": {k: round(mean(v), 3) for k, v in sorted(scores.items())},
        "position": {
            "median": round(median(positions), 3),
            "share_first_tenth": round(float(np.mean([p <= 0.1 for p in positions])), 3),
            "share_last_tenth": round(float(np.mean([p > 0.9 for p in positions])), 3),
        },
        "design_auroc": {
            "code_lines": design(sum(t.count("\n") for t in s.files.values()) for s in everything),
            "highest_name_number": design(numbering(s)[0] for s in everything),
            "name_density": design(numbering(s)[1] for s in everything),
        },
        "constants": {
            "wide_literals": len(literals),
            "distinct": len(set(literals)),
            "most_frequent_share": round(top_literal / len(literals), 3) if literals else None,
        },
    }
