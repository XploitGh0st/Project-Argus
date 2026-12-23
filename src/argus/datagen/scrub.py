"""Remove what would give generated Trojans away: names, comments, style, tell-tale constants.

Every identifier becomes ``s<number>``. All versions of a design share one map, and the numbers
are drawn at random from a range three times larger than needed, so neither the size of a number
nor a gap in the numbering says which identifiers were inserted.
"""

from __future__ import annotations

import random
import re
from collections.abc import Mapping

from argus.datagen.format import format_verilog, source_tokens
from argus.frontend.normalize import KEYWORDS

__all__ = [
    "LEAK_WORDS",
    "NameMap",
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


def rename(text: str, names: Mapping[str, str], *, notation: bool = True) -> str:
    """Format ``text`` canonically with every identifier replaced.

    Args:
        text: source text.
        names: new name of every identifier.
        notation: see :func:`argus.datagen.format.format_verilog`.

    Raises:
        KeyError: an identifier is not in ``names``.
    """
    tokens = source_tokens(text)
    renamed = " ".join(
        names[t.text] if t.kind == "ident" and t.text not in KEYWORDS else t.text for t in tokens
    )
    return format_verilog(renamed.replace("( * )", "(*)"), notation=notation).text
