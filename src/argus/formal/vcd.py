"""Minimal reader for value change dumps (VCD)."""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass, field

__all__ = ["VcdTrace", "parse_vcd", "to_literal"]

_INDEX = re.compile(r"<(-?\d+)>")


@dataclass
class VcdTrace:
    """Signals of a VCD file, addressed by their dotted hierarchical name.

    Attributes:
        widths: signal name to width in bits.
        times: all time stamps, ascending.
    """

    widths: dict[str, int] = field(default_factory=dict)
    times: list[int] = field(default_factory=list)
    _codes: dict[str, str] = field(default_factory=dict)
    _changes: dict[str, tuple[list[int], list[str]]] = field(default_factory=dict)

    def names(self) -> list[str]:
        """All signal names."""
        return list(self.widths)

    def value(self, name: str, time: int) -> str | None:
        """Binary value of a signal at a time (``x``/``z`` kept), or ``None`` before its first.

        Raises:
            KeyError: the signal does not exist.
        """
        times, values = self._changes.get(self._codes[name], ([], []))
        index = bisect.bisect_right(times, time)
        if index == 0:
            return None
        value = values[index - 1]
        fill = value[0] if value[0] in "xz" else "0"
        return value.rjust(self.widths[name], fill)

    def first_time(self, name: str, value: str) -> int | None:
        """First time at which a signal has the given value."""
        times, values = self._changes.get(self._codes[name], ([], []))
        return next((t for t, v in zip(times, values, strict=True) if v == value), None)


def parse_vcd(text: str) -> VcdTrace:
    """Parse VCD text (scalar and vector changes; reals and events are ignored).

    Raises:
        ValueError: the text has no ``$enddefinitions`` section.
    """
    trace = VcdTrace()
    header, separator, body = text.partition("$enddefinitions")
    if not separator:
        raise ValueError("not a VCD file: no $enddefinitions")
    scopes: list[str] = []
    for entry in header.split("$end"):
        words = entry.split()
        if not words:
            continue
        if words[0] == "$scope":
            # yosys-smtbmc writes the scope of `g[0]` as `g<0>`.
            scopes.append(_INDEX.sub(r"[\1]", words[2]) if len(words) > 2 else "")
        elif words[0] == "$upscope" and scopes:
            scopes.pop()
        elif words[0] == "$var" and len(words) >= 5:
            name = ".".join([*scopes, words[4]])
            trace.widths[name] = int(words[2])
            trace._codes[name] = words[3]
    time = 0
    for line in body.partition("$end")[2].splitlines():
        line = line.strip()
        if not line or line[0] == "$":
            continue
        if line[0] == "#":
            time = int(line[1:])
            trace.times.append(time)
            continue
        if line[0] in "bB":
            value, _, code = line[1:].partition(" ")
        elif line[0] in "01xXzZ":
            value, code = line[0], line[1:]
        else:
            continue
        times, values = trace._changes.setdefault(code.strip(), ([], []))
        value = value.lower()
        if times and times[-1] == time:
            values[-1] = value
        else:
            times.append(time)
            values.append(value)
    return trace


def to_literal(bits: str) -> str:
    """Format a binary value as a Verilog literal, hexadecimal if it has no x or z."""
    if len(bits) > 3 and set(bits) <= {"0", "1"}:
        return f"{len(bits)}'h{int(bits, 2):0{(len(bits) + 3) // 4}x}"
    return f"{len(bits)}'b{bits}"
