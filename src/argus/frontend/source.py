"""Load Verilog sources into one text while remembering where every line came from.

:func:`load_sources` concatenates the input files and expands ```include`` line by line, so
only this step changes line numbers. It records a :class:`Location` for every line of the
flattened text in a :class:`LineMap`; all later passes keep the line count
(:mod:`argus.frontend.normalize`), so a line number on a pyverilog node maps straight back
to the original ``(file, line)``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from argus.frontend.normalize import blank_comments

__all__ = ["LineMap", "Location", "SourceUnit", "load_sources"]

_INCLUDE_RE = re.compile(r'^\s*`include\s+["<]([^">]+)[">]\s*$')
_MAX_INCLUDE_DEPTH = 16


@dataclass(frozen=True, order=True)
class Location:
    """A line of an original source file (``line`` is 1-based)."""

    file: str
    line: int

    def __str__(self) -> str:
        return f"{self.file}:{self.line}"


class LineMap:
    """Maps 1-based line numbers of the flattened text to original locations."""

    def __init__(self, files: Iterable[str], entries: Iterable[tuple[int, int]]) -> None:
        """Create a map from ``entries[i] = (file index, line)`` for flattened line ``i + 1``."""
        self.files: tuple[str, ...] = tuple(files)
        self._entries: tuple[tuple[int, int], ...] = tuple(entries)
        self._reverse: dict[tuple[int, int], list[int]] | None = None

    def __len__(self) -> int:
        return len(self._entries)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, LineMap):
            return NotImplemented
        return self.files == other.files and self._entries == other._entries

    def __hash__(self) -> int:
        return hash((self.files, self._entries))

    def __getitem__(self, lineno: int) -> Location:
        """Return the original location of flattened line ``lineno`` (1-based)."""
        if not 1 <= lineno <= len(self._entries):
            raise IndexError(f"line {lineno} is outside 1..{len(self._entries)}")
        index, line = self._entries[lineno - 1]
        return Location(self.files[index], line)

    def get(self, lineno: int | None) -> Location | None:
        """Like ``self[lineno]``, but ``None`` for a missing or out-of-range line."""
        if not lineno or not 1 <= lineno <= len(self._entries):
            return None
        return self[lineno]

    def index(self, lineno: int | None) -> tuple[int, int] | None:
        """``(file index, original line)`` of a flattened line, or ``None``."""
        if not lineno or not 1 <= lineno <= len(self._entries):
            return None
        return self._entries[lineno - 1]

    def flat_lines(self, file: str, line: int) -> list[int]:
        """Flattened lines that come from ``file:line`` (several if included repeatedly)."""
        if self._reverse is None:
            reverse: dict[tuple[int, int], list[int]] = {}
            for flat, entry in enumerate(self._entries, start=1):
                reverse.setdefault(entry, []).append(flat)
            self._reverse = reverse
        try:
            index = self.files.index(file)
        except ValueError:
            return []
        return list(self._reverse.get((index, line), []))

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form, run-length encoded as ``[file index, first line, count]``."""
        runs: list[list[int]] = []
        for index, line in self._entries:
            if runs and runs[-1][0] == index and runs[-1][1] + runs[-1][2] == line:
                runs[-1][2] += 1
            else:
                runs.append([index, line, 1])
        return {"files": list(self.files), "runs": runs}

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> LineMap:
        """Inverse of :meth:`to_dict`."""
        entries = [
            (index, line + offset) for index, line, count in doc["runs"] for offset in range(count)
        ]
        return cls(doc["files"], entries)


@dataclass(frozen=True)
class SourceUnit:
    """A flattened translation unit.

    Attributes:
        text: all sources joined, ``include`` expanded.
        line_map: original location of every line of ``text``.
        warnings: problems that did not stop loading (missing or recursive includes).
    """

    text: str
    line_map: LineMap
    warnings: tuple[str, ...] = field(default_factory=tuple)

    @property
    def files(self) -> tuple[str, ...]:
        """All files that contributed lines, inputs first."""
        return self.line_map.files


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _lines(text: str) -> list[str]:
    # Comments are blanked first, so a commented-out `include is not expanded.
    return blank_comments(text.replace("\r\n", "\n").replace("\r", "\n")).split("\n")


def load_sources(
    sources: str | Path | Iterable[str | Path] | Mapping[str, str],
    include_dirs: Iterable[str | Path] = (),
    *,
    root: str | Path | None = None,
) -> SourceUnit:
    """Read Verilog files and expand ``include`` directives line by line.

    Args:
        sources: a path, several paths, or a mapping from file name to file text.
        include_dirs: extra directories searched for included files, after the directory of
            the including file and the directories of the other inputs.
        root: if given, file names in the line map are relative to this directory when possible.

    Returns:
        The flattened text (comments blanked) with its line map.

    Raises:
        FileNotFoundError: an input file does not exist. (A missing *included* file is a
            warning: its directive line becomes empty, as many benchmarks include files that
            only a simulator needs.)
        ValueError: no input was given.
    """
    if isinstance(sources, (str, Path)):
        sources = [sources]
    if isinstance(sources, Mapping):
        texts = {str(name): text for name, text in sources.items()}
    else:
        paths = [Path(p) for p in sources]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Verilog file(s) not found: {', '.join(missing)}")
        texts = {str(p): _read(p) for p in paths}
    if not texts:
        raise ValueError("no input files")

    root_path = Path(root).resolve() if root is not None else None

    def display(name: str) -> str:
        if root_path is not None:
            try:
                return Path(name).resolve().relative_to(root_path).as_posix()
            except ValueError:
                pass
        return Path(name).as_posix()

    search = list(
        dict.fromkeys([Path(name).parent for name in texts] + list(map(Path, include_dirs)))
    )
    files: list[str] = []
    file_index: dict[str, int] = {}
    out: list[str] = []
    entries: list[tuple[int, int]] = []
    warnings: list[str] = []

    def index_of(name: str) -> int:
        shown = display(name)
        if shown not in file_index:
            file_index[shown] = len(files)
            files.append(shown)
        return file_index[shown]

    def resolve(name: str, from_dir: Path) -> Path | None:
        for directory in [from_dir, *search]:
            for candidate in (directory / name, directory / Path(name).name):
                if candidate.is_file():
                    return candidate
        return None

    def emit(name: str, text: str, stack: tuple[str, ...]) -> None:
        index = index_of(name)
        for number, line in enumerate(_lines(text), start=1):
            match = _INCLUDE_RE.match(line)
            if match is None:
                out.append(line)
                entries.append((index, number))
                continue
            target = resolve(match.group(1), Path(name).parent)
            problem = None
            if target is None:
                problem = f'`include "{match.group(1)}" not found'
            elif str(target.resolve()) in stack or len(stack) >= _MAX_INCLUDE_DEPTH:
                problem = f'recursive `include "{match.group(1)}" skipped'
            if target is None or problem is not None:
                warnings.append(f"{display(name)}:{number}: {problem}")
                out.append("")
                entries.append((index, number))
                continue
            emit(str(target), _read(target), (*stack, str(target.resolve())))

    for name in texts:  # inputs get the first file indices
        index_of(name)
    for name, text in texts.items():
        emit(name, text, (str(Path(name).resolve()),))
    return SourceUnit("\n".join(out), LineMap(files, entries), tuple(warnings))
