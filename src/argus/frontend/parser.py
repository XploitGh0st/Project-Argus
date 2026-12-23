"""Verilog -> pyverilog AST, without Icarus Verilog."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path

from pyverilog.vparser.parser import VerilogParser

from argus._pyverilog import ensure_patched
from argus.frontend.artifact import ASTArtifact
from argus.frontend.normalize import module_spans, normalize_text
from argus.frontend.preprocess import (
    TopModuleError,
    find_modules,
    find_top_module,
    flatten,
    rename_module,
    strip_comments,
)
from argus.frontend.source import SourceUnit, load_sources

__all__ = ["parse_sources", "parse_verilog", "parse_verilog_text"]

# PLY looks for its LALR tables in this module, which an installed pyverilog does not have.
_TABLE_MODULE = "pyverilog.vparser.parsetab"


def _verilog_parser() -> VerilogParser:
    """A pyverilog parser that computes its tables only once per process.

    Without the table module every parser spends about half a second on the tables. PLY checks
    the signature of the grammar before it uses a table, so a stale one is never used.
    """
    with tempfile.TemporaryDirectory(prefix="argus_tables_") as folder:
        parser = VerilogParser(outputdir=folder, debug=False)
        if _TABLE_MODULE not in sys.modules:
            path = Path(folder) / "parsetab.py"
            spec = importlib.util.spec_from_file_location(_TABLE_MODULE, path)
            if path.is_file() and spec is not None and spec.loader is not None:
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                sys.modules[_TABLE_MODULE] = module
    return parser


def _as_paths(paths: str | Path | Iterable[str | Path]) -> list[Path]:
    if isinstance(paths, (str, Path)):
        return [Path(paths)]
    return [Path(p) for p in paths]


def parse_verilog_text(
    text: str,
    top_module: str | None = None,
    *,
    preprocess: bool = True,
    rename_top_to: str | None = None,
    source_files: tuple[str, ...] = ("<text>",),
) -> ASTArtifact:
    """Parse Verilog source text into an :class:`ASTArtifact`.

    Args:
        text: Verilog source.
        top_module: top module name; auto-detected when ``None``.
        preprocess: strip comments before parsing.
        rename_top_to: if given, rename the top module (e.g. ``"top"``).
        source_files: provenance recorded in the artifact.

    Raises:
        TopModuleError: top module missing or ambiguous.
    """
    ensure_patched()
    if preprocess:
        text = strip_comments(text)

    modules = find_modules(text)
    if top_module is None:
        top_module = find_top_module(text)
    elif top_module not in modules:
        raise TopModuleError(f"top module {top_module!r} not defined (found: {modules})")

    if rename_top_to and rename_top_to != top_module:
        text = rename_module(text, top_module, rename_top_to)
        top_module = rename_top_to

    ast = _verilog_parser().parse(text)
    return ASTArtifact(top_module=top_module, source_files=source_files, ast=ast)


def parse_verilog(
    paths: str | Path | Iterable[str | Path],
    top_module: str | None = None,
    *,
    preprocess: bool = True,
    rename_top_to: str | None = None,
) -> ASTArtifact:
    """Parse one or more Verilog files into a single :class:`ASTArtifact`.

    Multiple files are concatenated into one translation unit, so a design split
    across files parses as a whole.
    """
    files = _as_paths(paths)
    if not files:
        raise ValueError("no input files")
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Verilog file(s) not found: {', '.join(missing)}")

    return parse_verilog_text(
        flatten(files),
        top_module,
        preprocess=preprocess,
        rename_top_to=rename_top_to,
        source_files=tuple(str(p) for p in files),
    )


def parse_sources(
    sources: SourceUnit | str | Path | Iterable[str | Path] | Mapping[str, str],
    top_module: str | None = None,
    *,
    include_dirs: Iterable[str | Path] = (),
    defines: Mapping[str, str] | None = None,
) -> ASTArtifact:
    """Parse Verilog with the v2 front end: every AST line maps back to ``(file, line)``.

    Args:
        sources: a :class:`SourceUnit`, or anything :func:`load_sources` accepts.
        top_module: top module name; auto-detected when ``None``.
        include_dirs: see :func:`load_sources`; ignored for a :class:`SourceUnit`.
        defines: macros to define before the first line.

    Returns:
        An artifact with ``line_map``, ``module_spans`` and the normalized ``text`` set.

    Raises:
        TopModuleError: top module missing or ambiguous.
        pyverilog.vparser.plyparser.ParseError: the text is not Verilog pyverilog supports.
    """
    ensure_patched()
    unit = sources if isinstance(sources, SourceUnit) else load_sources(sources, include_dirs)
    text = normalize_text(unit.text, defines).text
    spans = module_spans(text)
    if top_module is None:
        top_module = find_top_module(text)
    elif top_module not in spans:
        raise TopModuleError(f"top module {top_module!r} not defined (found: {list(spans)})")
    ast = _verilog_parser().parse(text)
    return ASTArtifact(
        top_module=top_module,
        source_files=unit.files,
        ast=ast,
        line_map=unit.line_map,
        module_spans=spans,
        text=text,
    )
