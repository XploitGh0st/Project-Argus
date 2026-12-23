"""Verilog ingestion and AST generation (formerly ``argus_ast``).

Public API::

    from argus.frontend import parse_verilog
    artifact = parse_verilog(["design.v"], top_module="top")
    artifact.save("out/")      # ast.pkl + ast.json

    from argus.frontend import parse_sources       # v2: every node maps to (file, line)
    artifact = parse_sources(["design.v"])
    artifact.line_map[12]                          # Location(file="design.v", line=12)

:func:`parse_verilog` is the Phase 1 front end, kept for reproduction;
:func:`parse_sources` is the one new code should use.
"""

from argus.frontend.artifact import KIND, SCHEMA_VERSION, ASTArtifact, ast_to_dict
from argus.frontend.normalize import normalize_text
from argus.frontend.parser import parse_sources, parse_verilog, parse_verilog_text
from argus.frontend.preprocess import (
    TopModuleError,
    find_modules,
    find_top_module,
    flatten,
    normalize_verilog,
    rename_module,
    strip_comments,
)
from argus.frontend.source import LineMap, Location, SourceUnit, load_sources

__all__ = [
    "KIND",
    "SCHEMA_VERSION",
    "ASTArtifact",
    "LineMap",
    "Location",
    "SourceUnit",
    "TopModuleError",
    "ast_to_dict",
    "find_modules",
    "find_top_module",
    "flatten",
    "load_sources",
    "normalize_text",
    "normalize_verilog",
    "parse_sources",
    "parse_verilog",
    "parse_verilog_text",
    "rename_module",
    "strip_comments",
]
