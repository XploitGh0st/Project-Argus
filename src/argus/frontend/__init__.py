"""Verilog ingestion and AST generation (formerly ``argus_ast``).

Public API::

    from argus.frontend import parse_verilog
    artifact = parse_verilog(["design.v"], top_module="top")
    artifact.save("out/")      # ast.pkl + ast.json
"""

from argus.frontend.artifact import KIND, SCHEMA_VERSION, ASTArtifact, ast_to_dict
from argus.frontend.parser import parse_verilog, parse_verilog_text
from argus.frontend.preprocess import (
    TopModuleError,
    find_modules,
    find_top_module,
    flatten,
    normalize_verilog,
    rename_module,
    strip_comments,
)

__all__ = [
    "KIND",
    "SCHEMA_VERSION",
    "ASTArtifact",
    "TopModuleError",
    "ast_to_dict",
    "find_modules",
    "find_top_module",
    "flatten",
    "normalize_verilog",
    "parse_verilog",
    "parse_verilog_text",
    "rename_module",
    "strip_comments",
]
