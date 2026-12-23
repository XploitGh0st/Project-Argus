"""Loaders for the stage hand-off files.

* the AST input contract (``ast.pkl`` or an in-memory ``Source`` node);
* CFG and DFG JSON documents (used by ``argus graph merge``).
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

AST_KIND = "ast"
AST_SCHEMA = "1.0"
AST_SCHEMA_LINES = "1.1"  # adds the line map; the AST itself is unchanged
CFG_KIND = "cfg"
DFG_KIND = "dfg"

__all__ = [
    "AST_KIND",
    "AST_SCHEMA",
    "CFG_KIND",
    "DFG_KIND",
    "AstInput",
    "load_ast_input",
    "load_json",
]


@dataclass(frozen=True)
class AstInput:
    ast: Any
    top_module: str | None


def load_ast_input(source: Any, top_module: str | None = None) -> AstInput:
    """Accept an AST in any contract-allowed form.

    ``source`` may be a pyverilog ``Source`` node or a path to an ``ast.pkl`` file
    (see the AST contract). When a pickle is given, ``top_module`` defaults to the
    one recorded in it.

    Warning:
        Pickle files are executable content; load only trusted files.
    """
    if isinstance(source, (str, Path)):
        with Path(source).open("rb") as fh:
            payload = pickle.load(fh)  # noqa: S301 - trusted-input contract
        if not isinstance(payload, dict) or payload.get("kind") != AST_KIND:
            raise ValueError(f"{source}: not an AST artifact")
        if payload.get("schema_version") not in (AST_SCHEMA, AST_SCHEMA_LINES):
            raise ValueError(
                f"{source}: unsupported AST schema {payload.get('schema_version')!r}, "
                f"expected {AST_SCHEMA} or {AST_SCHEMA_LINES}"
            )
        return AstInput(payload["ast"], top_module or payload.get("top_module"))

    if type(source).__name__ != "Source":
        raise TypeError(
            f"expected pyverilog Source node or ast.pkl path, got {type(source).__name__}"
        )
    return AstInput(source, top_module)


def load_json(path: str | Path, expected_kind: str) -> dict[str, Any]:
    """Load a CFG or DFG JSON document and check its ``kind``.

    Args:
        path: JSON file to read.
        expected_kind: required value of the document's ``kind`` field (``"cfg"`` or ``"dfg"``).

    Returns:
        The parsed document.

    Raises:
        ValueError: the file is not a JSON object or has the wrong ``kind``.
    """
    with Path(path).open() as fh:
        data = json.load(fh)

    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected JSON object")

    kind = data.get("kind")
    if kind != expected_kind:
        raise ValueError(f"{path}: expected kind {expected_kind!r}, got {kind!r}")

    return data
