"""``argus label``: exact Trojan lines from the source diff of two design versions.

Example::

    argus label diff --clean design/TjFree --infected design/TjIn -o labels.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

__all__ = ["add_cli"]


def _read_design(path: str) -> dict[str, str]:
    from argus.trusthub import design_files

    target = Path(path)
    if target.is_file():
        return {target.name: target.read_text(encoding="utf-8", errors="replace")}
    if not target.is_dir():
        raise FileNotFoundError(f"{path}: no such file or folder")
    files = design_files(target)
    if not files:
        raise FileNotFoundError(f"{path}: no Verilog design files (*.v)")
    return files


def _cmd_label_diff(args: argparse.Namespace) -> int:
    from argus.cache import atomic_write_text
    from argus.dataset import code_lines
    from argus.labels.diff import diff_lines

    try:
        clean, infected = _read_design(args.clean), _read_design(args.infected)
        lines = diff_lines(clean, infected)
        doc: dict[str, Any] = {
            "schema_version": "1.0",
            "kind": "line_labels",
            "code_lines": len(code_lines(infected)),
            "trojan_lines": {name: list(numbers) for name, numbers in lines.items()},
        }
        text = json.dumps(doc, indent=1) + "\n"
        if args.output:
            atomic_write_text(Path(args.output), text)
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.output:
        total = sum(len(numbers) for numbers in lines.values())
        print(f"code lines   : {doc['code_lines']}")
        print(f"trojan lines : {total}")
        for name, numbers in lines.items():
            print(f"  {name}: {len(numbers)}")
        print(f"written      : {args.output}")
    else:
        print(text, end="")
    return 0


def add_cli(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add the ``label`` command group to the ``argus`` parser."""
    label = subparsers.add_parser("label", help="exact Trojan labels from source diffs")
    commands = label.add_subparsers(dest="label_command", required=True)
    diff = commands.add_parser(
        "diff", help="lines of the infected version that the Trojan added or changed"
    )
    diff.add_argument("--clean", required=True, help="folder (or .v file) of the clean design")
    diff.add_argument("--infected", required=True, help="folder (or .v file) with the Trojan")
    diff.add_argument("-o", "--output", default=None, help="output JSON file (default: stdout)")
    diff.set_defaults(func=_cmd_label_diff)
