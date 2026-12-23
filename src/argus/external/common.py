"""Helpers shared by the external datasets."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from argus.frontend.normalize import blank_comments

__all__ = ["code_digest", "load_manifest", "read_design"]

_INCLUDE_FOLDER = re.compile(r'(`include\s+["<])[^">]*[/\\]')


def code_digest(files: Mapping[str, str]) -> str:
    """SHA-256 of the code; comments, white space and the folder of an include are ignored."""
    digest = hashlib.sha256()
    for name in sorted(files):
        text = files[name].replace("\r\n", "\n").replace("\r", "\n")
        code = " ".join(_INCLUDE_FOLDER.sub(r"\1", blank_comments(text)).split())
        digest.update(f"{name}\0{code}\0".encode("utf-8", errors="surrogatepass"))
    return digest.hexdigest()


def load_manifest(data_dir: Path) -> dict[str, Any]:
    """Read ``<data_dir>/manifest.json``."""
    doc = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"{data_dir / 'manifest.json'}: not a dataset manifest")
    return doc


def read_design(raw: Path, files: Mapping[str, str]) -> dict[str, str]:
    """Read files below ``raw``.

    Args:
        raw: the dataset's ``raw`` folder.
        files: name in the sample to path below ``raw``.

    Raises:
        FileNotFoundError: a file has not been fetched.
    """
    missing = [path for path in files.values() if not (raw / path).is_file()]
    if missing:
        raise FileNotFoundError(f"{raw / missing[0]}: not found; run `argus external fetch` first")
    return {
        name: (raw / path).read_text(encoding="utf-8", errors="replace")
        for name, path in files.items()
    }
