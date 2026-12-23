"""Content-addressed cache: ``.cache/<stage>/<sha256(inputs + config)>``.

A stage's key covers its input texts, its configuration and a version number that the stage
bumps when its output changes, so editing one stage only recomputes the stages after it.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

__all__ = ["atomic_write_text", "cache_key", "cache_root", "cached_json"]


def cache_root() -> Path:
    """Cache directory: ``$ARGUS_CACHE`` or ``.cache`` in the working directory."""
    return Path(os.environ.get("ARGUS_CACHE", ".cache"))


def cache_key(texts: Mapping[str, str], config: Mapping[str, Any]) -> str:
    """SHA-256 over file names, file texts and a JSON-serialisable configuration."""
    digest = hashlib.sha256()
    for name in texts:  # order matters: it is the order of the flattened text
        for part in (name, texts[name]):
            data = part.encode("utf-8", errors="surrogatepass")
            digest.update(len(data).to_bytes(8, "little"))
            digest.update(data)
    digest.update(json.dumps(config, sort_keys=True).encode("utf-8"))
    return digest.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` so that readers never see a partial file (LF line endings)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def cached_json(stage: str, key: str, compute: Callable[[], Any]) -> Any:
    """Return the cached JSON value of ``(stage, key)``, computing and storing it if absent."""
    path = cache_root() / stage / f"{key}.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    value = compute()
    atomic_write_text(path, json.dumps(value, separators=(",", ":")))
    return value
