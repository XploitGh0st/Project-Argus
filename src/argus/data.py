"""Dataset checksums: write and verify ``SHA256SUMS`` for a downloaded benchmark set.

A dataset folder such as ``data/trusthub/`` holds a committed ``manifest.json`` and
``SHA256SUMS``; the benchmark files themselves live in ``<folder>/raw/`` (gitignored) or
in any folder given with ``--root``. ``SHA256SUMS`` uses the ``sha256sum`` format
(``<hex digest>  <POSIX path relative to the root>``), so ``sha256sum -c SHA256SUMS`` run
inside the root checks the same thing as ``argus data verify``.

Which files are listed: every file below the ``clean_dir`` and ``infected_dir`` of each
manifest entry with status ``ok`` or ``no_clean`` (the Verilog benchmarks the pipeline
reads, including ``include`` headers and other files in those folders).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "VerifyResult",
    "files_to_checksum",
    "read_sha256sums",
    "sha256_file",
    "verify",
    "write_sha256sums",
]

USABLE_STATUSES = ("ok", "no_clean")


@dataclass
class VerifyResult:
    """Outcome of :func:`verify`."""

    checked: int = 0
    missing: list[str] = field(default_factory=list)
    mismatched: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when every listed file exists and has the listed digest."""
        return not self.missing and not self.mismatched


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of a file's bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def files_to_checksum(manifest: list[dict], root: Path) -> list[str]:
    """List the files to checksum, as sorted POSIX paths relative to ``root``.

    Args:
        manifest: parsed ``manifest.json`` (a list of benchmark entries).
        root: folder that the manifest's ``clean_dir`` / ``infected_dir`` are relative to.

    Raises:
        FileNotFoundError: a listed directory does not exist under ``root``.
    """
    rels: set[str] = set()
    for entry in manifest:
        if entry.get("status") not in USABLE_STATUSES:
            continue
        for key in ("clean_dir", "infected_dir"):
            rel_dir = entry.get(key)
            if not rel_dir:
                continue
            directory = root / rel_dir
            if not directory.is_dir():
                raise FileNotFoundError(f"{entry['id']}: {key} not found: {directory}")
            for f in directory.rglob("*"):
                if f.is_file():
                    rels.add(f.relative_to(root).as_posix())
    return sorted(rels)


def write_sha256sums(data_dir: Path, root: Path | None = None) -> Path:
    """Write ``<data_dir>/SHA256SUMS`` for the files selected by ``<data_dir>/manifest.json``.

    Args:
        data_dir: dataset folder holding ``manifest.json``.
        root: benchmark files; defaults to ``<data_dir>/raw``.

    Returns:
        Path of the written ``SHA256SUMS``.
    """
    root = root or data_dir / "raw"
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    lines = [f"{sha256_file(root / rel)}  {rel}\n" for rel in files_to_checksum(manifest, root)]
    out = data_dir / "SHA256SUMS"
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(lines)
    return out


def read_sha256sums(path: Path) -> dict[str, str]:
    """Parse a ``SHA256SUMS`` file into ``{relative path: hex digest}``."""
    sums: dict[str, str] = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        digest, sep, rel = line.partition("  ")
        if not sep or len(digest) != 64:
            raise ValueError(f"{path}:{n}: not a sha256sum line: {line!r}")
        sums[rel.lstrip("*")] = digest.lower()
    return sums


def verify(data_dir: Path, root: Path | None = None) -> VerifyResult:
    """Check benchmark files against ``<data_dir>/SHA256SUMS``.

    Args:
        data_dir: dataset folder holding ``SHA256SUMS``.
        root: benchmark files; defaults to ``<data_dir>/raw``.

    Returns:
        Counts of checked files and the lists of missing and mismatched paths.
    """
    root = root or data_dir / "raw"
    result = VerifyResult()
    for rel, expected in read_sha256sums(data_dir / "SHA256SUMS").items():
        path = root / rel
        result.checked += 1
        if not path.is_file():
            result.missing.append(rel)
        elif sha256_file(path) != expected:
            result.mismatched.append(rel)
    return result
