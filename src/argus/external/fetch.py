"""Download pinned files of public GitHub repositories and check them.

A dataset folder has a committed ``manifest.json`` and ``SHA256SUMS``. Only the files that the
manifest names are fetched, from ``raw.githubusercontent.com`` at a fixed commit, or copied from
a local clone. They go to ``<folder>/raw/``, which is gitignored.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from argus.data import read_sha256sums, sha256_file

__all__ = ["FetchError", "FetchResult", "RemoteFile", "fetch", "github_url", "write_checksums"]

_COMMIT = re.compile(r"[0-9a-f]{40}")
_REPOSITORY = re.compile(r"https://github\.com/([\w.-]+)/([\w.-]+)")
_ATTEMPTS = 3
_TIMEOUT_SECONDS = 60


class FetchError(RuntimeError):
    """A file could not be downloaded, or its content is not the pinned one."""


@dataclass(frozen=True)
class RemoteFile:
    """One file to fetch.

    Attributes:
        path: where it goes, relative to ``raw/`` (POSIX).
        repository: ``https://github.com/<owner>/<name>``.
        commit: full commit hash.
        source: path inside the repository.
    """

    path: str
    repository: str
    commit: str
    source: str

    def __post_init__(self) -> None:
        for name in (self.path, self.source):
            parts = PurePosixPath(name).parts
            if not parts or name.startswith("/") or ".." in parts or ":" in name or "\\" in name:
                raise ValueError(f"unsafe path in manifest: {name!r}")


@dataclass
class FetchResult:
    """What :func:`fetch` did."""

    present: int = 0
    fetched: int = 0
    failed: list[str] = field(default_factory=list)


def github_url(file: RemoteFile) -> str:
    """Address of the raw content of a file at its commit.

    Raises:
        ValueError: the repository is not on GitHub, or the commit is not a full hash.
    """
    match = _REPOSITORY.fullmatch(file.repository)
    if match is None:
        raise ValueError(f"not a GitHub repository: {file.repository!r}")
    if not _COMMIT.fullmatch(file.commit):
        raise ValueError(f"{file.repository}: not a full commit hash: {file.commit!r}")
    path = urllib.parse.quote(file.source)
    return f"https://raw.githubusercontent.com/{match[1]}/{match[2]}/{file.commit}/{path}"


def _download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "argus-dataset-fetch"})
    for attempt in range(1, _ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(request, timeout=_TIMEOUT_SECONDS) as response:
                return bytes(response.read())
        except urllib.error.HTTPError as exc:
            if exc.code == 404 or attempt == _ATTEMPTS:
                raise FetchError(f"{url}: HTTP {exc.code}") from exc
        except OSError as exc:  # URLError and timeouts
            if attempt == _ATTEMPTS:
                raise FetchError(f"{url}: {exc}") from exc
        time.sleep(2**attempt)
    raise AssertionError("unreachable")


def _from_clone(clone: Path, file: RemoteFile) -> bytes:
    """Content of a committed file; the checkout may have other line endings."""
    command = ["git", "-C", str(clone), "cat-file", "blob", f"{file.commit}:{file.source}"]
    try:
        return subprocess.run(command, capture_output=True, check=True).stdout
    except subprocess.CalledProcessError as exc:
        raise FetchError(f"{clone}: {exc.stderr.decode(errors='replace').strip()}") from exc


def fetch(
    data_dir: Path,
    files: Iterable[RemoteFile],
    clone: Path | None = None,
    jobs: int = 4,
    check: bool = True,
) -> FetchResult:
    """Bring ``files`` into ``<data_dir>/raw`` and check them against ``SHA256SUMS``.

    Files that are there with the right checksum are left alone; a file with another checksum
    is replaced. Nothing with a wrong checksum is ever written.

    Args:
        data_dir: dataset folder.
        files: what to fetch.
        clone: a local clone to copy from instead of downloading (one repository only).
        jobs: parallel downloads.
        check: ``False`` accepts any content; only for writing a new ``SHA256SUMS``.
    """
    sums = read_sha256sums(data_dir / "SHA256SUMS") if check else {}
    raw = data_dir / "raw"
    result = FetchResult()

    def one(file: RemoteFile) -> str:
        target = raw / file.path
        expected = sums.get(file.path)
        if check and expected is None:
            raise FetchError(f"{file.path}: not in SHA256SUMS")
        if target.is_file() and (expected is None or sha256_file(target) == expected):
            return "present"
        content = _from_clone(clone, file) if clone is not None else _download(github_url(file))
        digest = hashlib.sha256(content).hexdigest()
        if expected is not None and digest != expected:
            raise FetchError(f"{file.path}: checksum {digest} is not the pinned {expected}")
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        partial.write_bytes(content)
        partial.replace(target)
        return "fetched"

    def guarded(file: RemoteFile) -> str:
        try:
            return one(file)
        except (FetchError, OSError) as exc:
            return f"failed {exc}"

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for outcome in pool.map(guarded, files):
            if outcome == "present":
                result.present += 1
            elif outcome == "fetched":
                result.fetched += 1
            else:
                result.failed.append(outcome.removeprefix("failed "))
    return result


def write_checksums(data_dir: Path, files: Iterable[RemoteFile]) -> int:
    """Write ``SHA256SUMS`` for the fetched files; returns how many there are."""
    raw = data_dir / "raw"
    paths = sorted({f.path for f in files})
    text = "".join(f"{sha256_file(raw / path)}  {path}\n" for path in paths)
    (data_dir / "SHA256SUMS").write_text(text, encoding="utf-8", newline="\n")
    return len(paths)
