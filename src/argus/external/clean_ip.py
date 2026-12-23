"""Real open-source designs without a known Trojan (split S5, the false-alarm rate).

``data/clean_ip/manifest.json`` lists the designs with repository, pinned commit, license, files
and top module. "Without a known Trojan" means that none is documented; nobody has proven it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from argus.dataset import Sample
from argus.external.common import load_manifest, read_design
from argus.external.fetch import RemoteFile

__all__ = ["clean_ip_samples", "remote_files"]


def _folder(repo: str) -> str:
    return repo.replace("/", "__")


def remote_files(manifest: dict[str, Any]) -> list[RemoteFile]:
    """All design and license files that the manifest refers to."""
    wanted = {
        (repo, path)
        for repo, info in manifest["repositories"].items()
        for path in info["license_files"]
    }
    wanted.update((d["repo"], path) for d in manifest["designs"] for path in d["files"])
    return [
        RemoteFile(
            f"{_folder(repo)}/{path}",
            f"https://github.com/{repo}",
            manifest["repositories"][repo]["commit"],
            path,
        )
        for repo, path in sorted(wanted)
    ]


def clean_ip_samples(data_dir: str | Path = "data/clean_ip") -> list[Sample]:
    """One clean sample per top module.

    ``family`` is the repository: designs of one repository share authors, style and sometimes
    files, so they are not independent.

    Raises:
        FileNotFoundError: the files have not been fetched.
    """
    data_dir = Path(data_dir)
    manifest = load_manifest(data_dir)
    samples = []
    for design in manifest["designs"]:
        repo = design["repo"]
        info = manifest["repositories"][repo]
        name = f"{repo}/{design['top']}"
        files = {path: f"{_folder(repo)}/{path}" for path in design["files"]}
        samples.append(
            Sample(
                id=name,
                dataset="clean_ip",
                base=name,
                family=repo,
                files=read_design(data_dir / "raw", files),
                top=design["top"],
                meta={
                    "license": info["license"],
                    "url": f"https://github.com/{repo}",
                    "commit": info["commit"],
                },
            )
        )
    return samples
