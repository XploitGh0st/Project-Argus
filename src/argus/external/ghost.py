"""GHOST: Trojans that GPT-4, Gemini 1.5 Pro and LLaMA 3 inserted into three hosts (split S4).

The benchmark files are not part of Argus. ``data/ghost/manifest.json`` lists them at a pinned
commit of https://github.com/NMSU-PEARL/GHOST_benchmarks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from argus.dataset import Sample
from argus.external.common import load_manifest, read_design
from argus.external.fetch import RemoteFile
from argus.labels.diff import diff_lines

__all__ = ["VARIANTS", "ghost_samples", "remote_files"]

#: ``annotated``: the file the language model wrote, with comments and names such as
#: ``trojan_counter``. ``cleaned``: the GHOST authors' version without them; four of the
#: fourteen are not valid Verilog.
VARIANTS = ("annotated", "cleaned")


def remote_files(manifest: dict[str, Any]) -> list[RemoteFile]:
    """All files that the manifest refers to."""
    paths = set(manifest["license_files"])
    for host in manifest["hosts"].values():
        paths.update(host["files"].values())
    for design in manifest["designs"]:
        for variant in VARIANTS:
            paths.update(design.get(variant, {}).get("files", {}).values())
    return [RemoteFile(p, manifest["repository"], manifest["commit"], p) for p in sorted(paths)]


def ghost_samples(data_dir: str | Path = "data/ghost", variant: str = "annotated") -> list[Sample]:
    """The clean hosts and the infected designs.

    The modified file has the name of the host file it replaces, because the original name says
    that it is infected; ``meta["source"]`` keeps the original path.

    Args:
        data_dir: folder with ``manifest.json`` and the fetched files in ``raw/``.
        variant: one of :data:`VARIANTS`. Designs without a usable file are left out.

    Raises:
        ValueError: unknown variant.
        FileNotFoundError: the files have not been fetched.
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown GHOST variant {variant!r}; expected one of {VARIANTS}")
    data_dir = Path(data_dir)
    manifest = load_manifest(data_dir)
    raw = data_dir / "raw"
    samples = []
    clean: dict[str, dict[str, str]] = {}
    for name, host in manifest["hosts"].items():
        clean[name] = read_design(raw, host["files"])
        samples.append(
            Sample(
                id=f"{name}-clean",
                dataset="ghost",
                base=f"{name}-clean",
                family=name,
                files=clean[name],
                top=host["top"],
                meta={"license": host["license"], "source": sorted(host["files"].values())},
            )
        )
    for design in manifest["designs"]:
        version = design.get(variant, {})
        if version.get("status") != "ok":
            continue
        host = manifest["hosts"][design["host"]]
        files = read_design(raw, version["files"])
        samples.append(
            Sample(
                id=design["id"],
                dataset="ghost",
                base=f"{design['host']}-clean",
                family=design["host"],
                files=files,
                top=host["top"],
                is_trojan=True,
                trojan_lines=diff_lines(clean[design["host"]], files),
                trojan_type=design["trojan_type"],
                generator=design["generator"],
                meta={
                    "license": host["license"],
                    "variant": variant,
                    "source": sorted(version["files"].values()),
                },
            )
        )
    return samples
