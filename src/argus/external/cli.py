"""``argus external``: fetch and build the external test sets.

Example::

    argus external fetch ghost
    argus external fetch clean_ip
    argus external build
    argus external overlap data/generated/samples.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

__all__ = ["add_cli"]


def _cmd_fetch(args: argparse.Namespace) -> int:
    from argus.external import clean_ip, ghost
    from argus.external.common import load_manifest
    from argus.external.fetch import fetch, write_checksums

    data_dir = Path(args.data_dir or Path("data") / args.dataset)
    clone = Path(args.clone) if args.clone else None
    if clone is not None and args.dataset != "ghost":
        print("error: --clone works for ghost only", file=sys.stderr)
        return 2
    try:
        manifest = load_manifest(data_dir)
        module = ghost if args.dataset == "ghost" else clean_ip
        files = module.remote_files(manifest)
        result = fetch(data_dir, files, clone, args.jobs, check=not args.update_checksums)
        if args.update_checksums and not result.failed:
            write_checksums(data_dir, files)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"{data_dir}: {result.fetched} fetched, {result.present} already there")
    for problem in result.failed:
        print(f"FAILED {problem}", file=sys.stderr)
    return 1 if result.failed else 0


def _cmd_build(args: argparse.Namespace) -> int:
    from argus.external.build import DATASETS, build_dataset

    report = {}
    status = 0
    for name in args.dataset or DATASETS:
        try:
            report[name] = build_dataset(name, Path(args.root) / name, args.jobs)
        except (OSError, ValueError) as exc:
            print(f"error: {name}: {exc}", file=sys.stderr)
            status = 2
            continue
        row = report[name]
        print(
            f"{name}: {row['clean']} clean, {row['infected']} infected, "
            f"{row['graphs_built']}/{row['samples']} graphs; "
            f"canonical {row['canonical']['graphs_built']}/{row['canonical']['samples']}"
        )
    if report:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        previous = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
        text = json.dumps({**previous, **report}, indent=1, sort_keys=True) + "\n"
        out.write_text(text, encoding="utf-8", newline="\n")
    return status


def _cmd_overlap(args: argparse.Namespace) -> int:
    from argus.dataset import read_samples
    from argus.external.build import DATASETS
    from argus.external.similarity import contaminated_bases

    paths = args.external or [Path("data") / name / "samples.jsonl" for name in DATASETS]
    try:
        external = [s for path in paths for s in read_samples(path)]
        found = contaminated_bases(read_samples(args.samples), external, args.threshold)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for base, overlap in sorted(found.items(), key=lambda item: -item[1].score):
        print(f"{base}\t{overlap.id}\t{overlap.contained:.3f}\t{overlap.covers:.3f}")
    print(f"{len(found)} training bases overlap with a test design", file=sys.stderr)
    return 1 if found else 0


def add_cli(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add ``external`` with its commands ``fetch``, ``build`` and ``overlap``."""
    group = subparsers.add_parser(
        "external", help="external test sets: Trust-Hub, GHOST, clean real IP"
    )
    commands = group.add_subparsers(dest="external_command", required=True)

    p = commands.add_parser("fetch", help="download the pinned files of a set")
    p.add_argument("dataset", choices=("ghost", "clean_ip"))
    p.add_argument("--data-dir", help="dataset folder (default: data/<dataset>)")
    p.add_argument("--clone", metavar="DIR", help="copy GHOST from a local clone")
    p.add_argument("--jobs", type=int, default=4, help="parallel downloads (default: 4)")
    p.add_argument(
        "--update-checksums",
        action="store_true",
        help="after a change of the manifest: accept the files and rewrite SHA256SUMS",
    )
    p.set_defaults(func=_cmd_fetch)

    p = commands.add_parser("build", help="write samples.jsonl and check that all graphs build")
    p.add_argument(
        "--dataset", action="append", choices=("trusthub", "ghost", "clean_ip"), help="repeatable"
    )
    p.add_argument("--root", default="data", help="folder of the dataset folders")
    p.add_argument("--out", default="results/external/build.json", help="report to update")
    p.add_argument("--jobs", type=int, default=3, help="worker processes (default: 3)")
    p.set_defaults(func=_cmd_build)

    p = commands.add_parser("overlap", help="list training designs that occur in a test set")
    p.add_argument("samples", help="generated samples.jsonl")
    p.add_argument(
        "--external", action="append", metavar="JSONL", help="test sets (default: all three)"
    )
    p.add_argument("--threshold", type=float, default=0.5, help="containment (default: 0.5)")
    p.set_defaults(func=_cmd_overlap)
