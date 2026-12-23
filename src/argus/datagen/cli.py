"""``argus dataset``: build the generated Trojan dataset.

Example::

    argus dataset corpus --source corpus.csv --ghost ghost-clone
    argus dataset generate --server http://127.0.0.1:8080 --generator qwen --count 400
    argus dataset build
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

__all__ = ["add_cli"]


def _warn_without_yosys() -> None:
    """Say that a check is skipped; the reports record it, but it is easy to overlook there."""
    from argus.datagen.tools import find_tool

    if find_tool("yosys") is None:
        print(
            "warning: yosys not found, the synthesis check is skipped; put it on PATH or set "
            "ARGUS_OSS_CAD_SUITE",
            file=sys.stderr,
        )


def _cmd_corpus(args: argparse.Namespace) -> int:
    from argus.datagen.corpus import CorpusConfig, HostIndex, build_corpus
    from argus.datagen.pipeline import Paths

    trusthub = Path(args.trusthub) if args.trusthub else None
    ghost = Path(args.ghost) if args.ghost else None
    if ghost is not None and not ghost.is_dir():
        print(f"error: {ghost}: no such folder", file=sys.stderr)
        return 2
    if trusthub is not None and not (trusthub / "raw").is_dir():
        print(f"error: {trusthub / 'raw'}: no such folder", file=sys.stderr)
        return 2
    _warn_without_yosys()
    try:
        report = build_corpus(
            args.source,
            Paths(Path(args.root)).clean,
            args.report,
            HostIndex.from_folders(trusthub, ghost),
            CorpusConfig(target=args.target),
            jobs=args.jobs,
        )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=1))
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    from argus.datagen.llm import LLMClient
    from argus.datagen.pipeline import Paths, generate

    paths = Paths(Path(args.root))
    if not paths.clean.is_file():
        print(f"error: {paths.clean}: run `argus dataset corpus` first", file=sys.stderr)
        return 2
    try:
        client = LLMClient(args.generator, paths.llm_cache, args.server)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    _warn_without_yosys()
    summary = generate(
        paths, client, args.count, parallel=args.parallel, gate_jobs=args.jobs, types=args.types
    )
    print(json.dumps(summary, indent=1))
    if summary["error"]:
        print(f"error: {summary['error']}", file=sys.stderr)
        return 1
    return 0


def _cmd_build(args: argparse.Namespace) -> int:
    from argus.datagen.pipeline import Paths, build
    from argus.datagen.tools import ToolError

    _warn_without_yosys()
    try:
        report = build(Paths(Path(args.root)), args.report, jobs=args.jobs, formal=args.formal)
    except (OSError, ValueError, ToolError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"samples   : {report['samples']} of {report['jobs']} jobs")
    print(f"hosts     : {report['bases_with_trojans']} of {report['clean_designs']} clean designs")
    for generator, row in report["by_generator"].items():
        print(f"  {generator}: {row['passed']}/{row['jobs']} ({row['pass_rate']:.1%})")
    for reason, number in report["final_reasons"].items():
        print(f"  rejected, {reason}: {number}")
    print(f"written   : {args.report}")
    return 0


def add_cli(subparsers: argparse._SubParsersAction) -> None:
    """Add the ``dataset`` command group to the ``argus`` command line."""
    group = subparsers.add_parser("dataset", help="build the generated Trojan dataset")
    commands = group.add_subparsers(dest="dataset_command", required=True)

    c = commands.add_parser("corpus", help="select clean host designs from a CSV corpus")
    c.add_argument("--source", required=True, help="CSV file with a 'text' column")
    c.add_argument("--root", default="data/generated", help="dataset folder")
    c.add_argument("--trusthub", default="data/trusthub", help="test hosts to exclude ('' = none)")
    c.add_argument("--ghost", default=None, help="clone of the GHOST benchmarks to exclude")
    c.add_argument("--target", type=int, default=600, help="number of designs (default: 600)")
    c.add_argument("--report", default="results/dataset/corpus.json", help="JSON report")
    c.add_argument("--jobs", type=int, default=3, help="worker processes (default: 3)")
    c.set_defaults(func=_cmd_corpus)

    g = commands.add_parser("generate", help="ask a local model for insertions")
    g.add_argument("--server", required=True, help="OpenAI-compatible server, e.g. llama-server")
    g.add_argument("--generator", required=True, help="model name to record")
    g.add_argument("--root", default="data/generated", help="dataset folder")
    g.add_argument("--count", type=int, default=100, help="jobs in total, finished ones included")
    g.add_argument("--types", nargs="+", default=["T1", "T2", "T3", "T4"], help="Trojan types")
    g.add_argument("--parallel", type=int, default=4, help="concurrent requests (server slots)")
    g.add_argument("--jobs", type=int, default=3, help="simulation processes (default: 3)")
    g.set_defaults(func=_cmd_generate)

    b = commands.add_parser("build", help="gate, scrub and label the cached replies")
    b.add_argument("--root", default="data/generated", help="dataset folder")
    b.add_argument("--report", default="results/dataset/gate.json", help="JSON report")
    b.add_argument("--jobs", type=int, default=3, help="worker processes (default: 3)")
    b.add_argument(
        "--no-formal", dest="formal", action="store_false", help="skip the reachability check"
    )
    b.set_defaults(func=_cmd_build)
